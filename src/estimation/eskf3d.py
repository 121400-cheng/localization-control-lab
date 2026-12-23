"""三维 15 状态误差状态卡尔曼滤波器 (15-State 3D Error-State Kalman Filter, ESKF, E13)。

独立从零实现，不调用任何现成滤波或姿态库（遵循 Sola 2017 右乘局部扰动约定）。

坐标系约定：
- 世界系：ENU（东 x, 北 y, 天 z），重力矢量 g_w = [0, 0, -9.80665]^T [m/s^2]
- 车体系：FLU（前 x, 左 y, 上 z）
- 姿态四元数：q = [qw, qx, qy, qz]^T（Hamilton 约定，表示车体系到世界系旋转 R_wb(q)）

标称状态 (16维参数)：
    p (3): ENU 位置 [m]
    v (3): ENU 速度 [m/s]
    q (4): 单位四元数 R_wb
    ba (3): 加速度计三维零偏 [m/s^2]
    bg (3): 陀螺仪三维零偏 [rad/s]

误差状态 (15维切空间向量)：
    dx = [dp(3), dv(3), dtheta(3), dba(3), dbg(3)]^T
    其中 R_true = R(q) * Exp(dtheta) ≈ R(q) * (I + [dtheta]_x)

核心能力：
1. 三维比力自动重力投影与初始横滚/俯仰静止自对准（无需借用外部参考 roll/pitch）
2. GNSS 天线杆臂外参补偿：h_gnss(x) = p + R(q) * l_b，含解析雅可比 -R [l_b]_x
3. 三维轮速前向速度 + 侧向/垂向非完整性约束 (3D NHC: vy_b=0, vz_b=0)
4. Huber 鲁棒马氏距离平滑降权 + Joseph 形式协方差更新 + 误差注入协方差重置雅可比 G_reset
5. 流形中心差分雅可比数值检验函数 (Fx, H_gnss, H_vel)
"""

from __future__ import annotations

import numpy as np


GRAVITY_ENU = np.array([0.0, 0.0, -9.80665], dtype=float)


def skew(v: np.ndarray) -> np.ndarray:
    """三维向量反对称矩阵 [v]_x。"""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array([
        [0.0, -vz,  vy],
        [vz,  0.0, -vx],
        [-vy, vx,  0.0],
    ], dtype=float)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    q = q / n
    if q[0] < 0.0:
        q = -q
    return q


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton 四元数乘法 q1 ⊗ q2, q = [w, x, y, z]。"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    """旋转矢量 rv (rad) -> 单位四元数 [w, x, y, z]。"""
    rv = np.asarray(rv, dtype=float).reshape(3)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-10:
        return quat_normalize(np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]]))
    half = 0.5 * angle
    axis = rv / angle
    s = float(np.sin(half))
    return np.array([float(np.cos(half)), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float)


def rotmat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    """罗德里格斯公式 Exp(rv) -> 3x3 旋转矩阵。"""
    rv = np.asarray(rv, dtype=float).reshape(3)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-10:
        K = skew(rv)
        return np.eye(3) + K + 0.5 * (K @ K)
    axis = rv / angle
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def so3_right_jacobian(rv: np.ndarray) -> np.ndarray:
    """SO(3) 右雅可比矩阵 J_r(rv)，使 Exp(rv + drv) ≈ Exp(rv) * Exp(J_r(rv) * drv)。"""
    rv = np.asarray(rv, dtype=float).reshape(3)
    theta = float(np.linalg.norm(rv))
    K = skew(rv)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * K + (1.0 / 6.0) * (K @ K)
    t2 = theta * theta
    t3 = t2 * theta
    return np.eye(3) - ((1.0 - np.cos(theta)) / t2) * K + ((theta - np.sin(theta)) / t3) * (K @ K)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """单位四元数 [w, x, y, z] -> 3x3 旋转矩阵 R_wb。"""
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)      ],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)      ],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=float)


def euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ZYX 欧拉角 (R = Rz(yaw) * Ry(pitch) * Rx(roll)) -> 四元数 [w, x, y, z]。"""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return quat_normalize(np.array([
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    ], dtype=float))


def quat_to_euler_zyx(q: np.ndarray) -> tuple[float, float, float]:
    """单位四元数 -> ZYX 欧拉角 (roll, pitch, yaw) [rad]。"""
    R = quat_to_rotmat(q)
    pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


def rotvec_from_quat_diff(q_base: np.ndarray, q_pert: np.ndarray) -> np.ndarray:
    """计算右乘局部误差旋转矢量 dtheta: q_pert = q_base ⊗ Exp(dtheta)。"""
    qb_inv = np.array([q_base[0], -q_base[1], -q_base[2], -q_base[3]], dtype=float)
    dq = quat_mul(qb_inv, q_pert)
    if dq[0] < 0.0:
        dq = -dq
    vec = dq[1:]
    nv = float(np.linalg.norm(vec))
    if nv < 1e-12:
        return 2.0 * vec
    angle = 2.0 * float(np.arctan2(nv, dq[0]))
    return (angle / nv) * vec


class GNSSIMU3DESKF:
    """15维误差状态三维 GNSS/IMU (+ 可选杆臂外参 & 三维轮速/NHC) 松耦合滤波器。"""

    def __init__(
        self,
        accel_noise_std: float = 0.15,
        gyro_noise_std: float = 0.01,
        accel_bias_rw_std: float = 0.003,
        gyro_bias_rw_std: float = 0.0005,
        gnss_pos_std_xy: float = 0.5,
        gnss_pos_std_z: float = 1.0,
        lever_arm_b: tuple[float, float, float] = (0.0, 0.0, 0.0),
        init_pos_std: float = 1.5,
        init_vel_std: float = 1.0,
        init_att_std_rad: tuple[float, float, float] = (0.08, 0.08, 0.15),
        init_ba_std: float = 0.1,
        init_bg_std: float = 0.015,
        use_huber: bool = True,
        huber_delta: float = 3.0,
        wheel_vel_std: float = 0.12,
        nhc_yz_std: float = 0.08,
        min_eig_eps: float = 1e-12,
    ) -> None:
        self.accel_noise_std = float(accel_noise_std)
        self.gyro_noise_std = float(gyro_noise_std)
        self.accel_bias_rw_std = float(accel_bias_rw_std)
        self.gyro_bias_rw_std = float(gyro_bias_rw_std)
        self.gnss_pos_std_xy = float(gnss_pos_std_xy)
        self.gnss_pos_std_z = float(gnss_pos_std_z)
        self.lever_arm_b = np.asarray(lever_arm_b, dtype=float).reshape(3)
        self.use_huber = bool(use_huber)
        self.huber_delta = float(huber_delta)
        self.wheel_vel_std = float(wheel_vel_std)
        self.nhc_yz_std = float(nhc_yz_std)
        self.min_eig_eps = float(min_eig_eps)

        self.p = np.zeros(3, dtype=float)
        self.v = np.zeros(3, dtype=float)
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.ba = np.zeros(3, dtype=float)
        self.bg = np.zeros(3, dtype=float)

        att_var = [float(s) ** 2 for s in init_att_std_rad]
        self.P = np.diag([
            init_pos_std**2, init_pos_std**2, init_pos_std**2,
            init_vel_std**2, init_vel_std**2, init_vel_std**2,
            att_var[0], att_var[1], att_var[2],
            init_ba_std**2, init_ba_std**2, init_ba_std**2,
            init_bg_std**2, init_bg_std**2, init_bg_std**2,
        ]).astype(float)

        self.R_gnss3 = np.diag([gnss_pos_std_xy**2, gnss_pos_std_xy**2, gnss_pos_std_z**2]).astype(float)
        self.R_gnss2 = np.diag([gnss_pos_std_xy**2, gnss_pos_std_xy**2]).astype(float)

    @staticmethod
    def align_roll_pitch_from_gravity(fb_samples: np.ndarray) -> tuple[float, float]:
        """由初始加速度计比力均值自对准横滚角 roll0 与俯仰角 pitch0（无需外部姿态真值）。

        静止时 ENU/FLU 比力满足 f_b ≈ g * [-sin(pitch), cos(pitch)*sin(roll), cos(pitch)*cos(roll)]^T。
        """
        fb = np.asarray(fb_samples, dtype=float)
        if fb.ndim == 2:
            fb = np.mean(fb, axis=0)
        fx, fy, fz = float(fb[0]), float(fb[1]), float(fb[2])
        roll0 = float(np.arctan2(fy, fz))
        pitch0 = float(np.arctan2(-fx, np.hypot(fy, fz)))
        return roll0, pitch0

    def initialize(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        roll0: float,
        pitch0: float,
        yaw0: float,
        ba0: np.ndarray | None = None,
        bg0: np.ndarray | None = None,
        p0_is_antenna: bool = False,
    ) -> None:
        self.q = euler_zyx_to_quat(roll0, pitch0, yaw0)
        p0_arr = np.asarray(p0, dtype=float).reshape(3)
        if p0_is_antenna:
            # 若初始位置来自 GNSS 天线观测，自动扣除杆臂得到 IMU 中心位置
            self.p = p0_arr - quat_to_rotmat(self.q) @ self.lever_arm_b
        else:
            self.p = p0_arr.copy()
        self.v = np.asarray(v0, dtype=float).reshape(3).copy()
        self.ba = np.zeros(3) if ba0 is None else np.asarray(ba0, dtype=float).reshape(3).copy()
        self.bg = np.zeros(3) if bg0 is None else np.asarray(bg0, dtype=float).reshape(3).copy()

    def _ensure_psd(self, P: np.ndarray) -> tuple[np.ndarray, float]:
        P = 0.5 * (P + P.T)
        eigs, vecs = np.linalg.eigh(P)
        min_eig = float(np.min(eigs))
        if min_eig < self.min_eig_eps:
            eigs = np.maximum(eigs, self.min_eig_eps)
            P = (vecs * eigs) @ vecs.T
            P = 0.5 * (P + P.T)
        return P, min_eig

    @staticmethod
    def nominal_step(
        p: np.ndarray, v: np.ndarray, q: np.ndarray, ba: np.ndarray, bg: np.ndarray,
        f_m: np.ndarray, w_m: np.ndarray, dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """标称状态一步非线性推进。"""
        R = quat_to_rotmat(q)
        ab = f_m - ba
        wb = w_m - bg
        aw = R @ ab + GRAVITY_ENU
        p_next = p + v * dt + 0.5 * aw * (dt * dt)
        v_next = v + aw * dt
        q_next = quat_normalize(quat_mul(q, quat_from_rotvec(wb * dt)))
        return p_next, v_next, q_next, ba.copy(), bg.copy()

    @staticmethod
    def error_jacobian_Fx(q: np.ndarray, ba: np.ndarray, bg: np.ndarray, f_m: np.ndarray, w_m: np.ndarray, dt: float) -> np.ndarray:
        """15x15 误差状态离散转移雅可比矩阵 F_x (Sola 2017 Eq. 269)。"""
        R = quat_to_rotmat(q)
        ab = f_m - ba
        wb = w_m - bg
        R_ab_x = R @ skew(ab)
        dt2 = 0.5 * dt * dt

        Fx = np.eye(15, dtype=float)
        # dp
        Fx[0:3, 3:6] = np.eye(3) * dt
        Fx[0:3, 6:9] = -R_ab_x * dt2
        Fx[0:3, 9:12] = -R * dt2
        # dv
        Fx[3:6, 6:9] = -R_ab_x * dt
        Fx[3:6, 9:12] = -R * dt
        # dtheta (精确包含 SO(3) 右雅可比 J_r(wb*dt))
        phi = wb * dt
        Fx[6:9, 6:9] = rotmat_from_rotvec(phi).T
        Fx[6:9, 12:15] = -so3_right_jacobian(phi) * dt
        return Fx

    def predict(self, f_m: np.ndarray, w_m: np.ndarray, dt: float) -> None:
        """高频三维 IMU 预测步。"""
        f_m = np.asarray(f_m, dtype=float).reshape(3)
        w_m = np.asarray(w_m, dtype=float).reshape(3)
        Fx = self.error_jacobian_Fx(self.q, self.ba, self.bg, f_m, w_m, dt)
        R = quat_to_rotmat(self.q)
        dt2 = 0.5 * dt * dt

        # 噪声驱动映射 G (15x12): [na(3), ng(3), wba(3), wbg(3)]
        G = np.zeros((15, 12), dtype=float)
        G[0:3, 0:3] = R * dt2
        G[3:6, 0:3] = R * dt
        G[6:9, 3:6] = np.eye(3) * dt
        G[9:12, 6:9] = np.eye(3)
        G[12:15, 9:12] = np.eye(3)

        Qw = np.diag([
            self.accel_noise_std**2, self.accel_noise_std**2, self.accel_noise_std**2,
            self.gyro_noise_std**2, self.gyro_noise_std**2, self.gyro_noise_std**2,
            (self.accel_bias_rw_std**2) * dt, (self.accel_bias_rw_std**2) * dt, (self.accel_bias_rw_std**2) * dt,
            (self.gyro_bias_rw_std**2) * dt, (self.gyro_bias_rw_std**2) * dt, (self.gyro_bias_rw_std**2) * dt,
        ])
        Qd = G @ Qw @ G.T

        self.p, self.v, self.q, self.ba, self.bg = self.nominal_step(
            self.p, self.v, self.q, self.ba, self.bg, f_m, w_m, dt
        )
        self.P = Fx @ self.P @ Fx.T + Qd
        self.P, _ = self._ensure_psd(self.P)

    def _inject_and_reset(self, dx: np.ndarray) -> None:
        """将误差状态注入标称状态并执行切空间重置雅可比 G_reset。"""
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        dtheta = dx[6:9]
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(dtheta)))
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]

        # Sola 2017 Eq. 285: G_reset 对姿态块做 I - 0.5*[dtheta]_x 修正
        G_res = np.eye(15, dtype=float)
        G_res[6:9, 6:9] = np.eye(3) - 0.5 * skew(dtheta)
        self.P = G_res @ self.P @ G_res.T
        self.P, _ = self._ensure_psd(self.P)

    def gnss_pred_and_H(self, use_3d: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """计算含天线杆臂外参的 GNSS 预测观测与解析雅可比 H_gnss。"""
        R = quat_to_rotmat(self.q)
        z_pred = self.p + R @ self.lever_arm_b
        H = np.zeros((3, 15), dtype=float)
        H[0:3, 0:3] = np.eye(3)
        H[0:3, 6:9] = -R @ skew(self.lever_arm_b)
        if not use_3d:
            return z_pred[0:2], H[0:2, :]
        return z_pred, H

    def update_gnss(self, z: np.ndarray, use_3d: bool = True) -> dict[str, float | bool | np.ndarray]:
        """执行三维或二维 GNSS 位置更新（含杆臂补偿、Huber 降权与 Joseph 更新）。"""
        z = np.asarray(z, dtype=float).reshape(3 if use_3d else 2)
        z_pred, H = self.gnss_pred_and_H(use_3d=use_3d)
        R_base = self.R_gnss3 if use_3d else self.R_gnss2

        y = z - z_pred
        HPH = H @ self.P @ H.T
        S0 = HPH + R_base
        nis = float(y.T @ np.linalg.inv(S0) @ y)

        weight = 1.0
        if self.use_huber:
            md = float(np.sqrt(max(nis, 0.0)))
            if md > self.huber_delta:
                weight = self.huber_delta / md

        R_w = R_base / max(weight, 1e-4)
        S = HPH + R_w
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y

        I15 = np.eye(15, dtype=float)
        IKH = I15 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R_w @ K.T
        self._inject_and_reset(dx)
        _, min_eig = self._ensure_psd(self.P)

        return {
            "accepted": True,
            "downweighted": weight < 1.0,
            "weight": weight,
            "nis": nis,
            "min_eig": min_eig,
            "innovation": y,
        }

    def wheel_nhc_pred_and_H(self) -> tuple[np.ndarray, np.ndarray]:
        """计算车体系三维速度预测 h = R^T v 与解析雅可比 H_vel (3x15)。"""
        R = quat_to_rotmat(self.q)
        vb = R.T @ self.v
        H = np.zeros((3, 15), dtype=float)
        H[0:3, 3:6] = R.T
        H[0:3, 6:9] = skew(vb)
        return vb, H

    def update_wheel_nhc(self, v_fwd: float) -> dict[str, float | bool]:
        """三维轮速前向速度 + 侧向/垂向非完整性约束 (z_vel = [v_fwd, 0, 0]^T) 更新。"""
        vb, H = self.wheel_nhc_pred_and_H()
        z = np.array([float(v_fwd), 0.0, 0.0], dtype=float)
        y = z - vb
        R_v = np.diag([self.wheel_vel_std**2, self.nhc_yz_std**2, self.nhc_yz_std**2])
        S = H @ self.P @ H.T + R_v
        S_inv = np.linalg.inv(S)
        nis = float(y.T @ S_inv @ y)
        if nis > 25.0:
            _, min_eig = self._ensure_psd(self.P)
            return {"accepted": False, "nis": nis, "min_eig": min_eig}

        K = self.P @ H.T @ S_inv
        dx = K @ y
        I15 = np.eye(15, dtype=float)
        IKH = I15 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R_v @ K.T
        self._inject_and_reset(dx)
        _, min_eig = self._ensure_psd(self.P)
        return {"accepted": True, "nis": nis, "min_eig": min_eig}

    @property
    def euler_zyx(self) -> tuple[float, float, float]:
        return quat_to_euler_zyx(self.q)


def check_eskf3d_jacobians_numerical(eps: float = 1e-6) -> dict[str, float]:
    """在 SO(3) 流形切空间上用中心差分严格校验 Fx (15x15), H_gnss (3x15), H_vel (3x15)。"""
    rng = np.random.default_rng(2026)
    p = rng.uniform(-5, 5, size=3)
    v = rng.uniform(-2, 2, size=3)
    q = euler_zyx_to_quat(0.18, -0.24, 1.15)
    ba = np.array([0.05, -0.04, 0.08])
    bg = np.array([0.004, -0.003, 0.006])
    fm = np.array([0.8, -0.5, 9.6])
    wm = np.array([0.12, -0.08, 0.35])
    lb = np.array([0.45, -0.20, 0.85])
    dt = 0.01

    def plus_state(dx: np.ndarray):
        return (
            p + dx[0:3],
            v + dx[3:6],
            quat_normalize(quat_mul(q, quat_from_rotvec(dx[6:9]))),
            ba + dx[9:12],
            bg + dx[12:15],
        )

    def minus_state(s_pert, s_nom) -> np.ndarray:
        pp, vp, qp, bap, bgp = s_pert
        pn, vn, qn, ban, bgn = s_nom
        return np.concatenate([
            pp - pn,
            vp - vn,
            rotvec_from_quat_diff(qn, qp),
            bap - ban,
            bgp - bgn,
        ])

    # 1. Fx
    Fx_ana = GNSSIMU3DESKF.error_jacobian_Fx(q, ba, bg, fm, wm, dt)
    s_nom_next = GNSSIMU3DESKF.nominal_step(p, v, q, ba, bg, fm, wm, dt)
    Fx_num = np.zeros_like(Fx_ana)
    for j in range(15):
        e = np.zeros(15); e[j] = eps
        sp_next = GNSSIMU3DESKF.nominal_step(*plus_state(e), fm, wm, dt)
        sm_next = GNSSIMU3DESKF.nominal_step(*plus_state(-e), fm, wm, dt)
        dp_pos = minus_state(sp_next, s_nom_next)
        dp_neg = minus_state(sm_next, s_nom_next)
        Fx_num[:, j] = (dp_pos - dp_neg) / (2.0 * eps)

    # 2. H_gnss & H_vel
    eskf = GNSSIMU3DESKF(lever_arm_b=tuple(lb))
    eskf.p, eskf.v, eskf.q, eskf.ba, eskf.bg = p.copy(), v.copy(), q.copy(), ba.copy(), bg.copy()
    _, Hg_ana = eskf.gnss_pred_and_H(use_3d=True)
    _, Hv_ana = eskf.wheel_nhc_pred_and_H()
    Hg_num = np.zeros_like(Hg_ana)
    Hv_num = np.zeros_like(Hv_ana)

    for j in range(15):
        e = np.zeros(15); e[j] = eps
        pp, vp, qp, _, _ = plus_state(e)
        pm, vm, qm, _, _ = plus_state(-e)
        zp = pp + quat_to_rotmat(qp) @ lb
        zm = pm + quat_to_rotmat(qm) @ lb
        Hg_num[:, j] = (zp - zm) / (2.0 * eps)

        vbp = quat_to_rotmat(qp).T @ vp
        vbm = quat_to_rotmat(qm).T @ vm
        Hv_num[:, j] = (vbp - vbm) / (2.0 * eps)

    return {
        "Fx_max_err": float(np.max(np.abs(Fx_ana - Fx_num))),
        "H_gnss_max_err": float(np.max(np.abs(Hg_ana - Hg_num))),
        "H_vel_max_err": float(np.max(np.abs(Hv_ana - Hv_num))),
    }
