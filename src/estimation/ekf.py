"""GNSS/IMU 松耦合扩展卡尔曼滤波器 (EKF)。

独立从零实现，不调用任何现成卡尔曼滤波库。

状态向量 (8维):
    X = [px, py, vx, vy, yaw, bax, bay, bgz]^T
    - px, py: ENU世界系平面位置 [m]
    - vx, vy: ENU世界系平面速度 [m/s]
    - yaw:    航向角 [rad]，从东向逆时针为正
    - bax, bay: 加速度计车体系零偏 [m/s^2]
    - bgz:    陀螺仪零偏 [rad/s]

控制输入 (3维):
    u = [ax, ay, wz]^T  (去重力后的车体系平面加速度与偏航角速度)

GNSS观测 (2维):
    z = [px, py]^T

特性支持：
- 高频 IMU 预测 + 低频 GNSS 更新
- 航向角 (-pi, pi] 归一化
- 在线零偏估计
- Joseph 形式协方差更新与对称正定性检查
- 创新序列 (Innovation) 与 NIS 一致性分析
- 数值差分雅可比校验函数
- 可选创新门限异常值剔除
- 基于历史状态缓存与重放的延迟补偿模式
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from src.simulation.trajectories import wrap_angle


@dataclass
class HistoryEntry:
    """历史状态缓存节点（用于测量延迟补偿回滚与重放）。"""

    t: float
    x: np.ndarray
    P: np.ndarray
    u: np.ndarray | None
    dt: float


class GNSSIMUEKF:
    """8状态 GNSS/IMU 松耦合 EKF。"""

    def __init__(
        self,
        accel_noise_std: float = 0.05,
        gyro_noise_std: float = 0.004,
        accel_bias_rw_std: float = 0.001,
        gyro_bias_rw_std: float = 0.0002,
        gnss_pos_std: float = 0.5,
        init_pos_std: float = 1.0,
        init_vel_std: float = 1.0,
        init_yaw_std: float = 0.15,
        init_bax_std: float = 0.05,
        init_bay_std: float = 0.05,
        init_bgz_std: float = 0.01,
        use_joseph_form: bool = True,
        enable_gating: bool = False,
        gate_chi2: float = 13.816,
        min_eig_eps: float = 1e-12,
        history_buffer_s: float = 2.0,
        max_consecutive_rejects: int = 0,
        cov_inflate_factor: float = 10.0,
    ) -> None:
        self.accel_noise_std = float(accel_noise_std)
        self.gyro_noise_std = float(gyro_noise_std)
        self.accel_bias_rw_std = float(accel_bias_rw_std)
        self.gyro_bias_rw_std = float(gyro_bias_rw_std)
        self.gnss_pos_std = float(gnss_pos_std)
        self.use_joseph_form = bool(use_joseph_form)
        self.enable_gating = bool(enable_gating)
        self.gate_chi2 = float(gate_chi2)
        self.min_eig_eps = float(min_eig_eps)
        self.history_buffer_s = float(history_buffer_s)
        self.max_consecutive_rejects = int(max_consecutive_rejects)
        self.cov_inflate_factor = float(cov_inflate_factor)
        self.consecutive_rejects = 0
        self.lockout_resets = 0

        self.x = np.zeros(8, dtype=float)
        self.P = np.diag([
            init_pos_std**2,
            init_pos_std**2,
            init_vel_std**2,
            init_vel_std**2,
            init_yaw_std**2,
            init_bax_std**2,
            init_bay_std**2,
            init_bgz_std**2,
        ]).astype(float)

        self.H = np.zeros((2, 8), dtype=float)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.R = np.diag([gnss_pos_std**2, gnss_pos_std**2]).astype(float)

        self.history: deque[HistoryEntry] = deque()
        self.current_time: float = 0.0

    def initialize(
        self,
        t0: float,
        p0: tuple[float, float],
        v0: tuple[float, float],
        yaw0: float,
        bax0: float = 0.0,
        bay0: float = 0.0,
        bgz0: float = 0.0,
    ) -> None:
        """初始化状态向量并清空历史缓存。"""
        self.x = np.array(
            [p0[0], p0[1], v0[0], v0[1], wrap_angle(yaw0), bax0, bay0, bgz0],
            dtype=float,
        )
        self.current_time = float(t0)
        self.consecutive_rejects = 0
        self.lockout_resets = 0
        self.history.clear()
        self.history.append(
            HistoryEntry(t=self.current_time, x=self.x.copy(), P=self.P.copy(), u=None, dt=0.0)
        )

    @staticmethod
    def state_transition(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """非线性离散状态转移函数 f(x, u, dt)。"""
        px, py, vx, vy, yaw, bax, bay, bgz = x
        ax_m, ay_m, wz_m = u

        ax_u = ax_m - bax
        ay_u = ay_m - bay
        wz_u = wz_m - bgz

        c = np.cos(yaw)
        s = np.sin(yaw)
        ax_w = c * ax_u - s * ay_u
        ay_w = s * ax_u + c * ay_u

        x_next = np.empty(8, dtype=float)
        x_next[0] = px + vx * dt + 0.5 * ax_w * dt * dt
        x_next[1] = py + vy * dt + 0.5 * ay_w * dt * dt
        x_next[2] = vx + ax_w * dt
        x_next[3] = vy + ay_w * dt
        x_next[4] = wrap_angle(yaw + wz_u * dt)
        x_next[5] = bax
        x_next[6] = bay
        x_next[7] = bgz
        return x_next

    @staticmethod
    def jacobian_F(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """状态转移解析雅可比矩阵 F = df/dx。"""
        yaw = x[4]
        bax, bay = x[5], x[6]
        ax_u = u[0] - bax
        ay_u = u[1] - bay

        c = np.cos(yaw)
        s = np.sin(yaw)
        ax_w = c * ax_u - s * ay_u
        ay_w = s * ax_u + c * ay_u

        # d(a_w)/d(yaw) = [-ay_w, ax_w]^T
        daxw_dyaw = -ay_w
        dayw_dyaw = ax_w
        dt2 = 0.5 * dt * dt

        F = np.eye(8, dtype=float)
        F[0, 2] = dt
        F[1, 3] = dt

        # 位置对航向角和加速度计零偏的偏导
        F[0, 4] = dt2 * daxw_dyaw
        F[1, 4] = dt2 * dayw_dyaw
        F[0, 5] = -dt2 * c
        F[0, 6] = dt2 * s
        F[1, 5] = -dt2 * s
        F[1, 6] = -dt2 * c

        # 速度对航向角和加速度计零偏的偏导
        F[2, 4] = dt * daxw_dyaw
        F[3, 4] = dt * dayw_dyaw
        F[2, 5] = -dt * c
        F[2, 6] = dt * s
        F[3, 5] = -dt * s
        F[3, 6] = -dt * c

        # 航向角对陀螺仪零偏的偏导
        F[4, 7] = -dt
        return F

    def noise_mapping_G(self, x: np.ndarray, dt: float) -> np.ndarray:
        """噪声映射矩阵 G = df/dw, w = [n_ax, n_ay, n_gz, w_bax, w_bay, w_bgz]^T。"""
        yaw = x[4]
        c = np.cos(yaw)
        s = np.sin(yaw)
        dt2 = 0.5 * dt * dt

        G = np.zeros((8, 6), dtype=float)
        # 加速度白噪声 -> 位置/速度
        G[0, 0] = dt2 * c
        G[0, 1] = -dt2 * s
        G[1, 0] = dt2 * s
        G[1, 1] = dt2 * c
        G[2, 0] = dt * c
        G[2, 1] = -dt * s
        G[3, 0] = dt * s
        G[3, 1] = dt * c
        # 陀螺仪白噪声 -> 航向角
        G[4, 2] = dt
        # 零偏随机游走 -> 对应零偏状态
        G[5, 3] = 1.0
        G[6, 4] = 1.0
        G[7, 5] = 1.0
        return G

    def process_noise_Q(self, x: np.ndarray, dt: float) -> np.ndarray:
        """离散过程噪声协方差 Q_d = G * Q_w * G^T。"""
        G = self.noise_mapping_G(x, dt)
        Qw = np.diag([
            self.accel_noise_std**2,
            self.accel_noise_std**2,
            self.gyro_noise_std**2,
            (self.accel_bias_rw_std**2) * dt,
            (self.accel_bias_rw_std**2) * dt,
            (self.gyro_bias_rw_std**2) * dt,
        ])
        Q = G @ Qw @ G.T
        return 0.5 * (Q + Q.T)

    def _ensure_psd(self, P: np.ndarray) -> tuple[np.ndarray, float]:
        """保证协方差对称性并返回最小特征值（必要时做微弱特征值截断保护）。"""
        P = 0.5 * (P + P.T)
        eigs, vecs = np.linalg.eigh(P)
        min_eig = float(np.min(eigs))
        if min_eig < self.min_eig_eps:
            eigs = np.maximum(eigs, self.min_eig_eps)
            P = (vecs * eigs) @ vecs.T
            P = 0.5 * (P + P.T)
        return P, min_eig

    def _predict_pair(
        self, x: np.ndarray, P: np.ndarray, u: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        x_next = self.state_transition(x, u, dt)
        F = self.jacobian_F(x, u, dt)
        Q = self.process_noise_Q(x, dt)
        P_next = F @ P @ F.T + Q
        P_next, _ = self._ensure_psd(P_next)
        return x_next, P_next

    def predict(self, u: np.ndarray, dt: float, record_history: bool = True) -> None:
        """使用单帧 IMU 测量执行高频状态预测。"""
        u = np.asarray(u, dtype=float).reshape(3)
        self.x, self.P = self._predict_pair(self.x, self.P, u, dt)
        self.current_time += float(dt)

        if record_history:
            self.history.append(
                HistoryEntry(
                    t=self.current_time,
                    x=self.x.copy(),
                    P=self.P.copy(),
                    u=u.copy(),
                    dt=float(dt),
                )
            )
            cutoff = self.current_time - self.history_buffer_s
            while len(self.history) > 2 and self.history[0].t < cutoff:
                self.history.popleft()

    def _update_pair(
        self, x: np.ndarray, P: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | bool | np.ndarray]]:
        z = np.asarray(z, dtype=float).reshape(2)
        y = z - self.H @ x
        S = self.H @ P @ self.H.T + self.R
        S_inv = np.linalg.inv(S)
        nis = float(y.T @ S_inv @ y)

        if self.enable_gating and nis > self.gate_chi2:
            self.consecutive_rejects += 1
            if self.max_consecutive_rejects > 0 and self.consecutive_rejects >= self.max_consecutive_rejects:
                # 连续拒收触发软重初始化：放大位置/速度协方差并重新锚定位置，防止门限锁死
                P_new = P.copy()
                P_new[0:2, 0:2] *= self.cov_inflate_factor
                P_new[0, 0] = max(P_new[0, 0], self.R[0, 0] * self.cov_inflate_factor)
                P_new[1, 1] = max(P_new[1, 1], self.R[1, 1] * self.cov_inflate_factor)
                P_new[2:4, 2:4] *= 2.0
                P_new, min_eig = self._ensure_psd(P_new)
                x_new = x.copy()
                x_new[0] = float(z[0])
                x_new[1] = float(z[1])
                self.consecutive_rejects = 0
                self.lockout_resets += 1
                return x_new, P_new, {
                    "accepted": True,
                    "lockout_reset": True,
                    "innovation": y,
                    "nis": nis,
                    "min_eig": min_eig,
                }
            _, min_eig = self._ensure_psd(P)
            return x, P, {
                "accepted": False,
                "lockout_reset": False,
                "innovation": y,
                "nis": nis,
                "min_eig": min_eig,
            }

        self.consecutive_rejects = 0

        K = P @ self.H.T @ S_inv
        x_upd = x + K @ y
        x_upd[4] = wrap_angle(x_upd[4])

        I8 = np.eye(8, dtype=float)
        if self.use_joseph_form:
            IKH = I8 - K @ self.H
            P_upd = IKH @ P @ IKH.T + K @ self.R @ K.T
        else:
            P_upd = (I8 - K @ self.H) @ P
        P_upd, min_eig = self._ensure_psd(P_upd)

        return x_upd, P_upd, {
            "accepted": True,
            "innovation": y,
            "nis": nis,
            "min_eig": min_eig,
        }

    def update(self, z: np.ndarray) -> dict[str, float | bool | np.ndarray]:
        """在当前时刻直接执行 GNSS 更新（无延迟或忽略延迟模式）。"""
        self.x, self.P, info = self._update_pair(self.x, self.P, z)
        if self.history:
            self.history[-1].x = self.x.copy()
            self.history[-1].P = self.P.copy()
        return info

    def update_with_delay_compensation(
        self, z: np.ndarray, sample_time: float
    ) -> dict[str, float | bool | np.ndarray]:
        """基于历史状态缓存回滚与 IMU 重放的延迟补偿 GNSS 更新。"""
        if not self.history:
            return self.update(z)

        # 查找时间上最接近 sample_time 的历史节点（不晚于最新时刻）
        entries = list(self.history)
        best_idx = int(np.argmin([abs(e.t - sample_time) for e in entries]))

        # 若最接近的就是当前最新节点，直接更新
        if best_idx == len(entries) - 1:
            return self.update(z)

        # 在历史采样时刻执行更新
        x_upd, P_upd, info = self._update_pair(entries[best_idx].x, entries[best_idx].P, z)
        if not info["accepted"]:
            return info

        entries[best_idx].x = x_upd.copy()
        entries[best_idx].P = P_upd.copy()

        # 从 best_idx+1 到当前时刻重放所有 IMU 预测步骤
        x_cur, P_cur = x_upd, P_upd
        for idx in range(best_idx + 1, len(entries)):
            e = entries[idx]
            if e.u is not None and e.dt > 0.0:
                x_cur, P_cur = self._predict_pair(x_cur, P_cur, e.u, e.dt)
                e.x = x_cur.copy()
                e.P = P_cur.copy()

        self.x = x_cur
        self.P = P_cur
        self.history = deque(entries)
        return info


def check_jacobian_numerical(
    x: np.ndarray,
    u: np.ndarray,
    dt: float = 0.01,
    eps: float = 1e-6,
) -> tuple[float, np.ndarray, np.ndarray]:
    """使用中心差分数值检验 EKF 解析雅可比矩阵 F 的正确性。

    返回：(最大绝对误差, 解析雅可比F, 数值雅可比F_num)
    """
    F_ana = GNSSIMUEKF.jacobian_F(x, u, dt)
    F_num = np.zeros_like(F_ana)

    for j in range(len(x)):
        dx = np.zeros_like(x)
        dx[j] = eps
        xp = GNSSIMUEKF.state_transition(x + dx, u, dt)
        xm = GNSSIMUEKF.state_transition(x - dx, u, dt)
        diff = xp - xm
        diff[4] = wrap_angle(diff[4])
        F_num[:, j] = diff / (2.0 * eps)

    max_err = float(np.max(np.abs(F_ana - F_num)))
    return max_err, F_ana, F_num
