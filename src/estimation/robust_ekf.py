"""E11 增强型鲁棒自适应 GNSS/IMU EKF（Huber M-估计 + 自适应 R + 轮速/NHC 观测约束）。

在完全保留并继承 src/estimation/ekf.py 8状态模型的基础上，独立实现：
1. Huber IRLS 鲁棒位置更新：按归一化创新 (Mahalanobis 距离) 对异常多径/野值平滑降权，
   从根源缓解二元硬门限引起的锁死发散。
2. 自适应观测噪声协方差 R（基于滑动窗口创新协方差匹配 IAE）：
   R_hat = mean(y_k y_k^T) - H P_{k|k-1} H^T，并做对角安全上下界钳制。
3. 车体系轮速计前向速度与非完整性约束 (NHC) 联合更新：
   观测方程 h_vel(x) = R_bw(yaw)^T [vx, vy]^T = [v_fwd, 0]^T，
   解析雅可比 H_vel 对 [vx, vy, yaw] 求偏导，在 GPS 长失锁下显著抑制二次方位置漂移。
"""

from __future__ import annotations

from collections import deque
import numpy as np

from src.estimation.ekf import GNSSIMUEKF
from src.simulation.trajectories import wrap_angle


class RobustAdaptiveEKF(GNSSIMUEKF):
    """支持 Huber 鲁棒核、自适应 R (IAE) 与轮速/NHC 观测融合的 8 状态 EKF。"""

    def __init__(
        self,
        *args,
        use_huber: bool = True,
        huber_delta: float = 2.5,
        huber_iters: int = 3,
        use_adaptive_R: bool = False,
        iae_window: int = 25,
        r_std_min: float = 0.3,
        r_std_max: float = 15.0,
        wheel_vel_std: float = 0.15,
        nhc_lat_std: float = 0.10,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.use_huber = bool(use_huber)
        self.huber_delta = float(huber_delta)
        self.huber_iters = int(huber_iters)
        self.use_adaptive_R = bool(use_adaptive_R)
        self.iae_window = int(iae_window)
        self.r_std_min = float(r_std_min)
        self.r_std_max = float(r_std_max)
        self.wheel_vel_std = float(wheel_vel_std)
        self.nhc_lat_std = float(nhc_lat_std)
        self._innov_buf: deque[np.ndarray] = deque(maxlen=self.iae_window)
        self._hph_buf: deque[np.ndarray] = deque(maxlen=self.iae_window)
        self.current_r_std = float(self.gnss_pos_std)
        self.huber_downweighted_count = 0

    def _compute_adaptive_R(self, HPH: np.ndarray) -> np.ndarray:
        """基于滑动窗口创新协方差匹配估计对角 R（带安全钳制）。"""
        if not self.use_adaptive_R or len(self._innov_buf) < max(5, self.iae_window // 3):
            return self.R
        # C_y = E[y y^T] ≈ H P H^T + R
        cy = np.zeros((2, 2), dtype=float)
        hph_mean = np.zeros((2, 2), dtype=float)
        for yk, hk in zip(self._innov_buf, self._hph_buf):
            cy += np.outer(yk, yk)
            hph_mean += hk
        m = float(len(self._innov_buf))
        cy /= m
        hph_mean /= m
        r_est_diag = np.diag(cy - hph_mean)
        lo = self.r_std_min**2
        hi = self.r_std_max**2
        # 与标称 R 做平滑融合防止单帧野值污染过快
        r_nom = self.gnss_pos_std**2
        r_clamped = np.clip(r_est_diag, lo, hi)
        r_blend = 0.7 * r_clamped + 0.3 * np.array([r_nom, r_nom])
        self.current_r_std = float(np.sqrt(np.mean(r_blend)))
        return np.diag(r_blend)

    def update_robust(self, z: np.ndarray) -> dict[str, float | bool | np.ndarray]:
        """执行带可选 Huber IRLS 降权与自适应 R 的 GNSS 位置更新。"""
        z = np.asarray(z, dtype=float).reshape(2)
        HPH = self.H @ self.P @ self.H.T
        y = z - self.H @ self.x
        S_nom = HPH + self.R
        nis = float(y.T @ np.linalg.inv(S_nom) @ y)

        # 仅将非极端帧纳入自适应 R 统计窗口，避免单个 8m 野值把 R 拉爆
        if nis < 25.0:
            self._innov_buf.append(y.copy())
            self._hph_buf.append(HPH.copy())
        R_eff = self._compute_adaptive_R(HPH)

        # 计算 Huber 鲁棒权重（基于先验创新马氏距离，避免向野值移动后残差虚减导致权重回弹）
        weight = 1.0
        if self.use_huber:
            S_base = HPH + R_eff
            md = float(np.sqrt(max(float(y.T @ np.linalg.inv(S_base) @ y), 0.0)))
            if md > self.huber_delta:
                weight = self.huber_delta / md
                self.huber_downweighted_count += 1

        # 对角等价噪声放大 (R_w = R_eff / weight) + 严格 Joseph 形式协方差更新
        I8 = np.eye(8, dtype=float)
        R_w = R_eff / max(weight, 1e-4)
        S_it = HPH + R_w
        K = self.P @ self.H.T @ np.linalg.inv(S_it)
        x_cur = self.x + K @ y
        x_cur[4] = wrap_angle(x_cur[4])
        IKH = I8 - K @ self.H
        P_cur = IKH @ self.P @ IKH.T + K @ R_w @ K.T

        P_cur, min_eig = self._ensure_psd(P_cur)
        self.x = x_cur
        self.P = P_cur
        if self.history:
            self.history[-1].x = self.x.copy()
            self.history[-1].P = self.P.copy()

        return {
            "accepted": True,
            "downweighted": weight < 1.0,
            "weight": float(weight),
            "r_std_eff": float(np.sqrt(np.mean(np.diag(R_eff)))),
            "innovation": y,
            "nis": nis,
            "min_eig": min_eig,
        }

    def update_wheel_nhc(self, v_fwd_meas: float) -> dict[str, float | np.ndarray]:
        """车体系前向轮速观测 + 侧向非完整性约束 (NHC: v_y_body = 0) 更新。

        非线性观测模型：
            v_x_b =  cos(yaw) * vx + sin(yaw) * vy
            v_y_b = -sin(yaw) * vx + cos(yaw) * vy
        测量向量 z_v = [v_fwd_meas, 0]^T。
        """
        vx, vy, yaw = float(self.x[2]), float(self.x[3]), float(self.x[4])
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))

        vxb = c * vx + s * vy
        vyb = -s * vx + c * vy
        h = np.array([vxb, vyb], dtype=float)
        z = np.array([float(v_fwd_meas), 0.0], dtype=float)
        y = z - h

        # 解析雅可比 H_v = dh/dx (2x8)
        H_v = np.zeros((2, 8), dtype=float)
        H_v[0, 2] = c
        H_v[0, 3] = s
        H_v[0, 4] = -s * vx + c * vy   # = vyb
        H_v[1, 2] = -s
        H_v[1, 3] = c
        H_v[1, 4] = -c * vx - s * vy   # = -vxb

        R_v = np.diag([self.wheel_vel_std**2, self.nhc_lat_std**2])
        S = H_v @ self.P @ H_v.T + R_v
        S_inv = np.linalg.inv(S)
        nis = float(y.T @ S_inv @ y)

        # 防止轮速打滑或剧烈异常污染速度估计
        if nis > 18.42:
            _, min_eig = self._ensure_psd(self.P)
            return {"accepted": False, "nis": nis, "min_eig": min_eig, "innovation": y}

        K = self.P @ H_v.T @ S_inv
        self.x = self.x + K @ y
        self.x[4] = wrap_angle(self.x[4])
        I8 = np.eye(8, dtype=float)
        IKH = I8 - K @ H_v
        self.P = IKH @ self.P @ IKH.T + K @ R_v @ K.T
        self.P, min_eig = self._ensure_psd(self.P)
        return {"accepted": True, "nis": nis, "min_eig": min_eig, "innovation": y}
