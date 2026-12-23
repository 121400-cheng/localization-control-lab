"""常速度线性卡尔曼滤波器 (Constant Velocity Kalman Filter, CV-KF)。

独立实现，不调用任何现成卡尔曼滤波库。
状态向量：X = [px, py, vx, vy]^T
观测向量：z = [px, py]^T
"""

from __future__ import annotations

import numpy as np


class ConstantVelocityKF:
    """二维常速度模型线性卡尔曼滤波器。"""

    def __init__(
        self,
        accel_process_std: float = 0.6,
        gnss_pos_std: float = 0.5,
        init_pos_std: float = 2.0,
        init_vel_std: float = 2.0,
        use_joseph_form: bool = True,
        enable_gating: bool = False,
        gate_chi2: float = 13.816,
        max_consecutive_rejects: int = 0,
        cov_inflate_factor: float = 10.0,
    ) -> None:
        self.accel_process_std = float(accel_process_std)
        self.gnss_pos_std = float(gnss_pos_std)
        self.use_joseph_form = bool(use_joseph_form)
        self.enable_gating = bool(enable_gating)
        self.gate_chi2 = float(gate_chi2)
        self.max_consecutive_rejects = int(max_consecutive_rejects)
        self.cov_inflate_factor = float(cov_inflate_factor)
        self.consecutive_rejects = 0
        self.lockout_resets = 0

        self.x = np.zeros(4, dtype=float)
        self.P = np.diag([
            init_pos_std**2,
            init_pos_std**2,
            init_vel_std**2,
            init_vel_std**2,
        ]).astype(float)

        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=float)
        self.R = np.diag([gnss_pos_std**2, gnss_pos_std**2]).astype(float)
        self.initialized = False

    def initialize(self, px: float, py: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self.x = np.array([px, py, vx, vy], dtype=float)
        self.initialized = True
        self.consecutive_rejects = 0
        self.lockout_resets = 0

    def _build_F_Q(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """构建离散状态转移矩阵 F 与白加速度过程噪声协方差 Q。"""
        F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)
        q = self.accel_process_std**2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = q * np.array([
            [0.25 * dt4, 0.0,        0.5 * dt3, 0.0      ],
            [0.0,        0.25 * dt4, 0.0,       0.5 * dt3],
            [0.5 * dt3,  0.0,        dt2,       0.0      ],
            [0.0,        0.5 * dt3,  0.0,       dt2      ],
        ], dtype=float)
        return F, Q

    def predict(self, dt: float) -> None:
        """执行一次离散状态预测。"""
        if dt <= 0.0:
            return
        F, Q = self._build_F_Q(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, z: np.ndarray) -> dict[str, float | bool | np.ndarray]:
        """使用 GNSS 位置观测执行测量更新。"""
        z = np.asarray(z, dtype=float).reshape(2)
        if not self.initialized:
            self.initialize(float(z[0]), float(z[1]))
            return {
                "accepted": True,
                "innovation": np.zeros(2),
                "nis": 0.0,
                "min_eig": float(np.min(np.linalg.eigvalsh(self.P))),
            }

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        S_inv = np.linalg.inv(S)
        nis = float(y.T @ S_inv @ y)

        if self.enable_gating and nis > self.gate_chi2:
            self.consecutive_rejects += 1
            if self.max_consecutive_rejects > 0 and self.consecutive_rejects >= self.max_consecutive_rejects:
                # 连续拒收触发软重初始化：放大位置/速度协方差并接受当前观测，防止门限锁死
                self.P[0:2, 0:2] *= self.cov_inflate_factor
                self.P[0, 0] = max(self.P[0, 0], self.R[0, 0] * self.cov_inflate_factor)
                self.P[1, 1] = max(self.P[1, 1], self.R[1, 1] * self.cov_inflate_factor)
                self.P[2:4, 2:4] *= 2.0
                self.P = 0.5 * (self.P + self.P.T)
                self.x[0] = float(z[0])
                self.x[1] = float(z[1])
                self.consecutive_rejects = 0
                self.lockout_resets += 1
                return {
                    "accepted": True,
                    "lockout_reset": True,
                    "innovation": y,
                    "nis": nis,
                    "min_eig": float(np.min(np.linalg.eigvalsh(self.P))),
                }
            return {
                "accepted": False,
                "lockout_reset": False,
                "innovation": y,
                "nis": nis,
                "min_eig": float(np.min(np.linalg.eigvalsh(self.P))),
            }

        self.consecutive_rejects = 0

        K = self.P @ self.H.T @ S_inv
        self.x = self.x + K @ y

        I4 = np.eye(4, dtype=float)
        if self.use_joseph_form:
            IKH = I4 - K @ self.H
            self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        else:
            self.P = (I4 - K @ self.H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)

        return {
            "accepted": True,
            "innovation": y,
            "nis": nis,
            "min_eig": float(np.min(np.linalg.eigvalsh(self.P))),
        }
