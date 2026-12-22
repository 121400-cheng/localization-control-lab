"""二维单轮车 (Unicycle) 运动学被控对象模型 (E06)。

连续模型：
    dx/dt   = v * cos(yaw)
    dy/dt   = v * sin(yaw)
    dyaw/dt = w

状态量：X = [x, y, yaw]^T
控制量：U = [v, w]^T
离散化：在常值零阶保持输入下采用精确圆弧积分（|w| 接近 0 时退化为二阶中点积分）。
"""

from __future__ import annotations

import numpy as np
from src.simulation.trajectories import wrap_angle


class UnicyclePlant:
    """二维单轮车离散仿真对象。"""

    def __init__(
        self,
        x0: float = 0.0,
        y0: float = 0.0,
        yaw0: float = 0.0,
        v_min: float = 0.0,
        v_max: float = 3.0,
        w_max: float = 1.8,
    ) -> None:
        self.x = float(x0)
        self.y = float(y0)
        self.yaw = float(wrap_angle(yaw0))
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.w_max = float(w_max)
        self.v_actual = 0.0
        self.w_actual = 0.0
        self.ax_body = 0.0
        self.ay_body = 0.0

    def step(self, v_cmd: float, w_cmd: float, dt: float) -> tuple[np.ndarray, bool]:
        """执行一步离散运动学更新，返回 (新状态 [x, y, yaw], 是否发生控制饱和)。"""
        v = float(np.clip(v_cmd, self.v_min, self.v_max))
        w = float(np.clip(w_cmd, -self.w_max, self.w_max))
        saturated = (abs(v - v_cmd) > 1e-9) or (abs(w - w_cmd) > 1e-9)

        # 车体系加速度近似（供闭环 IMU 模拟使用）
        self.ax_body = (v - self.v_actual) / max(dt, 1e-6)
        self.ay_body = v * w  # 向心加速度 v * omega

        if abs(w) < 1e-6:
            yaw_mid = self.yaw + 0.5 * w * dt
            self.x += v * np.cos(yaw_mid) * dt
            self.y += v * np.sin(yaw_mid) * dt
            self.yaw = float(wrap_angle(self.yaw + w * dt))
        else:
            yaw_new = self.yaw + w * dt
            self.x += (v / w) * (np.sin(yaw_new) - np.sin(self.yaw))
            self.y -= (v / w) * (np.cos(yaw_new) - np.cos(self.yaw))
            self.yaw = float(wrap_angle(yaw_new))

        self.v_actual = v
        self.w_actual = w
        return np.array([self.x, self.y, self.yaw], dtype=float), saturated

    @property
    def state(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw], dtype=float)
