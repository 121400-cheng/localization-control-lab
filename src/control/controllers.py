"""离散轨迹跟踪控制器库 (E06)：PID、Pure Pursuit 与 误差模型离散 LQR。"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from src.simulation.trajectories import wrap_angle


def compute_body_frame_errors(
    x: float, y: float, yaw: float,
    x_ref: float, y_ref: float, yaw_ref: float,
) -> tuple[float, float, float]:
    """将世界系跟踪误差投影至参考轨迹切线坐标系 (ex=纵向, ey=横向, eyaw=航向)。"""
    dx = x_ref - x
    dy = y_ref - y
    c = np.cos(yaw_ref)
    s = np.sin(yaw_ref)
    ex = float(c * dx + s * dy)
    ey = float(-s * dx + c * dy)
    eyaw = float(wrap_angle(yaw_ref - yaw))
    return ex, ey, eyaw


class DiscretePIDTracker:
    """离散 PID 轨迹跟踪控制器（纵向 P + 横向/航向 PID，带抗饱和与微分滤波）。"""

    def __init__(self, cfg: dict, max_speed: float = 3.0, min_speed: float = 0.0, max_yaw_rate: float = 1.8) -> None:
        self.k_v = float(cfg["k_v"])
        self.kp_lat = float(cfg["kp_lat"])
        self.ki_lat = float(cfg["ki_lat"])
        self.kd_lat = float(cfg["kd_lat"])
        self.kp_yaw = float(cfg["kp_yaw"])
        self.ki_yaw = float(cfg["ki_yaw"])
        self.kd_yaw = float(cfg["kd_yaw"])
        self.i_lim = float(cfg["integral_limit"])
        self.alpha = float(cfg["deriv_alpha"])
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_yaw_rate = max_yaw_rate
        self.reset()

    def reset(self) -> None:
        self.ey_int = 0.0
        self.ey_prev = 0.0
        self.ey_deriv = 0.0
        self.eyaw_int = 0.0
        self.eyaw_prev = 0.0
        self.eyaw_deriv = 0.0

    def compute(
        self,
        x: float, y: float, yaw: float,
        x_ref: float, y_ref: float, yaw_ref: float,
        v_ref: float, w_ref: float, dt: float,
    ) -> tuple[float, float, float]:
        ex, ey, eyaw = compute_body_frame_errors(x, y, yaw, x_ref, y_ref, yaw_ref)

        # 积分项（带限幅抗饱和）
        self.ey_int = float(np.clip(self.ey_int + ey * dt, -self.i_lim, self.i_lim))
        self.eyaw_int = float(np.clip(self.eyaw_int + eyaw * dt, -self.i_lim, self.i_lim))

        # 滤波微分项
        raw_dey = (ey - self.ey_prev) / max(dt, 1e-6)
        raw_deyaw = wrap_angle(eyaw - self.eyaw_prev) / max(dt, 1e-6)
        self.ey_deriv = (1.0 - self.alpha) * self.ey_deriv + self.alpha * raw_dey
        self.eyaw_deriv = (1.0 - self.alpha) * self.eyaw_deriv + self.alpha * raw_deyaw
        self.ey_prev = ey
        self.eyaw_prev = eyaw

        v_cmd = v_ref * np.cos(eyaw) + self.k_v * ex
        w_cmd = (
            w_ref
            + self.kp_lat * ey + self.ki_lat * self.ey_int + self.kd_lat * self.ey_deriv
            + self.kp_yaw * eyaw + self.ki_yaw * self.eyaw_int + self.kd_yaw * self.eyaw_deriv
        )
        return float(v_cmd), float(w_cmd), float(ey)


class PurePursuitTracker:
    """几何 Pure Pursuit 前视路径跟踪控制器。"""

    def __init__(self, cfg: dict, max_speed: float = 3.0, min_speed: float = 0.0, max_yaw_rate: float = 1.8) -> None:
        self.lookahead_m = float(cfg["lookahead_m"])
        self.min_lookahead_m = float(cfg["min_lookahead_m"])
        self.k_v = float(cfg["k_v"])
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_yaw_rate = max_yaw_rate

    def reset(self) -> None:
        pass

    def compute(
        self,
        x: float, y: float, yaw: float,
        ref_t: np.ndarray, ref_px: np.ndarray, ref_py: np.ndarray, ref_vx: np.ndarray, ref_vy: np.ndarray,
        idx_cur: int,
    ) -> tuple[float, float, float]:
        # 在参考轨迹上搜索距离当前位置 >= lookahead_m 的前视目标点
        target_idx = idx_cur
        n = len(ref_px)
        for k in range(idx_cur, n):
            d = float(np.hypot(ref_px[k] - x, ref_py[k] - y))
            if d >= self.lookahead_m:
                target_idx = k
                break
        else:
            target_idx = n - 1

        tx = float(ref_px[target_idx])
        ty = float(ref_py[target_idx])
        dx = tx - x
        dy = ty - y
        # 投影至车体系
        c = np.cos(yaw)
        s = np.sin(yaw)
        y_local = -s * dx + c * dy
        L = max(float(np.hypot(dx, dy)), self.min_lookahead_m)
        curvature = 2.0 * y_local / (L * L)

        v_ref = float(np.hypot(ref_vx[idx_cur], ref_vy[idx_cur]))
        ex_cur = float(c * (ref_px[idx_cur] - x) + s * (ref_py[idx_cur] - y))
        v_cmd = v_ref + 0.5 * self.k_v * ex_cur
        w_cmd = v_cmd * curvature
        ey_fb = float(-s * (ref_px[idx_cur] - x) + c * (ref_py[idx_cur] - y))
        return float(v_cmd), float(w_cmd), ey_fb


class DiscreteLQRTracker:
    """基于线性化跟踪误差模型的离散 LQR 控制器。

    误差动力学（围绕参考轨迹 (v_r, w_r) 线性化）：
        [ex_{k+1}, ey_{k+1}, eyaw_{k+1}]^T = A_d [ex_k, ey_k, eyaw_k]^T + B_d [du_v, du_w]^T
    通过求解离散代数黎卡提方程 (DARE) 得到最优反馈增益 K。
    """

    def __init__(self, cfg: dict, dt: float = 0.02) -> None:
        self.Q = np.diag([float(cfg["q_ex"]), float(cfg["q_ey"]), float(cfg["q_eyaw"])])
        self.R = np.diag([float(cfg["r_v"]), float(cfg["r_w"])])
        self.v_nom = float(cfg["v_ref_nom_mps"])
        self.dt = float(dt)
        self.K_nom = self._solve_gain(self.v_nom, 0.0, self.dt)

    def _solve_gain(self, v_r: float, w_r: float, dt: float) -> np.ndarray:
        A_c = np.array([
            [0.0,  w_r, 0.0],
            [-w_r, 0.0, v_r],
            [0.0,  0.0, 0.0],
        ], dtype=float)
        B_c = np.array([
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ], dtype=float)
        A_d = np.eye(3) + A_c * dt
        B_d = B_c * dt
        P = solve_discrete_are(A_d, B_d, self.Q, self.R)
        K = np.linalg.inv(self.R + B_d.T @ P @ B_d) @ (B_d.T @ P @ A_d)
        return K

    def reset(self) -> None:
        pass

    def compute(
        self,
        x: float, y: float, yaw: float,
        x_ref: float, y_ref: float, yaw_ref: float,
        v_ref: float, w_ref: float, dt: float,
    ) -> tuple[float, float, float]:
        ex, ey, eyaw = compute_body_frame_errors(x, y, yaw, x_ref, y_ref, yaw_ref)
        # 根据当前参考速度与角速度在线求解（低速时钳制避免失控）
        v_lin = max(v_ref, 0.5)
        K = self._solve_gain(v_lin, w_ref, dt)
        e_vec = np.array([ex, ey, eyaw], dtype=float)
        du = K @ e_vec
        v_cmd = v_ref * np.cos(eyaw) + float(du[0])
        w_cmd = w_ref + float(du[1])
        return float(v_cmd), float(w_cmd), float(ey)
