"""二维移动机器人运动学与参考轨迹生成模块。

坐标系约定：
- 世界坐标系：ENU（x=东, y=北, z=上，右手系）
- 车体坐标系：FLU（x=前, y=左, z=上，右手系）
- 航向角 yaw：从东向（x轴）逆时针旋转至车体x轴为正，单位 rad
- 所有加速度均为去重力后的平面加速度 [m/s^2]
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """将角度归一化至 [-pi, pi) 区间。"""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class TrajectoryData:
    """真值轨迹数据结构（统一在真值时间轴上采样）。"""

    name: str
    t: np.ndarray          # 时间戳 [s], shape (N,)
    px: np.ndarray         # 东向位置 [m]
    py: np.ndarray         # 北向位置 [m]
    vx: np.ndarray         # 东向速度 [m/s]
    vy: np.ndarray         # 北向速度 [m/s]
    ax_world: np.ndarray   # 世界系东向加速度 [m/s^2]
    ay_world: np.ndarray   # 世界系北向加速度 [m/s^2]
    yaw: np.ndarray        # 航向角 [rad], ENU东向逆时针为正
    wz: np.ndarray         # 偏航角速度 [rad/s]
    ax_body: np.ndarray    # 车体系前向加速度 [m/s^2]（去重力）
    ay_body: np.ndarray    # 车体系左向加速度 [m/s^2]（去重力）


def world_to_body_accel(
    ax_w: np.ndarray, ay_w: np.ndarray, yaw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """将世界系平面加速度旋转到车体系 (R_wb = R_bw^T)。"""
    c = np.cos(yaw)
    s = np.sin(yaw)
    ax_b = c * ax_w + s * ay_w
    ay_b = -s * ax_w + c * ay_w
    return ax_b, ay_b


def _stop_and_go_profile(
    t: np.ndarray, cruise_speed: float = 2.0, accel: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成启停直线运动的一维 s(t), v(t), a(t)。

    循环周期 T=20s：
    - [0, 4): 匀加速 0 -> 2.0 m/s
    - [4, 10): 匀速 2.0 m/s
    - [10, 14): 匀减速 2.0 -> 0 m/s
    - [14, 20): 静止 0 m/s
    """
    period = 20.0
    t_acc = cruise_speed / accel  # 4.0s
    t_cruise = 6.0
    t_dec = t_acc                 # 4.0s

    d_acc = 0.5 * accel * t_acc**2
    d_cruise = cruise_speed * t_cruise
    d_dec = cruise_speed * t_dec - 0.5 * accel * t_dec**2
    d_period = d_acc + d_cruise + d_dec

    s = np.zeros_like(t, dtype=float)
    v = np.zeros_like(t, dtype=float)
    a = np.zeros_like(t, dtype=float)

    for i, ti in enumerate(t):
        cycles = math.floor(ti / period)
        tau = ti - cycles * period
        base = cycles * d_period
        if tau < t_acc:
            a[i] = accel
            v[i] = accel * tau
            s[i] = base + 0.5 * accel * tau**2
        elif tau < t_acc + t_cruise:
            dt = tau - t_acc
            a[i] = 0.0
            v[i] = cruise_speed
            s[i] = base + d_acc + cruise_speed * dt
        elif tau < t_acc + t_cruise + t_dec:
            dt = tau - t_acc - t_cruise
            a[i] = -accel
            v[i] = cruise_speed - accel * dt
            s[i] = base + d_acc + d_cruise + cruise_speed * dt - 0.5 * accel * dt**2
        else:
            a[i] = 0.0
            v[i] = 0.0
            s[i] = base + d_period
    return s, v, a


def generate_trajectory(
    name: str,
    duration_s: float = 60.0,
    rate_hz: float = 100.0,
    **kwargs,
) -> TrajectoryData:
    """生成指定名称的二维真值轨迹。

    支持名称：
    - stationary: 静止
    - const_velocity: 匀速直线
    - const_accel: 匀加速直线
    - circle: 圆周运动
    - s_curve: S形运动 (x=1.5t, y=2sin(0.35t))
    - stop_and_go: 加减速与启停
    """
    n_steps = int(round(duration_s * rate_hz))
    dt = 1.0 / rate_hz
    t = np.arange(n_steps, dtype=float) * dt

    if name == "stationary":
        px = np.zeros(n_steps)
        py = np.zeros(n_steps)
        vx = np.zeros(n_steps)
        vy = np.zeros(n_steps)
        ax_w = np.zeros(n_steps)
        ay_w = np.zeros(n_steps)
        yaw = np.zeros(n_steps)
        wz = np.zeros(n_steps)

    elif name == "const_velocity":
        speed = float(kwargs.get("speed_mps", 1.5))
        yaw0 = float(kwargs.get("yaw_rad", 0.0))
        vx = np.full(n_steps, speed * math.cos(yaw0))
        vy = np.full(n_steps, speed * math.sin(yaw0))
        px = vx * t
        py = vy * t
        ax_w = np.zeros(n_steps)
        ay_w = np.zeros(n_steps)
        yaw = np.full(n_steps, yaw0)
        wz = np.zeros(n_steps)

    elif name == "const_accel":
        a0 = float(kwargs.get("ax_mps2", 0.25))
        v0 = float(kwargs.get("initial_speed_mps", 0.0))
        px = v0 * t + 0.5 * a0 * t**2
        py = np.zeros(n_steps)
        vx = v0 + a0 * t
        vy = np.zeros(n_steps)
        ax_w = np.full(n_steps, a0)
        ay_w = np.zeros(n_steps)
        yaw = np.zeros(n_steps)
        wz = np.zeros(n_steps)

    elif name == "circle":
        radius = float(kwargs.get("radius_m", 10.0))
        omega = float(kwargs.get("omega_radps", 0.2))
        theta = omega * t
        px = radius * np.sin(theta)
        py = radius * (1.0 - np.cos(theta))
        vx = radius * omega * np.cos(theta)
        vy = radius * omega * np.sin(theta)
        ax_w = -radius * omega**2 * np.sin(theta)
        ay_w = radius * omega**2 * np.cos(theta)
        # 切线方向即航向角：t=0时朝东(0 rad)，逆时针增加
        yaw = wrap_angle(theta)
        wz = np.full(n_steps, omega)

    elif name == "s_curve":
        vx_c = float(kwargs.get("vx_const_mps", 1.5))
        amp = float(kwargs.get("y_amp_m", 2.0))
        omega = float(kwargs.get("y_omega_radps", 0.35))
        px = vx_c * t
        py = amp * np.sin(omega * t)
        vx = np.full(n_steps, vx_c)
        vy = amp * omega * np.cos(omega * t)
        ax_w = np.zeros(n_steps)
        ay_w = -amp * omega**2 * np.sin(omega * t)
        # 航向角沿速度切线方向，解析求导得到角速度 wz = (vx*ay - vy*ax)/(vx^2 + vy^2)
        yaw = np.arctan2(vy, vx)
        speed_sq = vx**2 + vy**2
        wz = (vx * ay_w - vy * ax_w) / speed_sq

    elif name == "stop_and_go":
        cruise_speed = float(kwargs.get("cruise_speed_mps", 2.0))
        accel = float(kwargs.get("accel_mps2", 0.5))
        s, v, a = _stop_and_go_profile(t, cruise_speed=cruise_speed, accel=accel)
        px = s
        py = np.zeros(n_steps)
        vx = v
        vy = np.zeros(n_steps)
        ax_w = a
        ay_w = np.zeros(n_steps)
        yaw = np.zeros(n_steps)
        wz = np.zeros(n_steps)

    else:
        raise ValueError(f"未知轨迹场景: {name}")

    ax_b, ay_b = world_to_body_accel(ax_w, ay_w, yaw)

    return TrajectoryData(
        name=name,
        t=t,
        px=px,
        py=py,
        vx=vx,
        vy=vy,
        ax_world=ax_w,
        ay_world=ay_w,
        yaw=yaw,
        wz=wz,
        ax_body=ax_b,
        ay_body=ay_b,
    )
