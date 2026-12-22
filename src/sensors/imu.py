"""IMU传感器误差模型与纯惯性航位推算模块。

误差模型包含：
1. 加速度计与陀螺仪高斯白噪声
2. 固定初始零偏 (bax, bay, bgz)
3. 零偏随机游走（维纳过程：b_{k+1} = b_k + sigma_rw * sqrt(dt) * w_k）
4. 可选采样时间抖动

二维模型约定：采用去重力后的车体系平面加速度 (ax_b, ay_b) 与偏航角速度 wz。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.simulation.trajectories import TrajectoryData, wrap_angle


@dataclass
class IMUData:
    """IMU采样序列数据结构。"""

    t: np.ndarray            # 实际采样时间戳 [s]
    dt: np.ndarray           # 相邻采样间隔 [s]（首项为 nominal dt）
    ax: np.ndarray           # 测量车体系前向加速度 [m/s^2]
    ay: np.ndarray           # 测量车体系左向加速度 [m/s^2]
    wz: np.ndarray           # 测量偏航角速度 [rad/s]
    true_bax: np.ndarray     # 真实 ax 零偏 [m/s^2]（仅分析用，算法不可读取）
    true_bay: np.ndarray     # 真实 ay 零偏 [m/s^2]
    true_bgz: np.ndarray     # 真实 wz 零偏 [rad/s]


def generate_imu_stream(
    traj: TrajectoryData,
    seed: int,
    accel_noise_std: float = 0.03,
    gyro_noise_std: float = 0.002,
    accel_bias: tuple[float, float] = (0.02, 0.02),
    gyro_bias: float = 0.003,
    accel_bias_rw_std: float = 0.0005,
    gyro_bias_rw_std: float = 0.0001,
    enable_bias_rw: bool = True,
    jitter_std_s: float = 0.0,
    rate_stride: int = 1,
) -> IMUData:
    """由真值轨迹生成带误差的 IMU 测量序列。

    参数 rate_stride 用于下采样模拟不同 IMU 频率（如 100Hz -> 50Hz/20Hz）。
    """
    rng = np.random.default_rng(seed)

    t_nom = traj.t[::rate_stride].copy()
    ax_true = traj.ax_body[::rate_stride]
    ay_true = traj.ay_body[::rate_stride]
    wz_true = traj.wz[::rate_stride]
    n = len(t_nom)

    dt_nom = float(t_nom[1] - t_nom[0]) if n > 1 else 0.01

    if jitter_std_s > 0.0 and n > 1:
        jitter = rng.normal(0.0, jitter_std_s, size=n)
        jitter[0] = 0.0
        t_meas = np.maximum.accumulate(np.clip(t_nom + jitter, 0.0, None))
        dt = np.empty(n, dtype=float)
        dt[0] = dt_nom
        dt[1:] = np.maximum(np.diff(t_meas), 1e-5)
    else:
        t_meas = t_nom
        dt = np.full(n, dt_nom, dtype=float)

    bax = np.full(n, float(accel_bias[0]), dtype=float)
    bay = np.full(n, float(accel_bias[1]), dtype=float)
    bgz = np.full(n, float(gyro_bias), dtype=float)

    if enable_bias_rw and n > 1:
        sq_dt = np.sqrt(dt[1:])
        if accel_bias_rw_std > 0.0:
            bax[1:] = bax[0] + np.cumsum(rng.normal(0.0, accel_bias_rw_std * sq_dt))
            bay[1:] = bay[0] + np.cumsum(rng.normal(0.0, accel_bias_rw_std * sq_dt))
        if gyro_bias_rw_std > 0.0:
            bgz[1:] = bgz[0] + np.cumsum(rng.normal(0.0, gyro_bias_rw_std * sq_dt))

    na_x = rng.normal(0.0, accel_noise_std, size=n) if accel_noise_std > 0.0 else 0.0
    na_y = rng.normal(0.0, accel_noise_std, size=n) if accel_noise_std > 0.0 else 0.0
    ng_z = rng.normal(0.0, gyro_noise_std, size=n) if gyro_noise_std > 0.0 else 0.0

    ax_meas = ax_true + bax + na_x
    ay_meas = ay_true + bay + na_y
    wz_meas = wz_true + bgz + ng_z

    return IMUData(
        t=t_meas,
        dt=dt,
        ax=ax_meas,
        ay=ay_meas,
        wz=wz_meas,
        true_bax=bax,
        true_bay=bay,
        true_bgz=bgz,
    )


def strapdown_ins_integrate(
    imu: IMUData,
    p0: tuple[float, float],
    v0: tuple[float, float],
    yaw0: float,
) -> dict[str, np.ndarray]:
    """纯 IMU 捷联惯导二维积分（无任何外部观测校正）。

    离散积分公式：
        yaw_{k+1} = yaw_k + wz_k * dt
        a_world = R(yaw_k) * [ax_k, ay_k]^T
        p_{k+1} = p_k + v_k * dt + 0.5 * a_world * dt^2
        v_{k+1} = v_k + a_world * dt
    """
    n = len(imu.t)
    px = np.zeros(n, dtype=float)
    py = np.zeros(n, dtype=float)
    vx = np.zeros(n, dtype=float)
    vy = np.zeros(n, dtype=float)
    yaw = np.zeros(n, dtype=float)

    px[0], py[0] = p0
    vx[0], vy[0] = v0
    yaw[0] = yaw0

    for k in range(n - 1):
        dt = float(imu.dt[k + 1])
        c = np.cos(yaw[k])
        s = np.sin(yaw[k])
        ax_w = c * imu.ax[k] - s * imu.ay[k]
        ay_w = s * imu.ax[k] + c * imu.ay[k]

        px[k + 1] = px[k] + vx[k] * dt + 0.5 * ax_w * dt * dt
        py[k + 1] = py[k] + vy[k] * dt + 0.5 * ay_w * dt * dt
        vx[k + 1] = vx[k] + ax_w * dt
        vy[k + 1] = vy[k] + ay_w * dt
        yaw[k + 1] = float(wrap_angle(yaw[k] + imu.wz[k] * dt))

    return {"t": imu.t, "px": px, "py": py, "vx": vx, "vy": vy, "yaw": yaw}
