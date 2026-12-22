"""NCLT 公开数据集读取、坐标转换与重力补偿模块 (E07)。

参考官方数据格式说明 (https://robots.engin.umich.edu/nclt/nclt.pdf)：
- 时间戳单位：微秒 (utime, 1e-6 s)
- gps.csv 列：[utime, mode, num_sats, lat(rad), lon(rad), alt(m), track(rad), speed(m/s)]
  注意：NCLT gps.csv 中 lat/lon 默认为弧度 (radians)！
- ms25.csv 列：[utime, mag_x, mag_y, mag_z, accel_x, accel_y, accel_z, rot_r, rot_p, rot_h]
  单位：加速度 m/s^2（含重力），角速度 rad/s，NCLT 车体系默认采用 NED/FRD 约定（x前, y右, z下）
- groundtruth_*.csv 列：[utime, x, y, z, roll, pitch, yaw]
  单位：米与弧度；世界系为北-东-地 (NED)，参考真值来自离线激光 SLAM + RTK/GPS 融合平滑。

坐标系转换：
- NED -> ENU 位置映射: x_ENU = y_NED (East), y_ENU = x_NED (North), z_ENU = -z_NED (Up)
- 航向角映射: yaw_ENU = wrap(pi/2 - yaw_NED)
- FRD (前右下) -> FLU (前左上) 加速度/角速度映射: ax_FLU = ax_FRD, ay_FLU = -ay_FRD, az_FLU = -az_FRD, wz_FLU = -wz_FRD
- 三维重力补偿：使用参考姿态 (roll, pitch) 计算车体系重力投影并在转换到平面之前扣除！
  严禁直接将原始三维加速度当作已去重力的二维加速度。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer

from src.simulation.trajectories import wrap_angle


GRAVITY_MPS2 = 9.80665


def lla_to_enu(
    lat_rad: np.ndarray,
    lon_rad: np.ndarray,
    alt_m: np.ndarray,
    lat0_rad: float,
    lon0_rad: float,
    alt0_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用 pyproj 将 WGS84 经纬度 (弧度) 转换为局部切平面 ENU 坐标 [m]。"""
    lat_deg = np.rad2deg(lat_rad)
    lon_deg = np.rad2deg(lon_rad)
    lat0_deg = float(np.rad2deg(lat0_rad))
    lon0_deg = float(np.rad2deg(lon0_rad))

    transformer_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    x0, y0, z0 = transformer_ecef.transform(lon0_deg, lat0_deg, alt0_m)
    x, y, z = transformer_ecef.transform(lon_deg, lat_deg, alt_m)

    dx, dy, dz = x - x0, y - y0, z - z0
    slat, clat = np.sin(lat0_rad), np.cos(lat0_rad)
    slon, clon = np.sin(lon0_rad), np.cos(lon0_rad)

    east = -slon * dx + clon * dy
    north = -slat * clon * dx - slat * slon * dy + clat * dz
    up = clat * clon * dx + clat * slon * dy + slat * dz
    return east, north, up


def ned_to_enu_pos(north: np.ndarray, east: np.ndarray, down: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NED -> ENU 位置变换。"""
    return east.copy(), north.copy(), -down.copy()


def ned_yaw_to_enu_yaw(yaw_ned: np.ndarray) -> np.ndarray:
    """NED 航向角 (北向顺时针为正) -> ENU 航向角 (东向逆时针为正)。"""
    return wrap_angle(0.5 * np.pi - yaw_ned)


def compensate_gravity_frd_to_flu_2d(
    accel_frd: np.ndarray,
    roll_ned: np.ndarray,
    pitch_ned: np.ndarray,
    g_mps2: float = GRAVITY_MPS2,
) -> tuple[np.ndarray, np.ndarray]:
    """对 NED/FRD 约定下的 3D 加速度计比力执行重力补偿，并转换为 FLU 车体系平面加速度。

    静止水平放置时，FRD 加速度计测量比力约为 [0, 0, -g]（因为支持力朝上 -z_FRD）。
    倾斜 (roll, pitch) 时，重力在 FRD 车体系中的比力分量约为：
        f_g_FRD = g * [sin(pitch), -sin(roll)*cos(pitch), -cos(roll)*cos(pitch)]
    扣除重力比力得到线性运动加速度 a_FRD = f_meas - f_g_FRD，
    再翻转为 FLU (前-左-上): ax_FLU = a_x_FRD, ay_FLU = -a_y_FRD。
    """
    sp = np.sin(pitch_ned)
    cp = np.cos(pitch_ned)
    sr = np.sin(roll_ned)
    cr = np.cos(roll_ned)

    gx_frd = g_mps2 * sp
    gy_frd = -g_mps2 * sr * cp
    # gz_frd = -g_mps2 * cr * cp

    ax_frd_lin = accel_frd[:, 0] - gx_frd
    ay_frd_lin = accel_frd[:, 1] - gy_frd

    ax_flu = ax_frd_lin
    ay_flu = -ay_frd_lin
    return ax_flu, ay_flu


def load_nclt_window(
    gt_path: str | Path,
    gps_path: str | Path,
    ms25_path: str | Path,
    t_start_s: float = 300.0,
    duration_s: float = 120.0,
) -> dict:
    """读取 NCLT 单个时间窗口的 GPS、IMU 与参考位姿，完成时间戳对齐与有效性检查。

    严格遵守：不使用完整测试轨迹拟合坐标变换来消除定位误差；
    仅用窗口起点单个参考点确定局部 ENU 原点，GPS 与 GT 之间不做轨迹配准/拟合。
    """
    gt_cols = ["utime", "x_n", "y_e", "z_d", "roll", "pitch", "yaw"]
    gt_df = pd.read_csv(gt_path, header=None, names=gt_cols, low_memory=False)
    for c in gt_cols:
        gt_df[c] = pd.to_numeric(gt_df[c], errors="coerce")
    gt_df = gt_df.dropna().reset_index(drop=True)
    t0_us = float(gt_df["utime"].iloc[0])
    gt_df["t"] = (gt_df["utime"] - t0_us) * 1e-6
    t_end_s = t_start_s + duration_s
    gt_w = gt_df[(gt_df["t"] >= t_start_s) & (gt_df["t"] <= t_end_s)].copy().reset_index(drop=True)

    gps_cols = ["utime", "mode", "num_sats", "lat", "lon", "alt", "track", "speed"]
    gps_df = pd.read_csv(gps_path, header=None, names=gps_cols)
    gps_df["t"] = (gps_df["utime"] - t0_us) * 1e-6
    # 有效性筛选：mode == 3 (3D fix) 且经纬度/高程有限（NCLT gps.csv 中部分记录 num_sats 固定为 0，故以 mode 与数值有效性为准）
    valid_mask = (
        (gps_df["mode"] == 3)
        & np.isfinite(gps_df["lat"])
        & np.isfinite(gps_df["lon"])
        & np.isfinite(gps_df["alt"])
    )
    gps_w = gps_df[(gps_df["t"] >= t_start_s) & (gps_df["t"] <= t_end_s) & valid_mask].copy().reset_index(drop=True)

    imu_cols = ["utime", "mag_x", "mag_y", "mag_z", "ax", "ay", "az", "wx", "wy", "wz"]
    imu_df = pd.read_csv(ms25_path, header=None, names=imu_cols).dropna()
    imu_df["t"] = (imu_df["utime"] - t0_us) * 1e-6
    imu_w = imu_df[(imu_df["t"] >= t_start_s) & (imu_df["t"] <= t_end_s)].copy().reset_index(drop=True)

    # 时间戳单调性与重复检查
    gps_non_mono = int(np.sum(np.diff(gps_w["t"].values) <= 0)) if len(gps_w) > 1 else 0
    imu_non_mono = int(np.sum(np.diff(imu_w["t"].values) <= 0)) if len(imu_w) > 1 else 0

    # 将真值从 NED 转到局部 ENU（以窗口起点为局部原点）
    gx_e, gy_n, gz_u = ned_to_enu_pos(gt_w["x_n"].values, gt_w["y_e"].values, gt_w["z_d"].values)
    gx_e -= gx_e[0]
    gy_n -= gy_n[0]
    gz_u -= gz_u[0]
    gt_yaw_enu = ned_yaw_to_enu_yaw(gt_w["yaw"].values)

    # GPS 经纬度转局部 ENU（仅以窗口首帧 GPS 对齐起点，绝不使用整段轨迹拟合！）
    lat_r = gps_w["lat"].values
    lon_r = gps_w["lon"].values
    alt_m = gps_w["alt"].values
    # 兼容检查：若值绝对值 > pi，说明文件为度而非弧度
    if len(lat_r) > 0 and np.max(np.abs(lat_r)) > np.pi:
        lat_r = np.deg2rad(lat_r)
        lon_r = np.deg2rad(lon_r)
    g_e, g_n, g_u = lla_to_enu(lat_r, lon_r, alt_m, float(lat_r[0]), float(lon_r[0]), float(alt_m[0]))

    # 在 IMU 时间轴上插值获取参考姿态，用于严格重力补偿
    roll_i = np.interp(imu_w["t"].values, gt_w["t"].values, gt_w["roll"].values)
    pitch_i = np.interp(imu_w["t"].values, gt_w["t"].values, gt_w["pitch"].values)
    accel_frd = imu_w[["ax", "ay", "az"]].values
    ax_flu, ay_flu = compensate_gravity_frd_to_flu_2d(accel_frd, roll_i, pitch_i)
    wz_flu = -imu_w["wz"].values  # FRD z向下 -> FLU z向上

    return {
        "gt": {
            "t": gt_w["t"].values,
            "px": gx_e,
            "py": gy_n,
            "yaw": gt_yaw_enu,
        },
        "gps": {
            "t": gps_w["t"].values,
            "px": g_e,
            "py": g_n,
            "num_sats": gps_w["num_sats"].values,
            "mode": gps_w["mode"].values,
        },
        "imu": {
            "t": imu_w["t"].values,
            "ax_flu": ax_flu,
            "ay_flu": ay_flu,
            "wz_flu": wz_flu,
            "raw_az": accel_frd[:, 2],
        },
        "diagnostics": {
            "gt_samples": len(gt_w),
            "gps_valid_samples": len(gps_w),
            "imu_samples": len(imu_w),
            "gps_non_monotonic": gps_non_mono,
            "imu_non_monotonic": imu_non_mono,
            "mean_raw_az_mps2": float(np.mean(accel_frd[:, 2])),
            "mean_comp_ax_flu_mps2": float(np.mean(ax_flu)),
            "mean_comp_ay_flu_mps2": float(np.mean(ay_flu)),
        },
    }
