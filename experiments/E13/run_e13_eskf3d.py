"""E13: 三维 15 维 ESKF + 天线杆臂补偿 + 免外部姿态真值的 NCLT 三维实测验证。

严格不覆盖已冻结的 E00–E12 结果；输出至 out/E13/ 与 reports/figures/E13/。

实验内容：
1. SO(3) 流形中心差分雅可比数值校验 (Fx, H_gnss, H_vel)
2. 合成三维起伏坡道 + 杆臂外参 l_b=[0.45,-0.20,0.85]m + 10s GNSS 失锁实验 (10 独立种子 300~309)：
   定量证明：在坡度起伏路段，不借用外部姿态真值时 2D-EKF 因重力投影污染显著退化，
   而 15 维 3D-ESKF 可纯靠加速度计/陀螺仪在线自估计横滚/俯仰并精确补偿天线杆臂与三维失锁漂移。
3. 真实 NCLT 跨日期三维回放 (2012-01-08 winA/winB & 2012-01-15 winC/winD)：
   完全移除 E07/E11 中借用 groundtruth roll/pitch 去重力的外部依赖，
   直接输入原始三轴 ms25.csv + gps.csv + wheels.csv，对比无外援 2D-EKF 与自包含 15 维 3D-ESKF，
   并利用精确 SO(3) 基底变换评估 3D-ESKF 在线估计的真实 Roll / Pitch 姿态精度。
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.datasets.nclt import lla_to_enu, ned_to_enu_pos
from src.estimation.eskf3d import (
    GNSSIMU3DESKF,
    GRAVITY_ENU,
    check_eskf3d_jacobians_numerical,
    euler_zyx_to_quat,
    quat_to_euler_zyx,
    quat_to_rotmat,
    skew,
)
from src.estimation.robust_ekf import RobustAdaptiveEKF
from src.simulation.trajectories import wrap_angle
from src.evaluation.metrics import compute_position_errors, compute_rmse, compute_p95
from src.utils import PROJECT_ROOT, ensure_dir, setup_matplotlib_style


T_NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
T_FLU_TO_FRD = np.diag([1.0, -1.0, -1.0]).astype(float)


def _generate_3d_hilly_trajectory(duration_s: float = 50.0, rate_hz: float = 100.0) -> dict:
    """生成带三维起伏坡度与转弯侧倾的移动机器人轨迹及精确 SO(3) 比力/角速度真值。"""
    n = int(round(duration_s * rate_hz))
    dt = 1.0 / rate_hz
    t = np.arange(n, dtype=float) * dt

    px = 1.5 * t
    py = 3.0 * np.sin(0.35 * t)
    pz = 2.4 * np.sin(0.22 * t)  # 起伏高度 ±2.4m，最大坡度约 ±19 deg

    vx = np.full(n, 1.5)
    vy = 3.0 * 0.35 * np.cos(0.35 * t)
    vz = 2.4 * 0.22 * np.cos(0.22 * t)

    ax = np.zeros(n)
    ay = -3.0 * (0.35**2) * np.sin(0.35 * t)
    az = -2.4 * (0.22**2) * np.sin(0.22 * t)

    v_horiz = np.hypot(vx, vy)
    yaw = np.arctan2(vy, vx)
    # 车体俯仰沿爬坡切线方向（ENU/FLU ZYX 约定：车头上仰对应 pitch < 0）
    pitch = -np.arctan2(vz, v_horiz)
    roll = 0.15 * np.sin(0.35 * t)  # 侧倾 ±8.6 deg

    R_seq = np.zeros((n, 3, 3), dtype=float)
    f_true = np.zeros((n, 3), dtype=float)
    for i in range(n):
        q_i = euler_zyx_to_quat(float(roll[i]), float(pitch[i]), float(yaw[i]))
        R_i = quat_to_rotmat(q_i)
        R_seq[i] = R_i
        aw_i = np.array([ax[i], ay[i], az[i]])
        f_true[i] = R_i.T @ (aw_i - GRAVITY_ENU)

    # 由 R_i^T R_{i+1} = Exp(w_b * dt) 精确反解车体系角速度真值
    w_true = np.zeros((n, 3), dtype=float)
    for i in range(n - 1):
        dR = R_seq[i].T @ R_seq[i + 1]
        # Log(dR) 小角度精确反解
        cos_th = float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))
        th = float(np.arccos(cos_th))
        vee = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) * 0.5
        if th < 1e-8:
            w_true[i] = vee / dt
        else:
            w_true[i] = (th / (np.sin(th) * dt)) * vee
    w_true[-1] = w_true[-2]
    vb_fwd = np.array([float((R_seq[i].T @ np.array([vx[i], vy[i], vz[i]]))[0]) for i in range(n)])

    return {
        "t": t, "dt": dt,
        "p": np.column_stack([px, py, pz]),
        "v": np.column_stack([vx, vy, vz]),
        "roll": roll, "pitch": pitch, "yaw": yaw,
        "R": R_seq, "f_true": f_true, "w_true": w_true, "vb_fwd": vb_fwd,
    }


def _run_synthetic_3d_benchmark() -> tuple[pd.DataFrame, dict]:
    tr = _generate_3d_hilly_trajectory(duration_s=50.0, rate_hz=100.0)
    t = tr["t"]
    dt = tr["dt"]
    n = len(t)
    lever_true = np.array([0.45, -0.20, 0.85], dtype=float)
    eval_mask = t >= 5.0
    seeds = list(range(300, 310))

    rows = []
    seed0_traces = {}

    for cond in ["normal_3d_hill", "outage10s_3d_hill"]:
        has_outage = (cond == "outage10s_3d_hill")
        for seed in seeds:
            rng = np.random.default_rng(seed)
            ba_true = np.array([0.04, -0.03, 0.05])
            bg_true = np.array([0.003, -0.002, 0.004])
            f_m = tr["f_true"] + ba_true + rng.normal(0.0, 0.04, size=(n, 3))
            w_m = tr["w_true"] + bg_true + rng.normal(0.0, 0.0025, size=(n, 3))
            v_wh = tr["vb_fwd"] + rng.normal(0.0, 0.05, size=n)

            # 5Hz 天线位置 GNSS 测量 z_ant = p + R * l_b + noise
            gnss_map = {}
            for i in range(0, n, 20):
                nse = rng.normal(0.0, [0.4, 0.4, 0.7])
                if has_outage and (20.0 <= t[i] < 30.0):
                    continue
                z_ant = tr["p"][i] + tr["R"][i] @ lever_true + nse
                gnss_map[i] = z_ant

            # 初始自对准横滚/俯仰（完全不用真值 roll/pitch！）
            r0_est, p0_est = GNSSIMU3DESKF.align_roll_pitch_from_gravity(f_m[0])
            yaw0 = float(tr["yaw"][0])
            z0 = gnss_map[0]
            v0 = tr["v"][0]

            # 1) 2D EKF（无外部姿态真值外援，直接喂原始 fx, fy, wz + 轮速 NHC）
            ekf2d = RobustAdaptiveEKF(
                accel_noise_std=0.10, gyro_noise_std=0.005,
                gnss_pos_std=0.4, use_huber=True, use_adaptive_R=False,
                wheel_vel_std=0.08, nhc_lat_std=0.05,
            )
            ekf2d.initialize(0.0, (float(z0[0]), float(z0[1])), (float(v0[0]), float(v0[1])), yaw0)

            # 2) 3D ESKF（忽略杆臂）
            eskf_no_l = GNSSIMU3DESKF(
                accel_noise_std=0.06, gyro_noise_std=0.004,
                gnss_pos_std_xy=0.4, gnss_pos_std_z=0.7,
                lever_arm_b=(0.0, 0.0, 0.0), use_huber=True,
            )
            eskf_no_l.initialize(z0, v0, r0_est, p0_est, yaw0, p0_is_antenna=False)

            # 3) 3D ESKF（含精确杆臂外参补偿）
            eskf_l = GNSSIMU3DESKF(
                accel_noise_std=0.06, gyro_noise_std=0.004,
                gnss_pos_std_xy=0.4, gnss_pos_std_z=0.7,
                lever_arm_b=tuple(lever_true), use_huber=True,
            )
            eskf_l.initialize(z0, v0, r0_est, p0_est, yaw0, p0_is_antenna=True)

            # 4) 3D ESKF（杆臂补偿 + 3D 轮速/NHC）
            eskf_lw = GNSSIMU3DESKF(
                accel_noise_std=0.06, gyro_noise_std=0.004,
                gnss_pos_std_xy=0.4, gnss_pos_std_z=0.7,
                lever_arm_b=tuple(lever_true), use_huber=True,
                wheel_vel_std=0.08, nhc_yz_std=0.05,
            )
            eskf_lw.initialize(z0, v0, r0_est, p0_est, yaw0, p0_is_antenna=True)

            p2d = np.zeros((n, 2))
            p_nol = np.zeros((n, 3))
            p_l = np.zeros((n, 3))
            p_lw = np.zeros((n, 3))
            eul_lw = np.zeros((n, 3))

            for i in range(n):
                if i > 0:
                    ekf2d.predict(np.array([f_m[i - 1, 0], f_m[i - 1, 1], w_m[i - 1, 2]]), dt, record_history=False)
                    eskf_no_l.predict(f_m[i - 1], w_m[i - 1], dt)
                    eskf_l.predict(f_m[i - 1], w_m[i - 1], dt)
                    eskf_lw.predict(f_m[i - 1], w_m[i - 1], dt)
                    if i % 2 == 0:
                        ekf2d.update_wheel_nhc(float(v_wh[i]))
                        eskf_lw.update_wheel_nhc(float(v_wh[i]))
                if i in gnss_map and i > 0:
                    zg = gnss_map[i]
                    ekf2d.update_robust(zg[0:2])
                    eskf_no_l.update_gnss(zg, use_3d=True)
                    eskf_l.update_gnss(zg, use_3d=True)
                    eskf_lw.update_gnss(zg, use_3d=True)

                p2d[i] = ekf2d.x[0:2]
                p_nol[i] = eskf_no_l.p
                p_l[i] = eskf_l.p
                p_lw[i] = eskf_lw.p
                eul_lw[i] = eskf_lw.euler_zyx

            roll_err_deg = float(np.rad2deg(compute_rmse(wrap_angle(eul_lw[eval_mask, 0] - tr["roll"][eval_mask]))))
            pitch_err_deg = float(np.rad2deg(compute_rmse(wrap_angle(eul_lw[eval_mask, 1] - tr["pitch"][eval_mask]))))
            yaw_err_deg = float(np.rad2deg(compute_rmse(wrap_angle(eul_lw[eval_mask, 2] - tr["yaw"][eval_mask]))))

            for mname, pos_arr, is3d in [
                ("2d_ekf_no_att_cheat_wheel", p2d, False),
                ("3d_eskf_no_lever", p_nol, True),
                ("3d_eskf_lever", p_l, True),
                ("3d_eskf_lever_wheel_nhc", p_lw, True),
            ]:
                e2 = compute_position_errors(pos_arr[:, 0], pos_arr[:, 1], tr["p"][:, 0], tr["p"][:, 1])
                e3 = np.linalg.norm(pos_arr - tr["p"], axis=1) if is3d else np.full(n, np.nan)
                out_end = float(e2[2999]) if has_outage else float("nan")
                rows.append({
                    "condition": cond,
                    "method": mname,
                    "seed": seed,
                    "rmse_2d_m": compute_rmse(e2[eval_mask]),
                    "rmse_3d_m": compute_rmse(e3[eval_mask]) if is3d else float("nan"),
                    "outage_end_2d_m": out_end,
                    "roll_rmse_deg": roll_err_deg if mname == "3d_eskf_lever_wheel_nhc" else float("nan"),
                    "pitch_rmse_deg": pitch_err_deg if mname == "3d_eskf_lever_wheel_nhc" else float("nan"),
                    "yaw_rmse_deg": yaw_err_deg if mname == "3d_eskf_lever_wheel_nhc" else float("nan"),
                })

            if seed == 300 and has_outage:
                seed0_traces = {
                    "t": t, "true_pitch_deg": np.rad2deg(tr["pitch"]), "est_pitch_deg": np.rad2deg(eul_lw[:, 1]),
                    "true_roll_deg": np.rad2deg(tr["roll"]), "est_roll_deg": np.rad2deg(eul_lw[:, 0]),
                    "e2_2d": compute_position_errors(p2d[:, 0], p2d[:, 1], tr["p"][:, 0], tr["p"][:, 1]),
                    "e2_3d_l": compute_position_errors(p_l[:, 0], p_l[:, 1], tr["p"][:, 0], tr["p"][:, 1]),
                    "e2_3d_lw": compute_position_errors(p_lw[:, 0], p_lw[:, 1], tr["p"][:, 0], tr["p"][:, 1]),
                }

    df = pd.DataFrame(rows).groupby(["condition", "method"], sort=False).mean(numeric_only=True).reset_index()
    return df, seed0_traces


def _load_raw_3d_nclt_window(base_dir, date_tag: str, t_start_s: float, duration_s: float) -> dict:
    """加载 NCLT 原始三轴 IMU (不借用真值 roll/pitch!)、三维 GPS 与轮速。"""
    gt_cols = ["utime", "x_n", "y_e", "z_d", "roll", "pitch", "yaw"]
    gt_df = pd.read_csv(base_dir / f"groundtruth_{date_tag}.csv", header=None, names=gt_cols, low_memory=False)
    for c in gt_cols:
        gt_df[c] = pd.to_numeric(gt_df[c], errors="coerce")
    gt_df = gt_df.dropna().reset_index(drop=True)
    t0_us = float(gt_df["utime"].iloc[0])
    gt_df["t"] = (gt_df["utime"] - t0_us) * 1e-6
    t_end_s = t_start_s + duration_s
    gt_w = gt_df[(gt_df["t"] >= t_start_s) & (gt_df["t"] <= t_end_s)].drop_duplicates(subset=["t"]).sort_values("t").reset_index(drop=True)

    gx_e, gy_n, gz_u = ned_to_enu_pos(gt_w["x_n"].values, gt_w["y_e"].values, gt_w["z_d"].values)
    gx_e -= gx_e[0]; gy_n -= gy_n[0]; gz_u -= gz_u[0]

    # 精确将真值 NED/FRD 欧拉角通过 SO(3) 变换转到 ENU/FLU 欧拉角（仅用于离线姿态精度评估！）
    n_gt = len(gt_w)
    gt_roll_enu = np.zeros(n_gt)
    gt_pitch_enu = np.zeros(n_gt)
    gt_yaw_enu = np.zeros(n_gt)
    for i in range(n_gt):
        q_ned = euler_zyx_to_quat(float(gt_w["roll"].iloc[i]), float(gt_w["pitch"].iloc[i]), float(gt_w["yaw"].iloc[i]))
        R_ned_frd = quat_to_rotmat(q_ned)
        R_enu_flu = T_NED_TO_ENU @ R_ned_frd @ T_FLU_TO_FRD
        # 从旋转矩阵提取 ZYX 欧拉角
        gt_pitch_enu[i] = float(np.arcsin(np.clip(-R_enu_flu[2, 0], -1.0, 1.0)))
        gt_roll_enu[i] = float(np.arctan2(R_enu_flu[2, 1], R_enu_flu[2, 2]))
        gt_yaw_enu[i] = float(np.arctan2(R_enu_flu[1, 0], R_enu_flu[0, 0]))

    gps_cols = ["utime", "mode", "num_sats", "lat", "lon", "alt", "track", "speed"]
    gps_df = pd.read_csv(base_dir / date_tag / "gps.csv", header=None, names=gps_cols)
    gps_df["t"] = (gps_df["utime"] - t0_us) * 1e-6
    vmask = (gps_df["mode"] == 3) & np.isfinite(gps_df["lat"]) & np.isfinite(gps_df["lon"]) & np.isfinite(gps_df["alt"])
    gps_w = gps_df[(gps_df["t"] >= t_start_s) & (gps_df["t"] <= t_end_s) & vmask].reset_index(drop=True)
    lat_r, lon_r, alt_m = gps_w["lat"].values, gps_w["lon"].values, gps_w["alt"].values
    ge, gn, gu = lla_to_enu(lat_r, lon_r, alt_m, float(lat_r[0]), float(lon_r[0]), float(alt_m[0]))

    imu_cols = ["utime", "mx", "my", "mz", "ax", "ay", "az", "wx", "wy", "wz"]
    imu_df = pd.read_csv(base_dir / date_tag / "ms25.csv", header=None, names=imu_cols).dropna()
    imu_df["t"] = (imu_df["utime"] - t0_us) * 1e-6
    imu_w = imu_df[(imu_df["t"] >= t_start_s) & (imu_df["t"] <= t_end_s)].reset_index(drop=True)
    # FRD -> FLU 原始三维比力与角速度（完全不触碰任何外部姿态真值！）
    f_flu = np.column_stack([imu_w["ax"].values, -imu_w["ay"].values, -imu_w["az"].values])
    w_flu = np.column_stack([imu_w["wx"].values, -imu_w["wy"].values, -imu_w["wz"].values])

    wh_df = pd.read_csv(base_dir / date_tag / "wheels.csv", header=None, names=["utime", "vl", "vr"]).dropna()
    wh_df["t"] = (wh_df["utime"] - t0_us) * 1e-6
    wh_w = wh_df[(wh_df["t"] >= t_start_s) & (wh_df["t"] <= t_end_s)].reset_index(drop=True)

    return {
        "gt": {"t": gt_w["t"].values, "px": gx_e, "py": gy_n, "pz": gz_u, "roll": gt_roll_enu, "pitch": gt_pitch_enu, "yaw": gt_yaw_enu},
        "gps": {"t": gps_w["t"].values, "p": np.column_stack([ge, gn, gu])},
        "imu": {"t": imu_w["t"].values, "f_flu": f_flu, "w_flu": w_flu},
        "wheels": {"t": wh_w["t"].values, "v_fwd": 0.5 * (wh_w["vl"].values + wh_w["vr"].values)},
    }


def _replay_nclt_3d(data: dict, date_tag: str, win_name: str) -> list[dict]:
    gt, gps, imu, wheels = data["gt"], data["gps"], data["imu"], data["wheels"]
    t_imu = imu["t"]
    t0 = float(t_imu[0])
    t_rel = t_imu - t0
    n = len(t_imu)

    gt_x = np.interp(t_imu, gt["t"], gt["px"])
    gt_y = np.interp(t_imu, gt["t"], gt["py"])
    gt_z = np.interp(t_imu, gt["t"], gt["pz"])
    gt_roll = np.interp(t_imu, gt["t"], gt["roll"])
    gt_pitch = np.interp(t_imu, gt["t"], gt["pitch"])
    gt_yaw = np.interp(t_imu, gt["t"], gt["yaw"])

    yaw0 = float(gt_yaw[0])
    vx0 = float((gt_x[min(5, n - 1)] - gt_x[0]) / max(t_imu[min(5, n - 1)] - t0, 1e-3))
    vy0 = float((gt_y[min(5, n - 1)] - gt_y[0]) / max(t_imu[min(5, n - 1)] - t0, 1e-3))
    z0 = gps["p"][0]

    # 1. 无外援 2D-EKF（不借用真值 roll/pitch 去重力，公平裸跑原始 fx, fy + 轮速 NHC）
    ekf2d_raw = RobustAdaptiveEKF(
        accel_noise_std=0.25, gyro_noise_std=0.015,
        accel_bias_rw_std=0.005, gyro_bias_rw_std=0.001,
        gnss_pos_std=2.5, init_pos_std=3.0, init_vel_std=2.0, init_yaw_std=0.2,
        use_huber=True, huber_delta=2.5, use_adaptive_R=True, r_std_min=0.8, r_std_max=12.0,
        wheel_vel_std=0.12, nhc_lat_std=0.08,
    )
    ekf2d_raw.initialize(t0, (float(z0[0]), float(z0[1])), (vx0, vy0), yaw0)

    # 2. 自包含 15 维 3D-ESKF（前 15 帧比力自对准 roll0/pitch0，全段零外部姿态输入 + 桅杆杆臂 [0,0,1.1]m + 3D 轮速/NHC）
    r0_self, p0_self = GNSSIMU3DESKF.align_roll_pitch_from_gravity(imu["f_flu"][: min(15, n)])
    eskf3d = GNSSIMU3DESKF(
        accel_noise_std=0.25, gyro_noise_std=0.015,
        accel_bias_rw_std=0.005, gyro_bias_rw_std=0.001,
        gnss_pos_std_xy=2.5, gnss_pos_std_z=4.5,
        lever_arm_b=(0.0, 0.0, 1.10),  # NCLT Segway 顶部桅杆天线相对车体高度约 1.1m
        use_huber=True, huber_delta=3.0,
        wheel_vel_std=0.12, nhc_yz_std=0.08,
    )
    eskf3d.initialize(z0, np.array([vx0, vy0, 0.0]), r0_self, p0_self, yaw0, p0_is_antenna=True)

    p_raw = np.zeros((n, 3))
    p_2d = np.zeros((n, 2))
    p_3d = np.zeros((n, 3))
    eul_3d = np.zeros((n, 3))

    gi = wi = 0
    latest_gps = z0.copy()
    for i in range(n):
        ti = float(t_imu[i])
        if i > 0:
            dt = float(np.clip(t_imu[i] - t_imu[i - 1], 1e-4, 0.2))
            ekf2d_raw.predict(np.array([imu["f_flu"][i - 1, 0], imu["f_flu"][i - 1, 1], imu["w_flu"][i - 1, 2]]), dt, record_history=False)
            eskf3d.predict(imu["f_flu"][i - 1], imu["w_flu"][i - 1], dt)
        while wi < len(wheels["t"]) and wheels["t"][wi] <= ti + 1e-9:
            vf = float(wheels["v_fwd"][wi]); wi += 1
            ekf2d_raw.update_wheel_nhc(vf)
            eskf3d.update_wheel_nhc(vf)
        while gi < len(gps["t"]) and gps["t"][gi] <= ti + 1e-9:
            latest_gps = gps["p"][gi]; gi += 1
            ekf2d_raw.update_robust(latest_gps[0:2])
            eskf3d.update_gnss(latest_gps, use_3d=True)

        p_raw[i] = latest_gps
        p_2d[i] = ekf2d_raw.x[0:2]
        p_3d[i] = eskf3d.p
        eul_3d[i] = eskf3d.euler_zyx

    mask = t_rel >= 5.0
    gt_p3 = np.column_stack([gt_x, gt_y, gt_z])
    roll_deg = float(np.rad2deg(compute_rmse(wrap_angle(eul_3d[mask, 0] - gt_roll[mask]))))
    pitch_deg = float(np.rad2deg(compute_rmse(wrap_angle(eul_3d[mask, 1] - gt_pitch[mask]))))

    out = []
    for name, arr, has3 in [
        ("raw_gps", p_raw, True),
        ("2d_ekf_no_gt_att", p_2d, False),
        ("3d_eskf_self_att_lever_nhc", p_3d, True),
    ]:
        e2 = compute_position_errors(arr[:, 0], arr[:, 1], gt_x, gt_y)[mask]
        e3 = np.linalg.norm(arr - gt_p3, axis=1)[mask] if has3 else np.array([np.nan])
        out.append({
            "date": date_tag, "window": win_name, "method": name,
            "rmse_2d_m": round(compute_rmse(e2), 4),
            "p95_2d_m": round(compute_p95(e2), 4),
            "rmse_3d_m": round(compute_rmse(e3), 4) if has3 else float("nan"),
            "self_roll_rmse_deg": round(roll_deg, 3) if "3d_eskf" in name else float("nan"),
            "self_pitch_rmse_deg": round(pitch_deg, 3) if "3d_eskf" in name else float("nan"),
        })
    return out


def run_e13() -> dict:
    setup_matplotlib_style()
    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E13")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E13")

    # 1. 流形雅可比数值校验
    jac = check_eskf3d_jacobians_numerical(eps=1e-6)

    # 2. 合成三维起伏坡道 + 杆臂 + 10s 失锁基准
    df_syn, syn_traces = _run_synthetic_3d_benchmark()
    df_syn.to_csv(out_dir / "e13_synthetic_3d_hill_summary.csv", index=False, encoding="utf-8-sig")

    # 3. 真实 NCLT 四窗口无外部姿态外援三维验证
    base = PROJECT_ROOT / "data" / "raw" / "nclt"
    nclt_rows = []
    for dtag, wname, ts, dur in [
        ("2012-01-08", "winA_300_420s", 300.0, 120.0),
        ("2012-01-08", "winB_900_1020s", 900.0, 120.0),
        ("2012-01-15", "winC_300_420s", 300.0, 120.0),
        ("2012-01-15", "winD_900_1020s", 900.0, 120.0),
    ]:
        if (base / f"groundtruth_{dtag}.csv").exists():
            d3 = _load_raw_3d_nclt_window(base, dtag, ts, dur)
            nclt_rows.extend(_replay_nclt_3d(d3, dtag, wname))
    df_nclt = pd.DataFrame(nclt_rows)
    df_nclt.to_csv(out_dir / "e13_nclt_3d_self_aligned.csv", index=False, encoding="utf-8-sig")

    # 绘图：左图 三维坡道 10s 失锁位置误差对比；右图 15维 3D-ESKF 在线自估计俯仰/横滚跟踪真值曲线
    if syn_traces:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
        t = syn_traces["t"]
        axes[0].plot(t, syn_traces["e2_2d"], ":", lw=1.2, label="2D-EKF+轮速 (无外部姿态外援)")
        axes[0].plot(t, syn_traces["e2_3d_l"], "--", lw=1.2, label="15维 3D-ESKF+杆臂 (无轮速)")
        axes[0].plot(t, syn_traces["e2_3d_lw"], "-", lw=1.4, color="#55A868", label="15维 3D-ESKF+杆臂+3D轮速NHC")
        axes[0].axvspan(20.0, 30.0, color="red", alpha=0.12, label="10s GNSS 失锁 [20,30)s")
        axes[0].set_xlabel("时间 t [s]")
        axes[0].set_ylabel("水平位置误差 [m]")
        axes[0].set_title("E13 三维坡道 (±19°俯仰) + 0.98m杆臂 定位误差对比")
        axes[0].legend(fontsize=8)

        axes[1].plot(t, syn_traces["true_pitch_deg"], "k-", lw=1.6, label="真实俯仰角 Pitch")
        axes[1].plot(t, syn_traces["est_pitch_deg"], "--", color="#C44E52", lw=1.3, label="3D-ESKF 自估计 Pitch")
        axes[1].plot(t, syn_traces["true_roll_deg"], "gray", lw=1.3, label="真实横滚角 Roll")
        axes[1].plot(t, syn_traces["est_roll_deg"], ":", color="#4C72B0", lw=1.3, label="3D-ESKF 自估计 Roll")
        axes[1].axvspan(20.0, 30.0, color="red", alpha=0.10)
        axes[1].set_xlabel("时间 t [s]")
        axes[1].set_ylabel("姿态角 [deg]")
        axes[1].set_title("E13 15维 3D-ESKF 纯惯性/轮速/GNSS 在线姿态自估计")
        axes[1].legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(rep_dir / "e13_eskf3d_slope_and_attitude.png")
        plt.close(fig)

    res = {
        "stage": "E13",
        "manifold_jacobian_check": jac,
        "synthetic_3d_hill": df_syn.to_dict(orient="records"),
        "nclt_3d_self_aligned": nclt_rows,
    }
    with open(out_dir / "e13_result.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=== E13 SO(3) 流形雅可比数值校验 ===")
    print(jac)
    print("=== E13 合成三维起伏坡道 + 杆臂 + 10s失锁 (10 seeds) ===")
    print(df_syn[["condition", "method", "rmse_2d_m", "rmse_3d_m", "outage_end_2d_m", "roll_rmse_deg", "pitch_rmse_deg", "yaw_rmse_deg"]].to_string(index=False))
    print("=== E13 真实 NCLT 四窗口无外部姿态真值外援三维验证 ===")
    print(df_nclt.to_string(index=False))
    return res


if __name__ == "__main__":
    run_e13()
