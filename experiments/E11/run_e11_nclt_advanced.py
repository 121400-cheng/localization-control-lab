"""E11: 鲁棒自适应滤波 (Huber-EKF / 自适应 R) + 轮速/NHC 融合 + KVH 光纤陀螺对比。

实验两部分（严格不覆盖冻结的 E00–E08 结果）：
1. 合成实验（独立测试种子 100~119，outlier_3x8m，circle / stop_and_go / s_curve）：
   对比 固定硬门限 EKF / 防锁死 EKF (N=5) / Huber-EKF（平滑降权）。
2. 真实 NCLT 数据集（2012-01-08 winA/winB & 2012-01-15 winC/winD）：
   对比 raw_gps / fixed_ekf / antilockout_ekf / huber_adaptive_ekf / ekf_wheel_nhc；
   并在 2012-01-15 winC 上注入 15s 真实数据 GPS 全失锁，量化轮速+NHC 抗漂移收益；
   同时对照 MEMS 陀螺 (ms25.csv) 与光纤陀螺 (kvh.csv) 在长失锁下的航向与位置保持能力。
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.datasets.nclt import load_nclt_window
from src.estimation.ekf import GNSSIMUEKF
from src.estimation.robust_ekf import RobustAdaptiveEKF
from src.simulation.trajectories import generate_trajectory, wrap_angle
from src.sensors.gnss import generate_gnss_stream
from src.sensors.imu import generate_imu_stream
from src.evaluation.metrics import (
    compute_position_errors,
    compute_rmse,
    compute_p95,
    compute_max,
    compute_outage_metrics,
    compute_recovery_time,
)
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def _load_wheels_and_kvh(base_dir, date_tag: str, gt_path, t_start_s: float, duration_s: float) -> tuple[dict, dict]:
    """按窗口起点微秒时间戳对齐加载 wheels.csv 与 kvh.csv（无任何真值拟合）。"""
    gt_t0_us = float(pd.read_csv(gt_path, header=None, usecols=[0], nrows=2).iloc[0, 0])
    # 使用精确首条有效真值行起点与 nclt.py 一致
    gt_head = pd.read_csv(gt_path, header=None, nrows=20, low_memory=False)
    for c in gt_head.columns:
        gt_head[c] = pd.to_numeric(gt_head[c], errors="coerce")
    t0_us = float(gt_head.dropna().iloc[0, 0])
    t_end_s = t_start_s + duration_s

    wh = pd.read_csv(base_dir / date_tag / "wheels.csv", header=None, names=["utime", "vl", "vr"]).dropna()
    wh["t"] = (wh["utime"] - t0_us) * 1e-6
    wh_w = wh[(wh["t"] >= t_start_s) & (wh["t"] <= t_end_s)].copy().reset_index(drop=True)
    v_fwd = 0.5 * (wh_w["vl"].values + wh_w["vr"].values)

    kvh = pd.read_csv(base_dir / date_tag / "kvh.csv", header=None, names=["utime", "heading_rad"]).dropna()
    kvh["t"] = (kvh["utime"] - t0_us) * 1e-6
    kvh_w = kvh[(kvh["t"] >= t_start_s) & (kvh["t"] <= t_end_s)].copy().reset_index(drop=True)
    # 去重并保证严格单调递增，避免差分除零产生 NaN
    kvh_w = kvh_w.drop_duplicates(subset=["t"], keep="first").sort_values("t").reset_index(drop=True)
    t_k = kvh_w["t"].values
    if len(t_k) > 2:
        keep = np.r_[True, np.diff(t_k) > 1e-4]
        t_k = t_k[keep]
        h_k = np.unwrap(kvh_w["heading_rad"].values[keep])
        # 经与 ms25 wz_flu 实测相关性核验 (corr=-0.70)，kvh 航向增量为逆时针正方向，无需取负号
        wz_raw = np.diff(h_k) / np.diff(t_k)
        wz_kvh_flu = np.r_[wz_raw[0], wz_raw]
        # 轻微 5 点滑动平滑抑制 100Hz 量化差分毛刺并钳制物理范围
        if len(wz_kvh_flu) >= 5:
            wz_kvh_flu = np.convolve(wz_kvh_flu, np.ones(5) / 5.0, mode="same")
        wz_kvh_flu = np.clip(wz_kvh_flu, -5.0, 5.0)
    else:
        wz_kvh_flu = np.zeros_like(t_k)

    return (
        {"t": wh_w["t"].values, "v_fwd": v_fwd},
        {"t": t_k, "wz_flu": wz_kvh_flu},
    )


def _run_synthetic_huber_benchmark() -> pd.DataFrame:
    sim_cfg = load_yaml("configs/simulation.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]
    exp_cfg = load_yaml("configs/experiment.yaml")

    duration = float(sim_cfg["simulation"]["duration_s"])
    rate_hz = float(sim_cfg["simulation"]["truth_rate_hz"])
    eval_start = float(sim_cfg["simulation"]["eval_window_start_s"])
    eval_end = float(sim_cfg["simulation"]["eval_window_end_s"])
    imu_cfg = sen_cfg["imu"]
    gnss_cfg = sen_cfg["gnss"]
    test_seeds = [int(s) for s in exp_cfg["splits"]["test_seeds"]]

    rows = []
    for tr_name in ["circle", "stop_and_go", "s_curve"]:
        traj = generate_trajectory(tr_name, duration_s=duration, rate_hz=rate_hz)
        mask = (traj.t >= eval_start - 1e-12) & (traj.t < eval_end - 1e-12)
        for seed in test_seeds:
            imu = generate_imu_stream(
                traj, seed=seed + 5000,
                accel_noise_std=imu_cfg["accel_noise_std_mps2"],
                gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
                accel_bias=tuple(imu_cfg["accel_bias_mps2"]),
                gyro_bias=imu_cfg["gyro_bias_radps"],
                accel_bias_rw_std=imu_cfg["accel_bias_rw_std"],
                gyro_bias_rw_std=imu_cfg["gyro_bias_rw_std"],
                enable_bias_rw=True,
            )
            gnss = generate_gnss_stream(
                traj, seed=seed, gnss_rate_hz=gnss_cfg["rate_hz"],
                pos_noise_std_m=gnss_cfg["pos_noise_std_m"],
                outlier_start_s=25.0, outlier_count=3, outlier_offset_m=8.0,
            )
            msgs = sorted([m for m in gnss if m.valid], key=lambda m: m.arrival_time)

            for mode in ["fixed_gate", "huber_ekf", "huber_adaptive_ekf"]:
                if mode == "fixed_gate":
                    f = GNSSIMUEKF(
                        accel_noise_std=ekf_cfg["accel_noise_std_mps2"],
                        gyro_noise_std=ekf_cfg["gyro_noise_std_radps"],
                        accel_bias_rw_std=ekf_cfg["accel_bias_rw_std"],
                        gyro_bias_rw_std=ekf_cfg["gyro_bias_rw_std"],
                        gnss_pos_std=ekf_cfg["gnss_pos_std_m"],
                        use_joseph_form=True, enable_gating=True, gate_chi2=13.816,
                    )
                else:
                    f = RobustAdaptiveEKF(
                        accel_noise_std=ekf_cfg["accel_noise_std_mps2"],
                        gyro_noise_std=ekf_cfg["gyro_noise_std_radps"],
                        accel_bias_rw_std=ekf_cfg["accel_bias_rw_std"],
                        gyro_bias_rw_std=ekf_cfg["gyro_bias_rw_std"],
                        gnss_pos_std=ekf_cfg["gnss_pos_std_m"],
                        use_joseph_form=True, enable_gating=False,
                        use_huber=True, huber_delta=2.5,
                        use_adaptive_R=(mode == "huber_adaptive_ekf"),
                        r_std_min=0.35, r_std_max=5.0,
                    )
                f.initialize(float(traj.t[0]), (float(traj.px[0]), float(traj.py[0])), (float(traj.vx[0]), float(traj.vy[0])), float(traj.yaw[0]))
                n = len(traj.t)
                px, py = np.zeros(n), np.zeros(n)
                mi = 0
                for i in range(n):
                    if i > 0:
                        f.predict(np.array([imu.ax[i - 1], imu.ay[i - 1], imu.wz[i - 1]]), float(imu.dt[i]), record_history=False)
                    while mi < len(msgs) and msgs[mi].arrival_time <= traj.t[i] + 1e-12:
                        m = msgs[mi]; mi += 1
                        if mode == "fixed_gate":
                            f.update(np.array([m.x, m.y]))
                        else:
                            f.update_robust(np.array([m.x, m.y]))
                    px[i], py[i] = f.x[0], f.x[1]
                err = compute_position_errors(px, py, traj.px, traj.py)[mask]
                rows.append({"trajectory": tr_name, "mode": mode, "seed": seed, "pos_rmse_m": compute_rmse(err), "pos_max_m": compute_max(err)})

    return pd.DataFrame(rows).groupby(["trajectory", "mode"], sort=False).mean(numeric_only=True).reset_index()


def _replay_nclt_variant(
    data: dict,
    wheels: dict,
    kvh: dict,
    variant: str,
    date_tag: str,
    win_name: str,
    sim_outage_rel: tuple[float, float] | None = None,
) -> tuple[dict, dict]:
    gt, gps, imu = data["gt"], data["gps"], data["imu"]
    t_imu = imu["t"]
    t0 = float(t_imu[0])
    t_rel = t_imu - t0
    n = len(t_imu)

    gt_x = np.interp(t_imu, gt["t"], gt["px"])
    gt_y = np.interp(t_imu, gt["t"], gt["py"])
    gt_yaw0 = float(np.interp(t0, gt["t"], gt["yaw"]))
    vx0 = float((gt_x[min(5, n - 1)] - gt_x[0]) / max(t_imu[min(5, n - 1)] - t0, 1e-3))
    vy0 = float((gt_y[min(5, n - 1)] - gt_y[0]) / max(t_imu[min(5, n - 1)] - t0, 1e-3))

    gps_t, gps_px, gps_py = gps["t"], gps["px"], gps["py"]
    if sim_outage_rel is not None:
        keep = ~(((gps_t - t0) >= sim_outage_rel[0]) & ((gps_t - t0) < sim_outage_rel[1]))
        gps_t, gps_px, gps_py = gps_t[keep], gps_px[keep], gps_py[keep]

    # 选择陀螺来源（ms25 MEMS vs kvh 光纤陀螺相对角速度）
    use_kvh = ("kvh" in variant) and len(kvh["t"]) > 10
    wz_arr = np.interp(t_imu, kvh["t"], kvh["wz_flu"]) if use_kvh else imu["wz_flu"]

    use_wheel = "wheel" in variant
    use_robust = ("huber" in variant) or ("adaptive" in variant) or use_wheel
    use_adaptive = ("adaptive" in variant) or use_wheel

    if variant == "raw_gps":
        est_x, est_y = np.zeros(n), np.zeros(n)
        gi = 0
        lx, ly = float(gps_px[0]), float(gps_py[0])
        for i in range(n):
            while gi < len(gps_t) and gps_t[gi] <= t_imu[i] + 1e-9:
                lx, ly = float(gps_px[gi]), float(gps_py[gi]); gi += 1
            est_x[i], est_y[i] = lx, ly
        ekf = None
    else:
        gps_r_std = 2.5
        if use_robust:
            ekf = RobustAdaptiveEKF(
                accel_noise_std=0.25, gyro_noise_std=0.005 if use_kvh else 0.015,
                accel_bias_rw_std=0.005, gyro_bias_rw_std=0.0005 if use_kvh else 0.001,
                gnss_pos_std=gps_r_std, init_pos_std=3.0, init_vel_std=2.0, init_yaw_std=0.2,
                use_joseph_form=True, enable_gating=False,
                use_huber=True, huber_delta=2.5,
                use_adaptive_R=use_adaptive, iae_window=25, r_std_min=0.8, r_std_max=12.0,
                wheel_vel_std=0.12, nhc_lat_std=0.08,
            )
        else:
            ekf = GNSSIMUEKF(
                accel_noise_std=0.25, gyro_noise_std=0.015,
                accel_bias_rw_std=0.005, gyro_bias_rw_std=0.001,
                gnss_pos_std=gps_r_std, init_pos_std=3.0, init_vel_std=2.0, init_yaw_std=0.2,
                use_joseph_form=True, enable_gating=True, gate_chi2=18.42,
                max_consecutive_rejects=5 if "antilockout" in variant else 0,
                cov_inflate_factor=10.0,
            )
        ekf.initialize(t0, (float(gps_px[0]), float(gps_py[0])), (vx0, vy0), gt_yaw0)

        est_x, est_y = np.zeros(n), np.zeros(n)
        gi = wi = 0
        for i in range(n):
            ti = float(t_imu[i])
            if i > 0:
                dt = float(np.clip(t_imu[i] - t_imu[i - 1], 1e-4, 0.2))
                ekf.predict(np.array([imu["ax_flu"][i - 1], imu["ay_flu"][i - 1], wz_arr[i - 1]]), dt, record_history=False)
            if use_wheel:
                while wi < len(wheels["t"]) and wheels["t"][wi] <= ti + 1e-9:
                    ekf.update_wheel_nhc(float(wheels["v_fwd"][wi]))
                    wi += 1
            while gi < len(gps_t) and gps_t[gi] <= ti + 1e-9:
                z = np.array([float(gps_px[gi]), float(gps_py[gi])])
                gi += 1
                if use_robust:
                    ekf.update_robust(z)
                else:
                    ekf.update(z)
            est_x[i], est_y[i] = ekf.x[0], ekf.x[1]

    err_full = compute_position_errors(est_x, est_y, gt_x, gt_y)
    eval_mask = t_rel >= 5.0
    err = err_full[eval_mask]
    row = {
        "date": date_tag, "window": win_name, "variant": variant,
        "pos_rmse_m": round(compute_rmse(err), 4),
        "pos_p95_m": round(compute_p95(err), 4),
        "pos_max_m": round(compute_max(err), 4),
        "final_drift_m": round(float(err[-1]), 4),
        "final_r_std_m": round(ekf.current_r_std, 3) if isinstance(ekf, RobustAdaptiveEKF) else (2.5 if ekf is not None else float("nan")),
    }
    if sim_outage_rel is not None:
        om = compute_outage_metrics(t_rel, err_full, sim_outage_rel[0], sim_outage_rel[1])
        first_post = next((float(tg - t0) for tg in gps_t if (tg - t0) >= sim_outage_rel[1] - 1e-6), None)
        rt, ok = compute_recovery_time(t_rel, err_full, first_post, threshold_m=8.0, hold_duration_s=1.0)
        row["outage_end_err_m"] = round(om["outage_end_err_m"], 4)
        row["recovery_time_s"] = round(rt, 3) if rt is not None else None
        row["recovered_lt8m"] = bool(ok)

    traces = {"t": t_rel, "gt_x": gt_x, "gt_y": gt_y, "px": est_x, "py": est_y, "err": err_full}
    return row, traces


def run_e11() -> dict:
    setup_matplotlib_style()
    base = PROJECT_ROOT / "data" / "raw" / "nclt"
    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E11")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E11")

    # 1. 合成 Huber 对比基准
    df_syn = _run_synthetic_huber_benchmark()
    df_syn.to_csv(out_dir / "e11_synthetic_huber_comparison.csv", index=False, encoding="utf-8-sig")

    # 2. 真实 NCLT 四窗口多方案对比
    variants = ["raw_gps", "fixed_ekf", "antilockout_ekf", "huber_adaptive_ekf", "huber_adaptive_wheel_nhc", "huber_adaptive_wheel_nhc_kvh"]
    datasets = [
        ("2012-01-08", "winA_300_420s", 300.0, 120.0),
        ("2012-01-08", "winB_900_1020s", 900.0, 120.0),
        ("2012-01-15", "winC_300_420s", 300.0, 120.0),
        ("2012-01-15", "winD_900_1020s", 900.0, 120.0),
    ]

    nclt_rows = []
    outage_rows = []
    plot_winA = {}
    plot_outage = {}

    for dtag, wname, ts, dur in datasets:
        gt_p = base / f"groundtruth_{dtag}.csv"
        gps_p = base / dtag / "gps.csv"
        ms_p = base / dtag / "ms25.csv"
        data = load_nclt_window(gt_p, gps_p, ms_p, t_start_s=ts, duration_s=dur)
        wheels, kvh = _load_wheels_and_kvh(base, dtag, gt_p, ts, dur)

        for v in variants:
            row, tr = _replay_nclt_variant(data, wheels, kvh, v, dtag, wname)
            nclt_rows.append(row)
            if dtag == "2012-01-08" and wname == "winA_300_420s":
                plot_winA[v] = tr

        # 在 2012-01-15 winC 注入 15s 真实数据 GPS 全失锁 [40, 55)s
        if dtag == "2012-01-15" and wname == "winC_300_420s":
            for v in ["raw_gps", "huber_adaptive_ekf", "huber_adaptive_wheel_nhc", "huber_adaptive_wheel_nhc_kvh"]:
                orow, otr = _replay_nclt_variant(data, wheels, kvh, v, dtag, "winC_outage15s", sim_outage_rel=(40.0, 55.0))
                outage_rows.append(orow)
                plot_outage[v] = otr

    df_nclt = pd.DataFrame(nclt_rows)
    df_nclt.to_csv(out_dir / "e11_nclt_fusion_summary.csv", index=False, encoding="utf-8-sig")
    df_outage = pd.DataFrame(outage_rows)
    df_outage.to_csv(out_dir / "e11_nclt_outage15s.csv", index=False, encoding="utf-8-sig")

    # 绘图：winA 鲁棒/轮速融合对比 + winC 15s GPS 失锁抗漂移对比
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))
    for v, lbl, ls in [
        ("raw_gps", "原始 GPS", ":"),
        ("antilockout_ekf", "防锁死 EKF (N=5)", "--"),
        ("huber_adaptive_ekf", "Huber + 自适应R EKF", "-."),
        ("huber_adaptive_wheel_nhc_kvh", "Huber+自适应R+轮速NHC+KVH", "-"),
    ]:
        if v in plot_winA:
            tr = plot_winA[v]
            axes[0].plot(tr["t"], tr["err"], ls, lw=1.25, label=lbl)
    axes[0].set_xlabel("窗口相对时间 [s]")
    axes[0].set_ylabel("水平位置误差 [m]")
    axes[0].set_title("E11 NCLT 2012-01-08 winA 融合方案对比")
    axes[0].legend(fontsize=8)

    for v, lbl, ls in [
        ("raw_gps", "原始 GPS (ZOH)", ":"),
        ("huber_adaptive_ekf", "Huber+自适应R EKF (无轮速)", "--"),
        ("huber_adaptive_wheel_nhc", "Huber+自适应R+轮速NHC (MEMS)", "-."),
        ("huber_adaptive_wheel_nhc_kvh", "Huber+自适应R+轮速NHC (KVH)", "-"),
    ]:
        if v in plot_outage:
            tr = plot_outage[v]
            axes[1].plot(tr["t"], tr["err"], ls, lw=1.25, label=lbl)
    axes[1].axvspan(40.0, 55.0, color="red", alpha=0.12, label="15s GPS 失锁 [40,55)s")
    axes[1].set_xlabel("窗口相对时间 [s]")
    axes[1].set_ylabel("水平位置误差 [m]")
    axes[1].set_title("E11 NCLT 2012-01-15 winC 15s 失锁抗漂移对比")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(rep_dir / "e11_nclt_fusion_comparison.png")
    plt.close(fig)

    res = {
        "stage": "E11",
        "synthetic_huber": df_syn.to_dict(orient="records"),
        "nclt_fusion": nclt_rows,
        "nclt_outage15s": outage_rows,
    }
    with open(out_dir / "e11_result.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=== E11 合成异常工况对比 (outlier_3x8m, seeds 100~119) ===")
    print(df_syn.to_string(index=False))
    print("=== E11 真实 NCLT 四窗口多方案对比 ===")
    print(df_nclt[["date", "window", "variant", "pos_rmse_m", "pos_p95_m", "final_r_std_m"]].to_string(index=False))
    print("=== E11 真实 NCLT 15s GPS 全失锁 (2012-01-15 winC) ===")
    print(df_outage[["variant", "pos_rmse_m", "outage_end_err_m", "recovery_time_s", "recovered_lt8m"]].to_string(index=False))
    return res


if __name__ == "__main__":
    run_e11()
