"""E04: 定位鲁棒性与异常测试实验（独立测试集种子 100~119，共 1920 次计划运行）。

矩阵规模：
- 4 种定位方法: gnss_only, imu_only, cv_kf, ekf
- 4 种运动轨迹: const_velocity, circle, s_curve, stop_and_go
- 6 种定位工况: normal, delay_100ms, outage_5s, outage_10s, outlier_3x8m, delay_100ms_outage_5s
- 20 个独立测试种子: 100..119
总计: 4 * 4 * 6 * 20 = 1920 次计划方法运行

额外测试：
- 异常值门限剔除开关对比 (gating ON vs OFF on outlier_3x8m)
- 预处理异常帧测试（乱序、重复帧、缺失值）
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation.trajectories import generate_trajectory
from src.sensors.gnss import generate_gnss_stream, GNSSMeasurement
from src.sensors.imu import generate_imu_stream
from src.preprocessing.buffer import preprocess_gnss_stream
from src.estimation.runners import run_method
from src.evaluation.metrics import (
    compute_position_errors,
    compute_rmse,
    compute_p95,
    compute_max,
    compute_yaw_rmse,
    compute_outage_metrics,
    compute_recovery_time,
)
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


CONDITION_SPECS = {
    "normal": dict(delay_s=0.0, outages=[], outlier_start_s=None, outlier_count=0, outlier_offset_m=0.0),
    "delay_100ms": dict(delay_s=0.1, outages=[], outlier_start_s=None, outlier_count=0, outlier_offset_m=0.0),
    "outage_5s": dict(delay_s=0.0, outages=[(25.0, 30.0)], outlier_start_s=None, outlier_count=0, outlier_offset_m=0.0),
    "outage_10s": dict(delay_s=0.0, outages=[(25.0, 35.0)], outlier_start_s=None, outlier_count=0, outlier_offset_m=0.0),
    "outlier_3x8m": dict(delay_s=0.0, outages=[], outlier_start_s=25.0, outlier_count=3, outlier_offset_m=8.0),
    "delay_100ms_outage_5s": dict(delay_s=0.1, outages=[(25.0, 30.0)], outlier_start_s=None, outlier_count=0, outlier_offset_m=0.0),
}


def run_preprocessing_anomaly_tests() -> dict:
    """测试时间戳乱序、重复帧、缺失值的预处理行为。"""
    sample = [
        GNSSMeasurement(seq_id=0, sample_time=0.0, arrival_time=0.0, x=0.0, y=0.0, valid=True),
        GNSSMeasurement(seq_id=2, sample_time=0.4, arrival_time=0.4, x=0.6, y=0.1, valid=True),
        GNSSMeasurement(seq_id=1, sample_time=0.2, arrival_time=0.45, x=0.3, y=0.05, valid=True),  # 乱序
        GNSSMeasurement(seq_id=2, sample_time=0.4, arrival_time=0.5, x=0.6, y=0.1, valid=True, is_duplicate=True),  # 重复
        GNSSMeasurement(seq_id=3, sample_time=0.6, arrival_time=0.6, x=float("nan"), y=float("nan"), valid=False),  # 缺失
    ]
    cleaned, stats = preprocess_gnss_stream(sample)
    return {
        "input_frames": len(sample),
        "cleaned_frames": len(cleaned),
        "stats": stats,
        "passed": (
            stats["missing_dropped"] == 1
            and stats["duplicate_dropped"] == 1
            and stats["out_of_order_seen"] == 1
            and len(cleaned) == 3
        ),
    }


def run_e04() -> dict:
    t_start = time.perf_counter()
    setup_matplotlib_style()
    sim_cfg = load_yaml("configs/simulation.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")
    kf_cfg = load_yaml("configs/kalman.yaml")["cv_kf"]
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]
    exp_cfg = load_yaml("configs/experiment.yaml")

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E04")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E04")

    duration = float(sim_cfg["simulation"]["duration_s"])
    rate_hz = float(sim_cfg["simulation"]["truth_rate_hz"])
    eval_start = float(sim_cfg["simulation"]["eval_window_start_s"])
    eval_end = float(sim_cfg["simulation"]["eval_window_end_s"])
    imu_cfg = sen_cfg["imu"]
    gnss_cfg = sen_cfg["gnss"]

    methods = exp_cfg["e04_matrix"]["methods"]
    trajectories = exp_cfg["e04_matrix"]["trajectories"]
    conditions = exp_cfg["e04_matrix"]["conditions"]
    test_seeds = [int(s) for s in exp_cfg["splits"]["test_seeds"]]
    rec_thresh = float(exp_cfg["recovery_definition"]["error_threshold_m"])
    rec_hold = float(exp_cfg["recovery_definition"]["hold_duration_s"])

    # 预生成 4 条真值轨迹
    traj_map = {
        name: generate_trajectory(name, duration_s=duration, rate_hz=rate_hz)
        for name in trajectories
    }
    t_ref = traj_map[trajectories[0]].t
    eval_mask = (t_ref >= eval_start - 1e-12) & (t_ref < eval_end - 1e-12)

    rows = []
    failed_runs = []
    planned_total = len(methods) * len(trajectories) * len(conditions) * len(test_seeds)
    print(f"开始执行 E04 主实验矩阵：计划运行 {planned_total} 次...")

    for tr_name in trajectories:
        traj = traj_map[tr_name]
        for cond_name in conditions:
            cspec = CONDITION_SPECS[cond_name]
            has_outage = len(cspec["outages"]) > 0
            out_s, out_e = cspec["outages"][0] if has_outage else (None, None)

            for seed in test_seeds:
                # 同一 (轨迹, 工况, 种子) 下 4 种方法严格共享同一份 IMU 与 GNSS 测量流（配对噪声）
                imu = generate_imu_stream(
                    traj,
                    seed=seed + 5000,
                    accel_noise_std=imu_cfg["accel_noise_std_mps2"],
                    gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
                    accel_bias=tuple(imu_cfg["accel_bias_mps2"]),
                    gyro_bias=imu_cfg["gyro_bias_radps"],
                    accel_bias_rw_std=imu_cfg["accel_bias_rw_std"],
                    gyro_bias_rw_std=imu_cfg["gyro_bias_rw_std"],
                    enable_bias_rw=True,
                )
                gnss = generate_gnss_stream(
                    traj,
                    seed=seed,
                    gnss_rate_hz=gnss_cfg["rate_hz"],
                    pos_noise_std_m=gnss_cfg["pos_noise_std_m"],
                    delay_s=cspec["delay_s"],
                    outage_intervals=cspec["outages"],
                    outlier_start_s=cspec["outlier_start_s"],
                    outlier_count=cspec["outlier_count"],
                    outlier_offset_m=cspec["outlier_offset_m"],
                )
                cleaned_gnss, _ = preprocess_gnss_stream(gnss)

                # 中断恢复后首个有效数据包到达时刻
                first_post_outage_arrival = None
                if has_outage:
                    for m in cleaned_gnss:
                        if m.sample_time >= out_e - 1e-9:
                            first_post_outage_arrival = m.arrival_time
                            break

                for method in methods:
                    try:
                        # 对异常偏移工况启用创新门限剔除（展示工程鲁棒设计；另做消融对比）
                        use_gating = (cond_name == "outlier_3x8m")
                        res = run_method(
                            method=method,
                            traj=traj,
                            imu=imu,
                            gnss_msgs=cleaned_gnss,
                            kf_cfg=kf_cfg,
                            ekf_cfg=ekf_cfg,
                            delay_mode="compensate",
                            enable_gating=use_gating,
                        )
                        pos_err_full = compute_position_errors(res["px"], res["py"], traj.px, traj.py)
                        pos_err = pos_err_full[eval_mask]
                        vel_err = (
                            compute_position_errors(res["vx"], res["vy"], traj.vx, traj.vy)[eval_mask]
                            if np.any(np.isfinite(res["vx"]))
                            else np.array([np.nan])
                        )
                        yaw_rmse_deg = (
                            float(np.rad2deg(compute_yaw_rmse(res["yaw"][eval_mask], traj.yaw[eval_mask])))
                            if np.any(np.isfinite(res["yaw"]))
                            else float("nan")
                        )

                        outage_end_err = float("nan")
                        drift_rate = float("nan")
                        rec_time = float("nan")
                        recovered = None
                        if has_outage:
                            om = compute_outage_metrics(traj.t, pos_err_full, out_s, out_e)
                            outage_end_err = om["outage_end_err_m"]
                            drift_rate = om["drift_rate_mps"]
                            rt, rec_ok = compute_recovery_time(
                                traj.t, pos_err_full, first_post_outage_arrival,
                                threshold_m=rec_thresh, hold_duration_s=rec_hold,
                            )
                            rec_time = float(rt) if rt is not None else float("nan")
                            recovered = bool(rec_ok)

                        n_true_out = int(res["n_true_outliers"])
                        n_det_out = int(res["n_outliers_detected"])
                        n_normal_obs = int(res["n_accepted"] + res["n_rejected"] - n_true_out)
                        det_rate = (n_det_out / n_true_out) if n_true_out > 0 else float("nan")
                        false_rej_rate = (res["n_false_rejections"] / n_normal_obs) if n_normal_obs > 0 else float("nan")
                        step_ms = res["step_times_ms"]

                        rows.append({
                            "trajectory": tr_name,
                            "condition": cond_name,
                            "method": method,
                            "seed": seed,
                            "status": "OK",
                            "pos_rmse_m": compute_rmse(pos_err),
                            "pos_p95_m": compute_p95(pos_err),
                            "pos_max_m": compute_max(pos_err),
                            "vel_rmse_mps": compute_rmse(vel_err),
                            "yaw_rmse_deg": yaw_rmse_deg,
                            "outage_end_err_m": outage_end_err,
                            "drift_rate_mps": drift_rate,
                            "recovery_time_s": rec_time,
                            "recovered": recovered,
                            "anomaly_detection_rate": det_rate,
                            "false_rejection_rate": false_rej_rate,
                            "mean_step_time_ms": float(np.mean(step_ms)),
                            "p95_step_time_ms": float(np.percentile(step_ms, 95)),
                            "total_time_ms": float(res["total_time_ms"]),
                        })
                    except Exception as exc:
                        failed_runs.append({
                            "trajectory": tr_name,
                            "condition": cond_name,
                            "method": method,
                            "seed": seed,
                            "error": repr(exc),
                        })
                        rows.append({
                            "trajectory": tr_name,
                            "condition": cond_name,
                            "method": method,
                            "seed": seed,
                            "status": "ERROR",
                        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e04_all_1920_runs.csv", index=False, encoding="utf-8-sig")

    # 汇总表 1: 按 (method, condition) 平均
    ok_df = df[df["status"] == "OK"].copy()
    sum_mc = (
        ok_df.groupby(["condition", "method"], sort=False)
        .agg(
            runs=("pos_rmse_m", "count"),
            pos_rmse_mean_m=("pos_rmse_m", "mean"),
            pos_rmse_median_m=("pos_rmse_m", "median"),
            pos_p95_mean_m=("pos_p95_m", "mean"),
            pos_max_mean_m=("pos_max_m", "mean"),
            vel_rmse_mean_mps=("vel_rmse_mps", "mean"),
            yaw_rmse_mean_deg=("yaw_rmse_deg", "mean"),
            outage_end_err_mean_m=("outage_end_err_m", "mean"),
            drift_rate_mean_mps=("drift_rate_mps", "mean"),
            recovery_time_mean_s=("recovery_time_s", "mean"),
            unrecovered_count=("recovered", lambda s: int((s == False).sum())),
            anomaly_det_rate=("anomaly_detection_rate", "mean"),
            false_rej_rate=("false_rejection_rate", "mean"),
            mean_step_ms=("mean_step_time_ms", "mean"),
            p95_step_ms=("p95_step_time_ms", "mean"),
        )
        .reset_index()
    )
    sum_mc.to_csv(out_dir / "e04_summary_by_condition_method.csv", index=False, encoding="utf-8-sig")

    # 消融实验：outlier_3x8m 工况下门限剔除开关对比（s_curve, 20测试种子）
    ablation_rows = []
    traj_s = traj_map["s_curve"]
    for gating_on in [False, True]:
        for seed in test_seeds:
            imu = generate_imu_stream(
                traj_s, seed=seed + 5000,
                accel_noise_std=imu_cfg["accel_noise_std_mps2"],
                gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
                accel_bias=tuple(imu_cfg["accel_bias_mps2"]),
                gyro_bias=imu_cfg["gyro_bias_radps"],
                accel_bias_rw_std=imu_cfg["accel_bias_rw_std"],
                gyro_bias_rw_std=imu_cfg["gyro_bias_rw_std"],
                enable_bias_rw=True,
            )
            gnss = generate_gnss_stream(
                traj_s, seed=seed, gnss_rate_hz=gnss_cfg["rate_hz"],
                pos_noise_std_m=gnss_cfg["pos_noise_std_m"],
                outlier_start_s=25.0, outlier_count=3, outlier_offset_m=8.0,
            )
            for method in ["cv_kf", "ekf"]:
                res = run_method(method, traj_s, imu, gnss, kf_cfg, ekf_cfg, enable_gating=gating_on)
                perr = compute_position_errors(res["px"], res["py"], traj_s.px, traj_s.py)[eval_mask]
                ablation_rows.append({
                    "method": method,
                    "gating_enabled": gating_on,
                    "seed": seed,
                    "pos_rmse_m": compute_rmse(perr),
                    "pos_max_m": compute_max(perr),
                    "det_rate": res["n_outliers_detected"] / max(res["n_true_outliers"], 1),
                    "false_rej_rate": res["n_false_rejections"] / max(res["n_accepted"] + res["n_rejected"] - res["n_true_outliers"], 1),
                })
    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(out_dir / "e04_outlier_gating_ablation.csv", index=False, encoding="utf-8-sig")

    # 额外预处理异常测试
    prep_test = run_preprocessing_anomaly_tests()

    # 绘图 1: 多工况位置 RMSE 热力图（排除量级过大的 imu_only 以便看清前三者差异，另注 imu_only 数值）
    hm_methods = ["gnss_only", "cv_kf", "ekf"]
    hm_data = sum_mc[sum_mc["method"].isin(hm_methods)].pivot(index="condition", columns="method", values="pos_rmse_mean_m").reindex(index=conditions, columns=hm_methods)
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    im = ax.imshow(hm_data.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(hm_methods)))
    ax.set_xticklabels(["GNSS Only", "CV-KF", "GNSS/IMU EKF"])
    ax.set_yticks(range(len(conditions)))
    ax.set_yticklabels(conditions)
    for i in range(hm_data.shape[0]):
        for j in range(hm_data.shape[1]):
            val = hm_data.values[i, j]
            ax.text(j, i, f"{val:.3f} m", ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, label="平均位置 RMSE [m]")
    ax.set_title("E04 多工况性能热力图 (20个测试种子 × 4条轨迹平均)")
    fig.tight_layout()
    fig.savefig(rep_dir / "e04_heatmap_rmse.png")
    plt.close(fig)

    # 绘图 2: 正常 / 5s中断 / 10s中断 / 异常偏移 误差箱线图
    box_conds = ["normal", "outage_5s", "outage_10s", "outlier_3x8m"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, c in zip(axes.flat, box_conds):
        sub = ok_df[(ok_df["condition"] == c) & (ok_df["method"].isin(hm_methods))]
        data = [sub[sub["method"] == m]["pos_rmse_m"].values for m in hm_methods]
        ax.boxplot(data, tick_labels=["GNSS Only", "CV-KF", "EKF"], showfliers=True)
        ax.set_title(f"工况: {c}")
        ax.set_ylabel("位置 RMSE [m]")
    fig.suptitle("E04 不同定位方法误差箱线图 (独立测试集 seeds 100~119)")
    fig.tight_layout()
    fig.savefig(rep_dir / "e04_boxplot_rmse.png")
    plt.close(fig)

    # 绘图 3: GNSS 10s 中断末端误差与恢复时间统计
    out10 = ok_df[(ok_df["condition"] == "outage_10s") & (ok_df["method"].isin(hm_methods))]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    data_end = [out10[out10["method"] == m]["outage_end_err_m"].dropna().values for m in hm_methods]
    axes[0].boxplot(data_end, tick_labels=["GNSS Only", "CV-KF", "EKF"])
    axes[0].set_ylabel("中断末端误差 [m]")
    axes[0].set_title("10s GNSS 中断末端漂移误差")

    data_rec = [out10[out10["method"] == m]["recovery_time_s"].dropna().values for m in hm_methods]
    axes[1].boxplot(data_rec, tick_labels=["GNSS Only", "CV-KF", "EKF"])
    axes[1].set_ylabel("恢复时间 [s]")
    axes[1].set_title("10s GNSS 中断后重新定位恢复时间")
    fig.tight_layout()
    fig.savefig(rep_dir / "e04_outage_and_recovery.png")
    plt.close(fig)

    # 绘图 4: 典型代表运行轨迹对比 (s_curve, outage_10s, seed=100)
    traj_s = traj_map["s_curve"]
    imu_rep = generate_imu_stream(
        traj_s, seed=5100,
        accel_noise_std=imu_cfg["accel_noise_std_mps2"],
        gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
        accel_bias=tuple(imu_cfg["accel_bias_mps2"]),
        gyro_bias=imu_cfg["gyro_bias_radps"],
        accel_bias_rw_std=imu_cfg["accel_bias_rw_std"],
        gyro_bias_rw_std=imu_cfg["gyro_bias_rw_std"],
        enable_bias_rw=True,
    )
    gnss_rep = generate_gnss_stream(traj_s, seed=100, gnss_rate_hz=gnss_cfg["rate_hz"], pos_noise_std_m=gnss_cfg["pos_noise_std_m"], outage_intervals=[(25.0, 35.0)])
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(traj_s.px, traj_s.py, "k-", lw=2.0, label="真值")
    for m, lbl, ls in [("gnss_only", "GNSS Only", ":"), ("cv_kf", "CV-KF", "--"), ("ekf", "GNSS/IMU EKF", "-")]:
        r = run_method(m, traj_s, imu_rep, gnss_rep, kf_cfg, ekf_cfg)
        ax.plot(r["px"], r["py"], ls, lw=1.3, label=lbl)
    ax.set_xlabel("东向位置 x [m]")
    ax.set_ylabel("北向位置 y [m]")
    ax.set_title("E04 代表性轨迹对比 (S形, 10s中断, seed=100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rep_dir / "e04_representative_trajectory.png")
    plt.close(fig)

    elapsed_s = time.perf_counter() - t_start
    result = {
        "stage": "E04",
        "planned_runs": planned_total,
        "executed_runs": len(df),
        "succeeded_runs": int((df["status"] == "OK").sum()),
        "failed_runs_count": len(failed_runs),
        "failed_runs_sample": failed_runs[:10],
        "runtime_seconds": round(elapsed_s, 2),
        "preprocessing_anomaly_test": prep_test,
        "ablation_summary": df_abl.groupby(["method", "gating_enabled"]).mean(numeric_only=True).reset_index().to_dict(orient="records"),
    }
    with open(out_dir / "e04_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"=== E04 完成: {result['succeeded_runs']}/{planned_total} 成功, 耗时 {elapsed_s:.2f}s ===")
    print(sum_mc[["condition", "method", "pos_rmse_mean_m", "outage_end_err_mean_m", "recovery_time_mean_s", "unrecovered_count", "anomaly_det_rate"]].to_string(index=False))
    return result


if __name__ == "__main__":
    run_e04()
