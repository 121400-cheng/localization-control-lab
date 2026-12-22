"""E01: GNSS定位基线可复现实验。

工况：
- A：无延迟、无中断
- B：100ms延迟、无中断
- C：无延迟、5秒中断 [25, 30) s
- D：100ms延迟、5秒中断 [25, 30) s

评分区间：[5, 60) s；随机种子：0~9。
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation.trajectories import generate_trajectory
from src.sensors.gnss import generate_gnss_stream
from src.estimation.gnss_only import run_gnss_zoh
from src.evaluation.metrics import (
    compute_position_errors,
    compute_rmse,
    compute_mae,
    compute_p95,
    compute_max,
)
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def run_e01() -> dict:
    setup_matplotlib_style()
    sim_cfg = load_yaml("configs/simulation.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")
    exp_cfg = load_yaml("configs/experiment.yaml")

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E01")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E01")

    duration = float(sim_cfg["simulation"]["duration_s"])
    truth_rate = float(sim_cfg["simulation"]["truth_rate_hz"])
    eval_start = float(sim_cfg["simulation"]["eval_window_start_s"])
    eval_end = float(sim_cfg["simulation"]["eval_window_end_s"])
    gnss_rate = float(sen_cfg["gnss"]["rate_hz"])
    noise_std = float(sen_cfg["gnss"]["pos_noise_std_m"])
    seeds = [int(s) for s in exp_cfg["splits"]["e01_seeds"]]

    traj = generate_trajectory(
        "s_curve",
        duration_s=duration,
        rate_hz=truth_rate,
        **sim_cfg["e01_trajectory"],
    )
    eval_mask = (traj.t >= eval_start - 1e-12) & (traj.t < eval_end - 1e-12)

    conditions = {
        "A_no_delay_no_outage": {"delay_s": 0.0, "outages": []},
        "B_100ms_delay_no_outage": {"delay_s": 0.1, "outages": []},
        "C_no_delay_5s_outage": {"delay_s": 0.0, "outages": [(25.0, 30.0)]},
        "D_100ms_delay_5s_outage": {"delay_s": 0.1, "outages": [(25.0, 30.0)]},
    }

    rows = []
    seed0_traces = {}

    for cond_name, c in conditions.items():
        for seed in seeds:
            msgs = generate_gnss_stream(
                traj=traj,
                seed=seed,
                gnss_rate_hz=gnss_rate,
                pos_noise_std_m=noise_std,
                delay_s=c["delay_s"],
                outage_intervals=c["outages"],
            )
            res = run_gnss_zoh(traj.t, msgs)
            err = compute_position_errors(res["px"], res["py"], traj.px, traj.py)
            err_eval = err[eval_mask]
            valid_eval = res["has_valid"][eval_mask]
            age_eval = res["data_age"][eval_mask]
            delay_eval = res["meas_delay"][eval_mask]

            expected_frames = int(round((eval_end - eval_start) * gnss_rate))
            frames_in_eval = sum(
                1 for m in msgs if m.valid and eval_start <= m.arrival_time < eval_end
            )
            eff_rate = frames_in_eval / (eval_end - eval_start)
            valid_ratio = frames_in_eval / expected_frames

            rows.append({
                "condition": cond_name,
                "seed": seed,
                "rmse_m": compute_rmse(err_eval),
                "mae_m": compute_mae(err_eval),
                "p95_m": compute_p95(err_eval),
                "max_m": compute_max(err_eval),
                "valid_rate": float(valid_ratio),
                "update_rate_hz": float(eff_rate),
                "mean_delay_ms": float(np.nanmean(delay_eval) * 1000.0),
                "mean_data_age_ms": float(np.nanmean(age_eval) * 1000.0),
                "max_data_age_ms": float(np.nanmax(age_eval) * 1000.0),
                "zoh_availability": float(np.mean(valid_eval)),
            })

            if seed == 0:
                seed0_traces[cond_name] = {
                    "t": traj.t,
                    "px": res["px"],
                    "py": res["py"],
                    "err": err,
                    "data_age": res["data_age"],
                    "sample_time_used": res["sample_time_used"],
                    "arrival_time_used": res["arrival_time_used"],
                }

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e01_per_seed.csv", index=False, encoding="utf-8-sig")

    ref_map = exp_cfg["e01_reference_rmse_m"]
    summary = (
        df.groupby("condition", sort=False)
        .agg(
            rmse_mean_m=("rmse_m", "mean"),
            rmse_std_m=("rmse_m", "std"),
            mae_mean_m=("mae_m", "mean"),
            p95_mean_m=("p95_m", "mean"),
            max_mean_m=("max_m", "mean"),
            valid_rate_mean=("valid_rate", "mean"),
            update_rate_hz_mean=("update_rate_hz", "mean"),
            mean_delay_ms=("mean_delay_ms", "mean"),
            mean_data_age_ms=("mean_data_age_ms", "mean"),
            max_data_age_ms=("max_data_age_ms", "mean"),
        )
        .reset_index()
    )
    summary["ref_rmse_m"] = summary["condition"].map(ref_map)
    summary["abs_diff_vs_ref_m"] = (summary["rmse_mean_m"] - summary["ref_rmse_m"]).abs()
    summary.to_csv(out_dir / "e01_summary.csv", index=False, encoding="utf-8-sig")

    # 保存 seed=0 详细逐时刻记录（采样时间、到达时间、输出时间、数据年龄、真值、估计、误差）
    trace_d = seed0_traces["D_100ms_delay_5s_outage"]
    pd.DataFrame({
        "output_time_s": traj.t,
        "sample_time_s": trace_d["sample_time_used"],
        "arrival_time_s": trace_d["arrival_time_used"],
        "data_age_s": trace_d["data_age"],
        "true_x_m": traj.px,
        "true_y_m": traj.py,
        "est_x_m": trace_d["px"],
        "est_y_m": trace_d["py"],
        "pos_err_m": trace_d["err"],
    }).to_csv(out_dir / "e01_seed0_condition_D_timeseries.csv", index=False, encoding="utf-8-sig")

    # 绘图 1: 轨迹对比 (seed=0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(traj.px, traj.py, "k-", lw=2.0, label="真值轨迹")
    for label, key, style in [
        ("A: 无延迟无中断", "A_no_delay_no_outage", "-"),
        ("D: 100ms延迟+5s中断", "D_100ms_delay_5s_outage", "--"),
    ]:
        tr = seed0_traces[key]
        ax.plot(tr["px"], tr["py"], style, lw=1.2, alpha=0.85, label=label)
    ax.set_xlabel("东向位置 x [m]")
    ax.set_ylabel("北向位置 y [m]")
    ax.set_title("E01 GNSS 零阶保持定位轨迹对比 (seed=0)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rep_dir / "e01_trajectory_seed0.png")
    plt.close(fig)

    # 绘图 2: 四工况误差曲线 (seed=0)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for label, key in [
        ("A: 无延迟无中断", "A_no_delay_no_outage"),
        ("B: 100ms延迟无中断", "B_100ms_delay_no_outage"),
        ("C: 无延迟5s中断", "C_no_delay_5s_outage"),
        ("D: 100ms延迟5s中断", "D_100ms_delay_5s_outage"),
    ]:
        ax.plot(traj.t, seed0_traces[key]["err"], lw=1.1, alpha=0.9, label=label)
    ax.axvspan(25.0, 30.0, color="red", alpha=0.12, label="GNSS中断区间 [25, 30)s")
    ax.axvline(5.0, color="gray", ls=":", lw=1.2, label="评分区间起点 5s")
    ax.set_xlabel("时间 t [s]")
    ax.set_ylabel("水平定位误差 [m]")
    ax.set_title("E01 四种工况下水平定位误差随时间变化 (seed=0)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(rep_dir / "e01_error_curves_seed0.png")
    plt.close(fig)

    # 绘图 3: RMSE与参考基线柱状对比
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(summary))
    w = 0.35
    ax.bar(x - w / 2, summary["rmse_mean_m"], w, yerr=summary["rmse_std_m"], capsize=4, label="本次复现均值±标准差")
    ax.bar(x + w / 2, summary["ref_rmse_m"], w, label="参考基线")
    ax.set_xticks(x)
    ax.set_xticklabels(["A", "B", "C", "D"])
    ax.set_ylabel("水平定位 RMSE [m]")
    ax.set_title("E01 GNSS 基线 RMSE 复现对比 (10个随机种子)")
    ax.legend()
    for i, r in summary.iterrows():
        ax.text(i - w / 2, r["rmse_mean_m"] + 0.04, f"{r['rmse_mean_m']:.4f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, r["ref_rmse_m"] + 0.04, f"{r['ref_rmse_m']:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(rep_dir / "e01_rmse_comparison.png")
    plt.close(fig)

    result = {
        "stage": "E01",
        "summary": summary.to_dict(orient="records"),
        "max_abs_diff_vs_ref_m": float(summary["abs_diff_vs_ref_m"].max()),
    }
    with open(out_dir / "e01_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=== E01 GNSS 基线结果 ===")
    print(summary[["condition", "rmse_mean_m", "ref_rmse_m", "abs_diff_vs_ref_m", "p95_mean_m", "valid_rate_mean", "mean_delay_ms"]].to_string(index=False))
    return result


if __name__ == "__main__":
    run_e01()
