"""E04_fix: 固定门限 vs 连续拒收软重初始化（防门限锁死）对比实验。

严格不覆盖已冻结的 out/E04/ 原始结果；输出至 out/E04_fix/。
使用与 E04 完全相同的独立测试种子 100~119 与配对噪声流。
重点验证：
- CV-KF 在 circle / stop_and_go + outlier_3x8m 工况下是否彻底消除 62.30m / 7.30m 级联发散
- EKF 在保持 100% 异常检出率与极低误拒率的同时保持零退化
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation.trajectories import generate_trajectory
from src.sensors.gnss import generate_gnss_stream
from src.sensors.imu import generate_imu_stream
from src.estimation.cv_kf import ConstantVelocityKF
from src.estimation.ekf import GNSSIMUEKF
from src.evaluation.metrics import compute_position_errors, compute_rmse, compute_max
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def _run_cv_kf(traj, gnss, kf_cfg, ekf_cfg, max_consec_rej: int) -> dict:
    kf = ConstantVelocityKF(
        accel_process_std=kf_cfg["accel_process_std_mps2"],
        gnss_pos_std=kf_cfg["gnss_pos_std_m"],
        init_pos_std=kf_cfg["init_pos_std_m"],
        init_vel_std=kf_cfg["init_vel_std_mps"],
        use_joseph_form=True,
        enable_gating=True,
        gate_chi2=ekf_cfg.get("outlier_gate_chi2", 13.816),
        max_consecutive_rejects=max_consec_rej,
        cov_inflate_factor=10.0,
    )
    kf.initialize(float(traj.px[0]), float(traj.py[0]), float(traj.vx[0]), float(traj.vy[0]))
    msgs = sorted([m for m in gnss if m.valid], key=lambda m: m.arrival_time)
    n = len(traj.t)
    px, py = np.zeros(n), np.zeros(n)
    mi = 0
    n_true_out = n_det = n_false_rej = n_norm = 0
    for i in range(n):
        if i > 0:
            kf.predict(float(traj.t[i] - traj.t[i - 1]))
        while mi < len(msgs) and msgs[mi].arrival_time <= traj.t[i] + 1e-12:
            m = msgs[mi]; mi += 1
            info = kf.update(np.array([m.x, m.y]))
            if m.is_outlier:
                n_true_out += 1
                if not info["accepted"]:
                    n_det += 1
            else:
                n_norm += 1
                if not info["accepted"]:
                    n_false_rej += 1
        px[i], py[i] = kf.x[0], kf.x[1]
    return {
        "px": px, "py": py,
        "det_rate": n_det / max(n_true_out, 1),
        "false_rej_rate": n_false_rej / max(n_norm, 1),
        "lockout_resets": kf.lockout_resets,
    }


def _run_ekf(traj, imu, gnss, ekf_cfg, max_consec_rej: int) -> dict:
    ekf = GNSSIMUEKF(
        accel_noise_std=ekf_cfg["accel_noise_std_mps2"],
        gyro_noise_std=ekf_cfg["gyro_noise_std_radps"],
        accel_bias_rw_std=ekf_cfg["accel_bias_rw_std"],
        gyro_bias_rw_std=ekf_cfg["gyro_bias_rw_std"],
        gnss_pos_std=ekf_cfg["gnss_pos_std_m"],
        init_pos_std=ekf_cfg["init_pos_std_m"],
        init_vel_std=ekf_cfg["init_vel_std_mps"],
        init_yaw_std=ekf_cfg["init_yaw_std_rad"],
        use_joseph_form=True,
        enable_gating=True,
        gate_chi2=ekf_cfg.get("outlier_gate_chi2", 13.816),
        max_consecutive_rejects=max_consec_rej,
        cov_inflate_factor=10.0,
    )
    ekf.initialize(float(traj.t[0]), (float(traj.px[0]), float(traj.py[0])), (float(traj.vx[0]), float(traj.vy[0])), float(traj.yaw[0]))
    msgs = sorted([m for m in gnss if m.valid], key=lambda m: m.arrival_time)
    n = len(traj.t)
    px, py = np.zeros(n), np.zeros(n)
    mi = 0
    n_true_out = n_det = n_false_rej = n_norm = 0
    for i in range(n):
        if i > 0:
            ekf.predict(np.array([imu.ax[i - 1], imu.ay[i - 1], imu.wz[i - 1]]), float(imu.dt[i]), record_history=False)
        while mi < len(msgs) and msgs[mi].arrival_time <= traj.t[i] + 1e-12:
            m = msgs[mi]; mi += 1
            info = ekf.update(np.array([m.x, m.y]))
            if m.is_outlier:
                n_true_out += 1
                if not info["accepted"]:
                    n_det += 1
            else:
                n_norm += 1
                if not info["accepted"]:
                    n_false_rej += 1
        px[i], py[i] = ekf.x[0], ekf.x[1]
    return {
        "px": px, "py": py,
        "det_rate": n_det / max(n_true_out, 1),
        "false_rej_rate": n_false_rej / max(n_norm, 1),
        "lockout_resets": ekf.lockout_resets,
    }


def run_e04_antilockout() -> dict:
    setup_matplotlib_style()
    sim_cfg = load_yaml("configs/simulation.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")
    kf_cfg = load_yaml("configs/kalman.yaml")["cv_kf"]
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]
    exp_cfg = load_yaml("configs/experiment.yaml")

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E04_fix")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E04_fix")

    duration = float(sim_cfg["simulation"]["duration_s"])
    rate_hz = float(sim_cfg["simulation"]["truth_rate_hz"])
    eval_start = float(sim_cfg["simulation"]["eval_window_start_s"])
    eval_end = float(sim_cfg["simulation"]["eval_window_end_s"])
    imu_cfg = sen_cfg["imu"]
    gnss_cfg = sen_cfg["gnss"]
    test_seeds = [int(s) for s in exp_cfg["splits"]["test_seeds"]]

    trajectories = ["circle", "stop_and_go", "s_curve"]
    rows = []
    for tr_name in trajectories:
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
            for label, max_rej in [("fixed_gate", 0), ("anti_lockout_N5", 5)]:
                rc = _run_cv_kf(traj, gnss, kf_cfg, ekf_cfg, max_rej)
                err_c = compute_position_errors(rc["px"], rc["py"], traj.px, traj.py)[mask]
                rows.append({
                    "trajectory": tr_name, "method": "cv_kf", "gating_mode": label, "seed": seed,
                    "pos_rmse_m": compute_rmse(err_c), "pos_max_m": compute_max(err_c),
                    "det_rate": rc["det_rate"], "false_rej_rate": rc["false_rej_rate"],
                    "lockout_resets": rc["lockout_resets"],
                })
                re = _run_ekf(traj, imu, gnss, ekf_cfg, max_rej)
                err_e = compute_position_errors(re["px"], re["py"], traj.px, traj.py)[mask]
                rows.append({
                    "trajectory": tr_name, "method": "ekf", "gating_mode": label, "seed": seed,
                    "pos_rmse_m": compute_rmse(err_e), "pos_max_m": compute_max(err_e),
                    "det_rate": re["det_rate"], "false_rej_rate": re["false_rej_rate"],
                    "lockout_resets": re["lockout_resets"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e04_antilockout_per_seed.csv", index=False, encoding="utf-8-sig")
    summary = df.groupby(["trajectory", "method", "gating_mode"], sort=False).mean(numeric_only=True).reset_index()
    summary.to_csv(out_dir / "e04_antilockout_summary.csv", index=False, encoding="utf-8-sig")

    # 对比柱状图（聚焦 CV-KF 修复前后）
    cv_sum = summary[summary["method"] == "cv_kf"]
    x = np.arange(len(trajectories))
    w = 0.35
    fixed_vals = [float(cv_sum[(cv_sum["trajectory"] == tr) & (cv_sum["gating_mode"] == "fixed_gate")]["pos_rmse_m"].iloc[0]) for tr in trajectories]
    fix_vals = [float(cv_sum[(cv_sum["trajectory"] == tr) & (cv_sum["gating_mode"] == "anti_lockout_N5")]["pos_rmse_m"].iloc[0]) for tr in trajectories]

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.bar(x - w / 2, fixed_vals, w, color="#C44E52", label="固定门限 (无保护)")
    ax.bar(x + w / 2, fix_vals, w, color="#55A868", label="防锁死软重初始化 (N=5)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(trajectories)
    ax.set_ylabel("位置 RMSE [m] (对数坐标)")
    ax.set_title("E04_fix: CV-KF 在 outlier_3x8m 工况下的防门限锁死修复对比 (20测试种子)")
    ax.legend()
    for i in range(len(trajectories)):
        ax.text(i - w / 2, fixed_vals[i] * 1.12, f"{fixed_vals[i]:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + w / 2, fix_vals[i] * 1.12, f"{fix_vals[i]:.2f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(rep_dir / "e04_antilockout_comparison.png")
    plt.close(fig)

    with open(out_dir / "e04_antilockout_result.json", "w", encoding="utf-8") as f:
        json.dump({"stage": "E04_fix", "summary": summary.to_dict(orient="records")}, f, ensure_ascii=False, indent=2)

    print("=== E04_fix 防门限锁死对比 (outlier_3x8m, 20测试种子) ===")
    print(summary[["trajectory", "method", "gating_mode", "pos_rmse_m", "pos_max_m", "det_rate", "false_rej_rate", "lockout_resets"]].to_string(index=False))
    return {"stage": "E04_fix", "summary": summary.to_dict(orient="records")}


if __name__ == "__main__":
    run_e04_antilockout()
