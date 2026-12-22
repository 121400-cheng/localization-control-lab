"""E03: KF与EKF多传感器融合实验。

内容：
1. 数值差分校验 EKF 状态转移解析雅可比矩阵 F
2. 四种方法对比：A. GNSS Only, B. IMU Only, C. CV-KF, D. GNSS/IMU EKF（开发种子 0~9）
3. 创新序列 (Innovation)、NIS 一致性检验与协方差正定性 (min_eig) 检查
4. EKF 在线零偏估计 (bax, bay, bgz) 收敛分析
5. 延迟处理三组对比：无延迟融合、100ms延迟（忽略延迟）、100ms延迟（历史缓存回滚重放补偿）
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation.trajectories import generate_trajectory
from src.sensors.gnss import generate_gnss_stream
from src.sensors.imu import generate_imu_stream
from src.estimation.ekf import check_jacobian_numerical
from src.estimation.runners import run_method
from src.evaluation.metrics import (
    compute_position_errors,
    compute_rmse,
    compute_p95,
    compute_max,
    compute_yaw_rmse,
)
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def run_e03() -> dict:
    setup_matplotlib_style()
    sim_cfg = load_yaml("configs/simulation.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")
    kf_cfg = load_yaml("configs/kalman.yaml")["cv_kf"]
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]
    exp_cfg = load_yaml("configs/experiment.yaml")

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E03")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E03")

    duration = float(sim_cfg["simulation"]["duration_s"])
    rate_hz = float(sim_cfg["simulation"]["truth_rate_hz"])
    eval_start = float(sim_cfg["simulation"]["eval_window_start_s"])
    eval_end = float(sim_cfg["simulation"]["eval_window_end_s"])
    seeds = [int(s) for s in exp_cfg["splits"]["dev_seeds"]]
    imu_cfg = sen_cfg["imu"]
    gnss_cfg = sen_cfg["gnss"]

    # 1. 雅可比矩阵数值差分校验
    rng = np.random.default_rng(42)
    jac_max_errs = []
    for _ in range(10):
        x = rng.uniform([-10, -10, -5, -5, -np.pi, -0.2, -0.2, -0.05], [10, 10, 5, 5, np.pi, 0.2, 0.2, 0.05])
        u = rng.uniform([-2.0, -2.0, -1.0], [2.0, 2.0, 1.0])
        err, _, _ = check_jacobian_numerical(x, u, dt=0.01, eps=1e-6)
        jac_max_errs.append(err)
    jac_check_max = float(np.max(jac_max_errs))

    # 2. 四种方法在 S形轨迹（正常无延迟 + 5s中断）上的 10 个开发种子对比
    traj = generate_trajectory("s_curve", duration_s=duration, rate_hz=rate_hz, **sim_cfg["e01_trajectory"])
    eval_mask = (traj.t >= eval_start - 1e-12) & (traj.t < eval_end - 1e-12)

    methods = ["gnss_only", "imu_only", "cv_kf", "ekf"]
    conds = {
        "normal": {"delay_s": 0.0, "outages": []},
        "outage_5s": {"delay_s": 0.0, "outages": [(25.0, 30.0)]},
    }

    rows = []
    seed0_ekf_normal = None
    seed0_imu_normal = None
    seed0_traces_outage = {}

    for cond_name, c in conds.items():
        for seed in seeds:
            imu = generate_imu_stream(
                traj,
                seed=seed + 1000,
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
                delay_s=c["delay_s"],
                outage_intervals=c["outages"],
            )
            for m in methods:
                res = run_method(m, traj, imu, gnss, kf_cfg, ekf_cfg, delay_mode="compensate", enable_gating=False)
                perr = compute_position_errors(res["px"], res["py"], traj.px, traj.py)[eval_mask]
                verr = (
                    compute_position_errors(res["vx"], res["vy"], traj.vx, traj.vy)[eval_mask]
                    if np.any(np.isfinite(res["vx"]))
                    else np.array([np.nan])
                )
                yerr_deg = (
                    float(np.rad2deg(compute_yaw_rmse(res["yaw"][eval_mask], traj.yaw[eval_mask])))
                    if np.any(np.isfinite(res["yaw"]))
                    else float("nan")
                )
                nis = res["nis"]
                rows.append({
                    "condition": cond_name,
                    "method": m,
                    "seed": seed,
                    "pos_rmse_m": compute_rmse(perr),
                    "pos_p95_m": compute_p95(perr),
                    "pos_max_m": compute_max(perr),
                    "vel_rmse_mps": compute_rmse(verr),
                    "yaw_rmse_deg": yerr_deg,
                    "nis_mean": float(np.mean(nis)) if len(nis) > 0 else float("nan"),
                    "nis_within_95": float(np.mean(nis <= 5.991)) if len(nis) > 0 else float("nan"),
                    "min_cov_eig": float(np.min(res["min_eigs"])) if len(res["min_eigs"]) > 0 else float("nan"),
                    "total_time_ms": float(res["total_time_ms"]),
                })
                if seed == 0 and cond_name == "normal" and m == "ekf":
                    seed0_ekf_normal = res
                    seed0_imu_normal = imu
                if seed == 0 and cond_name == "outage_5s":
                    seed0_traces_outage[m] = res

    df_methods = pd.DataFrame(rows)
    df_methods.to_csv(out_dir / "e03_methods_per_seed.csv", index=False, encoding="utf-8-sig")

    summary = (
        df_methods.groupby(["condition", "method"], sort=False)
        .agg(
            pos_rmse_mean_m=("pos_rmse_m", "mean"),
            pos_rmse_std_m=("pos_rmse_m", "std"),
            pos_p95_mean_m=("pos_p95_m", "mean"),
            vel_rmse_mean_mps=("vel_rmse_mps", "mean"),
            yaw_rmse_mean_deg=("yaw_rmse_deg", "mean"),
            nis_mean=("nis_mean", "mean"),
            nis_within_95=("nis_within_95", "mean"),
            min_cov_eig=("min_cov_eig", "min"),
            total_time_ms=("total_time_ms", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "e03_methods_summary.csv", index=False, encoding="utf-8-sig")

    # 3. EKF 延迟处理对比（无延迟 / 100ms忽略延迟 / 100ms历史缓存重放补偿）
    delay_rows = []
    for seed in seeds:
        imu = generate_imu_stream(
            traj,
            seed=seed + 1000,
            accel_noise_std=imu_cfg["accel_noise_std_mps2"],
            gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
            accel_bias=tuple(imu_cfg["accel_bias_mps2"]),
            gyro_bias=imu_cfg["gyro_bias_radps"],
            accel_bias_rw_std=imu_cfg["accel_bias_rw_std"],
            gyro_bias_rw_std=imu_cfg["gyro_bias_rw_std"],
            enable_bias_rw=True,
        )
        gnss_0 = generate_gnss_stream(traj, seed=seed, gnss_rate_hz=gnss_cfg["rate_hz"], pos_noise_std_m=gnss_cfg["pos_noise_std_m"], delay_s=0.0)
        gnss_100 = generate_gnss_stream(traj, seed=seed, gnss_rate_hz=gnss_cfg["rate_hz"], pos_noise_std_m=gnss_cfg["pos_noise_std_m"], delay_s=0.1)

        for label, g_msgs, dmode in [
            ("no_delay", gnss_0, "ignore"),
            ("delay_100ms_ignore", gnss_100, "ignore"),
            ("delay_100ms_compensate", gnss_100, "compensate"),
        ]:
            res = run_method("ekf", traj, imu, g_msgs, kf_cfg, ekf_cfg, delay_mode=dmode)
            perr = compute_position_errors(res["px"], res["py"], traj.px, traj.py)[eval_mask]
            delay_rows.append({
                "mode": label,
                "seed": seed,
                "pos_rmse_m": compute_rmse(perr),
                "pos_p95_m": compute_p95(perr),
                "nis_mean": float(np.mean(res["nis"])),
                "nis_within_95": float(np.mean(res["nis"] <= 5.991)),
            })
    df_delay = pd.DataFrame(delay_rows)
    df_delay.to_csv(out_dir / "e03_delay_comparison_per_seed.csv", index=False, encoding="utf-8-sig")
    delay_summary = df_delay.groupby("mode", sort=False).agg(
        pos_rmse_mean_m=("pos_rmse_m", "mean"),
        pos_rmse_std_m=("pos_rmse_m", "std"),
        pos_p95_mean_m=("pos_p95_m", "mean"),
        nis_mean=("nis_mean", "mean"),
        nis_within_95=("nis_within_95", "mean"),
    ).reset_index()
    delay_summary.to_csv(out_dir / "e03_delay_comparison_summary.csv", index=False, encoding="utf-8-sig")

    # 绘图 1: 5s GNSS 中断下四种方法轨迹与误差对比 (seed=0)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].plot(traj.px, traj.py, "k-", lw=2.0, label="真值")
    for m, label, ls in [
        ("gnss_only", "GNSS Only", ":"),
        ("cv_kf", "CV-KF", "--"),
        ("ekf", "GNSS/IMU EKF", "-"),
    ]:
        r = seed0_traces_outage[m]
        axes[0].plot(r["px"], r["py"], ls, lw=1.3, label=label)
    axes[0].set_xlabel("东向位置 x [m]")
    axes[0].set_ylabel("北向位置 y [m]")
    axes[0].set_title("5s GNSS 中断工况轨迹对比 (seed=0)")
    axes[0].legend()

    for m, label in [
        ("gnss_only", "GNSS Only"),
        ("cv_kf", "CV-KF"),
        ("ekf", "GNSS/IMU EKF"),
    ]:
        r = seed0_traces_outage[m]
        perr = compute_position_errors(r["px"], r["py"], traj.px, traj.py)
        axes[1].plot(traj.t, perr, lw=1.2, label=label)
    axes[1].axvspan(25.0, 30.0, color="red", alpha=0.12, label="GNSS中断 [25, 30)s")
    axes[1].set_xlabel("时间 t [s]")
    axes[1].set_ylabel("水平位置误差 [m]")
    axes[1].set_title("5s GNSS 中断误差曲线 (seed=0)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(rep_dir / "e03_outage5s_comparison.png")
    plt.close(fig)

    # 绘图 2: EKF 零偏在线估计与 NIS 一致性 (seed=0)
    if seed0_ekf_normal is not None and seed0_imu_normal is not None:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
        t = traj.t
        axes[0, 0].plot(t, seed0_imu_normal.true_bax, "k--", label="真实 bax")
        axes[0, 0].plot(t, seed0_ekf_normal["bax"], label="EKF估计 bax")
        axes[0, 0].set_ylabel("bax [m/s²]")
        axes[0, 0].set_title("加速度计 x 零偏估计")
        axes[0, 0].legend()

        axes[0, 1].plot(t, seed0_imu_normal.true_bgz, "k--", label="真实 bgz")
        axes[0, 1].plot(t, seed0_ekf_normal["bgz"], label="EKF估计 bgz")
        axes[0, 1].set_ylabel("bgz [rad/s]")
        axes[0, 1].set_title("陀螺仪 z 零偏估计")
        axes[0, 1].legend()

        nis = seed0_ekf_normal["nis"]
        axes[1, 0].plot(nis, lw=0.9, label="NIS")
        axes[1, 0].axhline(5.991, color="crimson", ls="--", label="χ²(2, 0.95)=5.991")
        axes[1, 0].axhline(2.0, color="green", ls=":", label="理论均值=2.0")
        axes[1, 0].set_xlabel("GNSS 更新帧序号")
        axes[1, 0].set_ylabel("NIS")
        axes[1, 0].set_title(f"EKF 创新一致性检验 (95%内占比={np.mean(nis<=5.991)*100:.1f}%)")
        axes[1, 0].legend(fontsize=8)

        innov = seed0_ekf_normal["innovations"]
        axes[1, 1].plot(innov[:, 0], alpha=0.8, lw=0.8, label="东向创新")
        axes[1, 1].plot(innov[:, 1], alpha=0.8, lw=0.8, label="北向创新")
        axes[1, 1].set_xlabel("GNSS 更新帧序号")
        axes[1, 1].set_ylabel("创新残差 [m]")
        axes[1, 1].set_title("EKF 位置创新序列")
        axes[1, 1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(rep_dir / "e03_ekf_bias_and_nis.png")
        plt.close(fig)

    # 绘图 3: 延迟补偿效果柱状图
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labels = ["无延迟", "100ms延迟\n(忽略延迟)", "100ms延迟\n(历史回滚重放)"]
    ax.bar(labels, delay_summary["pos_rmse_mean_m"], yerr=delay_summary["pos_rmse_std_m"], capsize=5, color=["#4C72B0", "#C44E52", "#55A868"])
    for i, v in enumerate(delay_summary["pos_rmse_mean_m"]):
        ax.text(i, v + 0.015, f"{v:.4f} m", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("位置 RMSE [m]")
    ax.set_title("E03 EKF 测量延迟补偿对比 (10个开发种子)")
    fig.tight_layout()
    fig.savefig(rep_dir / "e03_delay_compensation.png")
    plt.close(fig)

    result = {
        "stage": "E03",
        "jacobian_max_abs_err": jac_check_max,
        "jacobian_check_passed": bool(jac_check_max < 1e-6),
        "methods_summary": summary.to_dict(orient="records"),
        "delay_summary": delay_summary.to_dict(orient="records"),
    }
    with open(out_dir / "e03_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"=== E03 雅可比数值校验最大误差: {jac_check_max:.3e} ===")
    print("=== E03 方法对比汇总 ===")
    print(summary[["condition", "method", "pos_rmse_mean_m", "vel_rmse_mean_mps", "yaw_rmse_mean_deg", "nis_mean", "nis_within_95"]].to_string(index=False))
    print("=== E03 延迟补偿对比 ===")
    print(delay_summary.to_string(index=False))
    return result


if __name__ == "__main__":
    run_e03()
