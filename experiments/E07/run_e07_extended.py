"""E07_ext: NCLT 跨日期扩展验证 + 防门限锁死对比 + 模拟失锁恢复与时间偏移敏感性分析。

严格不覆盖已冻结的 out/E07/ 原始结果；输出至 out/E07_ext/。
数据集：
- 2012-01-08: winA [300, 420)s (原发生 232/462 拒收锁死!), winB [900, 1020)s
- 2012-01-15: winC [300, 420)s, winD [900, 1020)s (独立跨日期验证!)
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.datasets.nclt import load_nclt_window
from src.estimation.cv_kf import ConstantVelocityKF
from src.estimation.ekf import GNSSIMUEKF
from src.evaluation.metrics import (
    compute_position_errors,
    compute_rmse,
    compute_p95,
    compute_max,
    compute_outage_metrics,
    compute_recovery_time,
)
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def replay_extended(
    data: dict,
    date_tag: str,
    window_name: str,
    kf_cfg: dict,
    max_consec_rej: int,
    sim_outage_rel: tuple[float, float] | None = None,
    gps_time_shift_s: float = 0.0,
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

    gps_t = gps["t"] + gps_time_shift_s
    gps_px, gps_py = gps["px"], gps["py"]

    # 模拟 5s GNSS 失锁（可选）
    if sim_outage_rel is not None:
        keep = ~(((gps_t - t0) >= sim_outage_rel[0]) & ((gps_t - t0) < sim_outage_rel[1]))
        gps_t_use, gps_px_use, gps_py_use = gps_t[keep], gps_px[keep], gps_py[keep]
    else:
        gps_t_use, gps_px_use, gps_py_use = gps_t, gps_px, gps_py

    # 前 2s 加速度偏置简单诊断（不作弊使用整段真值）
    gps_r_std = 2.5
    kf = ConstantVelocityKF(
        accel_process_std=kf_cfg["accel_process_std_mps2"],
        gnss_pos_std=gps_r_std, init_pos_std=3.0, init_vel_std=2.0,
        use_joseph_form=True,
    )
    kf.initialize(float(gps_px_use[0]), float(gps_py_use[0]), vx0, vy0)

    ekf = GNSSIMUEKF(
        accel_noise_std=0.25, gyro_noise_std=0.015,
        accel_bias_rw_std=0.005, gyro_bias_rw_std=0.001,
        gnss_pos_std=gps_r_std, init_pos_std=3.0, init_vel_std=2.0, init_yaw_std=0.2,
        use_joseph_form=True, enable_gating=True, gate_chi2=18.42,
        max_consecutive_rejects=max_consec_rej, cov_inflate_factor=10.0,
    )
    ekf.initialize(t0, (float(gps_px_use[0]), float(gps_py_use[0])), (vx0, vy0), gt_yaw0)

    raw_x, raw_y = np.zeros(n), np.zeros(n)
    kf_x, kf_y = np.zeros(n), np.zeros(n)
    ekf_x, ekf_y = np.zeros(n), np.zeros(n)
    g_idx = 0
    latest_gx, latest_gy = float(gps_px_use[0]), float(gps_py_use[0])
    n_rej = 0

    for i in range(n):
        ti = float(t_imu[i])
        if i > 0:
            dt = float(np.clip(t_imu[i] - t_imu[i - 1], 1e-4, 0.2))
            kf.predict(dt)
            ekf.predict(np.array([imu["ax_flu"][i - 1], imu["ay_flu"][i - 1], imu["wz_flu"][i - 1]]), dt, record_history=False)
        while g_idx < len(gps_t_use) and gps_t_use[g_idx] <= ti + 1e-9:
            latest_gx, latest_gy = float(gps_px_use[g_idx]), float(gps_py_use[g_idx])
            g_idx += 1
            z = np.array([latest_gx, latest_gy])
            kf.update(z)
            info = ekf.update(z)
            if not info["accepted"]:
                n_rej += 1
        raw_x[i], raw_y[i] = latest_gx, latest_gy
        kf_x[i], kf_y[i] = kf.x[0], kf.x[1]
        ekf_x[i], ekf_y[i] = ekf.x[0], ekf.x[1]

    eval_mask = t_rel >= 5.0
    out_metrics = {}
    for mname, px, py in [("raw_gps", raw_x, raw_y), ("cv_kf", kf_x, kf_y), ("ekf", ekf_x, ekf_y)]:
        err_full = compute_position_errors(px, py, gt_x, gt_y)
        err = err_full[eval_mask]
        row = {
            "date": date_tag, "window": window_name,
            "mode": f"antilockout_N{max_consec_rej}" if max_consec_rej > 0 else "fixed_gate",
            "method": mname,
            "pos_rmse_m": round(compute_rmse(err), 4),
            "pos_p95_m": round(compute_p95(err), 4),
            "pos_max_m": round(compute_max(err), 4),
            "final_drift_m": round(float(err[-1]), 4),
            "gps_frames": int(len(gps_t_use)),
            "ekf_rejected": n_rej if mname == "ekf" else 0,
            "lockout_resets": ekf.lockout_resets if mname == "ekf" else 0,
        }
        if sim_outage_rel is not None:
            om = compute_outage_metrics(t_rel, err_full, sim_outage_rel[0], sim_outage_rel[1])
            first_post = None
            for tg in gps_t_use:
                if (tg - t0) >= sim_outage_rel[1] - 1e-6:
                    first_post = float(tg - t0)
                    break
            # 实测消费级 GPS 本底误差约 5m，恢复阈值采用 8m 保持 1s（研究定义）
            rt, ok = compute_recovery_time(t_rel, err_full, first_post, threshold_m=8.0, hold_duration_s=1.0)
            row["outage_end_err_m"] = round(om["outage_end_err_m"], 4)
            row["recovery_time_s"] = round(rt, 3) if rt is not None else None
            row["recovered_lt8m"] = bool(ok)
        out_metrics[mname] = row

    traces = {"t": t_rel, "gt_x": gt_x, "gt_y": gt_y, "raw_x": raw_x, "raw_y": raw_y, "ekf_x": ekf_x, "ekf_y": ekf_y}
    return out_metrics, traces


def run_e07_extended() -> dict:
    setup_matplotlib_style()
    base = PROJECT_ROOT / "data" / "raw" / "nclt"
    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E07_ext")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E07_ext")
    kf_cfg = load_yaml("configs/kalman.yaml")["cv_kf"]

    datasets = [
        ("2012-01-08", "winA_300_420s", 300.0, 120.0),
        ("2012-01-08", "winB_900_1020s", 900.0, 120.0),
        ("2012-01-15", "winC_300_420s", 300.0, 120.0),
        ("2012-01-15", "winD_900_1020s", 900.0, 120.0),
    ]

    all_rows = []
    diags = {}
    winA_compare = {}

    for dtag, wname, ts, dur in datasets:
        gt_p = base / f"groundtruth_{dtag}.csv"
        gps_p = base / dtag / "gps.csv"
        ms_p = base / dtag / "ms25.csv"
        if not (gt_p.exists() and gps_p.exists() and ms_p.exists()):
            print(f"[SKIP] Missing NCLT {dtag}")
            continue
        data = load_nclt_window(gt_p, gps_p, ms_p, t_start_s=ts, duration_s=dur)
        diags[f"{dtag}_{wname}"] = data["diagnostics"]

        for max_rej in [0, 5]:
            metrics, tr = replay_extended(data, dtag, wname, kf_cfg, max_consec_rej=max_rej)
            for row in metrics.values():
                if max_rej == 0 or row["method"] == "ekf":
                    all_rows.append(row)
            if dtag == "2012-01-08" and wname == "winA_300_420s":
                winA_compare[max_rej] = tr

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "e07_cross_date_summary.csv", index=False, encoding="utf-8-sig")

    # 模拟 5s GNSS 失锁与时间偏移敏感性（2012-01-15 winC）
    outage_rows = []
    shift_rows = []
    d15_gt = base / "groundtruth_2012-01-15.csv"
    d15_gps = base / "2012-01-15" / "gps.csv"
    d15_ms = base / "2012-01-15" / "ms25.csv"
    if d15_gt.exists() and d15_gps.exists() and d15_ms.exists():
        d_c = load_nclt_window(d15_gt, d15_gps, d15_ms, t_start_s=300.0, duration_s=120.0)
        om, _ = replay_extended(d_c, "2012-01-15", "winC_outage5s", kf_cfg, max_consec_rej=5, sim_outage_rel=(45.0, 50.0))
        outage_rows = list(om.values())
        pd.DataFrame(outage_rows).to_csv(out_dir / "e07_simulated_outage.csv", index=False, encoding="utf-8-sig")

        for shift_ms in [-200, -100, 0, 100, 200]:
            sm, _ = replay_extended(d_c, "2012-01-15", f"shift_{shift_ms}ms", kf_cfg, max_consec_rej=5, gps_time_shift_s=shift_ms / 1000.0)
            row = sm["ekf"]
            row["gps_time_shift_ms"] = shift_ms
            shift_rows.append(row)
        pd.DataFrame(shift_rows).to_csv(out_dir / "e07_time_shift_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 绘图：winA 修复前后对比
    if 0 in winA_compare and 5 in winA_compare:
        t0_tr = winA_compare[0]
        t5_tr = winA_compare[5]
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
        axes[0].plot(t0_tr["gt_x"], t0_tr["gt_y"], "k-", lw=2.0, label="NCLT 参考真值")
        axes[0].plot(t0_tr["raw_x"], t0_tr["raw_y"], ":", lw=1.1, label="原始 GPS")
        axes[0].plot(t5_tr["ekf_x"], t5_tr["ekf_y"], "-", lw=1.3, color="#55A868", label="EKF (防锁死 N=5)")
        axes[0].set_xlabel("东向 x [m]")
        axes[0].set_ylabel("北向 y [m]")
        axes[0].set_title("NCLT 2012-01-08 winA 轨迹对比 (修复后)")
        axes[0].legend(fontsize=8)

        e_fix0 = compute_position_errors(t0_tr["ekf_x"], t0_tr["ekf_y"], t0_tr["gt_x"], t0_tr["gt_y"])
        e_fix5 = compute_position_errors(t5_tr["ekf_x"], t5_tr["ekf_y"], t5_tr["gt_x"], t5_tr["gt_y"])
        e_raw = compute_position_errors(t5_tr["raw_x"], t5_tr["raw_y"], t5_tr["gt_x"], t5_tr["gt_y"])
        axes[1].plot(t0_tr["t"], e_fix0, "--", color="#C44E52", lw=1.2, label="EKF 固定门限 (锁死发散)")
        axes[1].plot(t5_tr["t"], e_fix5, "-", color="#55A868", lw=1.3, label="EKF 防锁死 (N=5)")
        axes[1].plot(t5_tr["t"], e_raw, ":", color="gray", lw=1.0, label="原始 GPS")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("窗口相对时间 [s]")
        axes[1].set_ylabel("水平位置误差 [m] (对数坐标)")
        axes[1].set_title("NCLT winA 门限锁死修复前后误差对比")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(rep_dir / "e07_winA_antilockout.png")
        plt.close(fig)

    res = {
        "stage": "E07_ext",
        "diagnostics": diags,
        "cross_date_results": all_rows,
        "simulated_outage_2012_01_15": outage_rows,
        "time_shift_sensitivity": shift_rows,
    }
    with open(out_dir / "e07_ext_result.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("=== E07_ext 跨日期与防门限锁死结果 ===")
    print(df[["date", "window", "mode", "method", "pos_rmse_m", "pos_max_m", "ekf_rejected", "lockout_resets"]].to_string(index=False))
    if outage_rows:
        print("=== E07_ext 模拟 5s GNSS 失锁 (2012-01-15 winC) ===")
        print(pd.DataFrame(outage_rows)[["method", "pos_rmse_m", "outage_end_err_m", "recovery_time_s", "recovered_lt8m"]].to_string(index=False))
    if shift_rows:
        print("=== E07_ext GPS 时间戳偏移敏感性 ===")
        print(pd.DataFrame(shift_rows)[["gps_time_shift_ms", "pos_rmse_m", "pos_max_m", "ekf_rejected", "lockout_resets"]].to_string(index=False))
    return res


if __name__ == "__main__":
    run_e07_extended()
