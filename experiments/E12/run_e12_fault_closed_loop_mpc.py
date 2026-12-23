"""E12: 故障工况下的“定位-控制”联合真闭环与离散 LTV-MPC 验证实验。

严格不覆盖已冻结的 E00–E11 结果；输出至 out/E12/ 与 reports/figures/E12/。

研究核心问题：
“机器人在闭环行驶中突发 10s GNSS 失锁或连续 8m 多径跳变时，会不会偏出安全走廊(|ey|>1.5m)？
 E11 提出的 Huber + 自适应 R + 轮速 NHC 融合以及带预瞄约束的离散 LTV-MPC 能救回多少？”

两组实验矩阵（独立推动各自 UnicyclePlant 真闭环，10 个配对随机种子 200~209）：
- 实验组 A（定位架构抗故障闭环对比，固定控制器 LTV-MPC 50Hz，S形轨迹）：
  4 种故障工况 (normal / outage_10s / outlier_5x8m / compound_delay_outage_outlier)
  × 4 种在线定位反馈链路：
    1) ungated_ekf: 无门限标准 EKF（展示多径野值直接拉偏转向脱轨）
    2) fixed_gate_ekf: 带卡方门限标准 EKF（抗野值，但 10s 失锁纯惯导漂移脱轨）
    3) huber_ekf: Huber 平滑降权 EKF（无轮速）
    4) huber_wheel_nhc_ekf: E11 完整方案（Huber + 自适应 R + 轮速 + NHC）
- 实验组 B（控制器架构对比，固定 huber_wheel_nhc_ekf，初始横向偏移 1.0m + 10s GNSS 失锁）：
  对比 PID / Pure Pursuit / LQR / Discrete LTV-MPC 在跟踪精度、走廊越界率、控制平滑度与单步耗时上的表现。
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation.trajectories import generate_trajectory, wrap_angle
from src.simulation.unicycle import UnicyclePlant
from src.control.controllers import (
    DiscretePIDTracker,
    PurePursuitTracker,
    DiscreteLQRTracker,
    compute_body_frame_errors,
)
from src.control.mpc import DiscreteLTVMPCTracker
from src.estimation.ekf import GNSSIMUEKF
from src.estimation.robust_ekf import RobustAdaptiveEKF
from src.sensors.gnss import GNSSMeasurement
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


CORRIDOR_HALF_WIDTH_M = 1.5  # 安全走廊半宽研究阈值 [m]


def run_fault_closed_loop_episode(
    controller_name: str,
    loc_pipeline: str,
    fault_mode: str,
    seed: int,
    ctrl_cfg: dict,
    sen_cfg: dict,
    ekf_cfg: dict,
    initial_lateral_offset_m: float = 0.0,
    duration_s: float = 40.0,
) -> dict:
    sim_hz = 100.0
    dt_sim = 0.01
    ctrl_stride = 2  # 50 Hz
    dt_ctrl = 0.02
    gnss_stride = 20  # 5 Hz
    wheel_stride = 2  # 50 Hz 轮速计

    ref = generate_trajectory("s_curve", duration_s=duration_s, rate_hz=sim_hz)
    n = len(ref.t)

    rng_gnss = np.random.default_rng(seed)
    rng_imu = np.random.default_rng(seed + 3000)
    rng_wheel = np.random.default_rng(seed + 6000)

    plant = UnicyclePlant(
        x0=float(ref.px[0]),
        y0=float(ref.py[0] + initial_lateral_offset_m),
        yaw0=float(ref.yaw[0]),
        v_min=float(ctrl_cfg["min_speed_mps"]),
        v_max=float(ctrl_cfg["max_speed_mps"]),
        w_max=float(ctrl_cfg["max_yaw_rate_radps"]),
    )

    # 配置故障参数
    gnss_delay_s = 0.1 if "compound" in fault_mode else 0.0
    outage_window = None
    if fault_mode == "outage_10s":
        outage_window = (15.0, 25.0)
    elif fault_mode == "compound":
        outage_window = (15.0, 23.0)

    outlier_times: set[int] = set()
    if fault_mode == "outlier_5x8m":
        # t = 15.0, 15.2, 15.4, 15.6, 15.8 s (5 连续帧)
        outlier_times = {1500 + 20 * k for k in range(5)}
    elif fault_mode == "compound":
        # 失锁恢复瞬间连续 3 帧多径跳变 t = 23.0, 23.2, 23.4 s
        outlier_times = {2300 + 20 * k for k in range(3)}

    # 初始化在线定位器（在闭环中使用滤波器自身估计的 px, py, yaw！）
    use_robust = loc_pipeline in ("huber_ekf", "huber_wheel_nhc_ekf")
    use_wheel = loc_pipeline == "huber_wheel_nhc_ekf"
    if use_robust:
        est = RobustAdaptiveEKF(
            accel_noise_std=ekf_cfg["accel_noise_std_mps2"],
            gyro_noise_std=ekf_cfg["gyro_noise_std_radps"],
            accel_bias_rw_std=ekf_cfg["accel_bias_rw_std"],
            gyro_bias_rw_std=ekf_cfg["gyro_bias_rw_std"],
            gnss_pos_std=ekf_cfg["gnss_pos_std_m"],
            init_pos_std=ekf_cfg["init_pos_std_m"],
            init_vel_std=ekf_cfg["init_vel_std_mps"],
            init_yaw_std=ekf_cfg["init_yaw_std_rad"],
            use_joseph_form=True,
            enable_gating=False,
            use_huber=True,
            huber_delta=2.5,
            use_adaptive_R=use_wheel,
            r_std_min=0.35,
            r_std_max=5.0,
            wheel_vel_std=0.08,
            nhc_lat_std=0.05,
        )
    else:
        est = GNSSIMUEKF(
            accel_noise_std=ekf_cfg["accel_noise_std_mps2"],
            gyro_noise_std=ekf_cfg["gyro_noise_std_radps"],
            accel_bias_rw_std=ekf_cfg["accel_bias_rw_std"],
            gyro_bias_rw_std=ekf_cfg["gyro_bias_rw_std"],
            gnss_pos_std=ekf_cfg["gnss_pos_std_m"],
            init_pos_std=ekf_cfg["init_pos_std_m"],
            init_vel_std=ekf_cfg["init_vel_std_mps"],
            init_yaw_std=ekf_cfg["init_yaw_std_rad"],
            use_joseph_form=True,
            enable_gating=(loc_pipeline == "fixed_gate_ekf"),
            gate_chi2=ekf_cfg.get("outlier_gate_chi2", 13.816),
        )
    est.initialize(0.0, (plant.x, plant.y), (float(ref.vx[0]), float(ref.vy[0])), plant.yaw)

    # 初始化控制器
    if controller_name == "pid":
        ctrl = DiscretePIDTracker(ctrl_cfg["pid"], ctrl_cfg["max_speed_mps"], ctrl_cfg["min_speed_mps"], ctrl_cfg["max_yaw_rate_radps"])
    elif controller_name == "pure_pursuit":
        ctrl = PurePursuitTracker(ctrl_cfg["pure_pursuit"], ctrl_cfg["max_speed_mps"], ctrl_cfg["min_speed_mps"], ctrl_cfg["max_yaw_rate_radps"])
    elif controller_name == "lqr":
        ctrl = DiscreteLQRTracker(ctrl_cfg["lqr"], dt=dt_ctrl)
    elif controller_name == "mpc":
        ctrl = DiscreteLTVMPCTracker(
            horizon=12, dt=dt_ctrl,
            v_min=ctrl_cfg["min_speed_mps"], v_max=ctrl_cfg["max_speed_mps"],
            w_max=ctrl_cfg["max_yaw_rate_radps"], corridor_limit_m=1.35,
        )
    else:
        raise ValueError(controller_name)

    imu_cfg = sen_cfg["imu"]
    gnss_std = float(sen_cfg["gnss"]["pos_noise_std_m"])
    # 故障闭环采用略显著的未标定初始零偏以体现 10s 失锁真实漂移挑战
    bax_true, bay_true = 0.08, -0.06
    bgz_true = 0.012

    gnss_queue: list[GNSSMeasurement] = []
    true_x, true_y, true_ey = np.zeros(n), np.zeros(n), np.zeros(n)
    loc_err, true_track_err = np.zeros(n), np.zeros(n)
    v_hist, w_hist = np.zeros(n), np.zeros(n)
    sat_hist = np.zeros(n, dtype=bool)
    ctrl_step_ms: list[float] = []

    v_cmd, w_cmd = float(np.hypot(ref.vx[0], ref.vy[0])), float(ref.wz[0])

    for i in range(n):
        t = float(ref.t[i])
        true_x[i], true_y[i] = plant.x, plant.y

        # 生成 GNSS 测量（先抽样随机噪声以保证跨方案配对一致）
        if i % gnss_stride == 0:
            nx = float(rng_gnss.normal(0.0, gnss_std))
            ny = float(rng_gnss.normal(0.0, gnss_std))
            in_outage = (outage_window is not None) and (outage_window[0] <= t < outage_window[1])
            if not in_outage:
                ox = 5.656854 if i in outlier_times else 0.0  # 8m @ 45deg
                oy = 5.656854 if i in outlier_times else 0.0
                gnss_queue.append(
                    GNSSMeasurement(seq_id=i, sample_time=t, arrival_time=t + gnss_delay_s, x=plant.x + nx + ox, y=plant.y + ny + oy, valid=True)
                )

        ax_m = plant.ax_body + bax_true + float(rng_imu.normal(0.0, imu_cfg["accel_noise_std_mps2"]))
        ay_m = plant.ay_body + bay_true + float(rng_imu.normal(0.0, imu_cfg["accel_noise_std_mps2"]))
        wz_m = plant.w_actual + bgz_true + float(rng_imu.normal(0.0, imu_cfg["gyro_noise_std_radps"]))
        v_wheel_m = plant.v_actual + float(rng_wheel.normal(0.0, 0.06))

        if i > 0:
            est.predict(np.array([ax_m, ay_m, wz_m]), dt_sim, record_history=(gnss_delay_s > 0.0 and not use_robust))
            if use_wheel and (i % wheel_stride == 0):
                est.update_wheel_nhc(v_wheel_m)

        ready = [m for m in gnss_queue if m.arrival_time <= t + 1e-12]
        if ready:
            gnss_queue = [m for m in gnss_queue if m.arrival_time > t + 1e-12]
            for m in ready:
                z = np.array([m.x, m.y], dtype=float)
                if use_robust:
                    est.update_robust(z)
                elif gnss_delay_s > 0.0:
                    est.update_with_delay_compensation(z, m.sample_time)
                else:
                    est.update(z)

        px_fb, py_fb, yaw_fb = float(est.x[0]), float(est.x[1]), float(est.x[4])
        loc_err[i] = float(np.hypot(px_fb - plant.x, py_fb - plant.y))
        _, ey_t, _ = compute_body_frame_errors(plant.x, plant.y, plant.yaw, float(ref.px[i]), float(ref.py[i]), float(ref.yaw[i]))
        true_ey[i] = ey_t
        true_track_err[i] = float(np.hypot(plant.x - ref.px[i], plant.y - ref.py[i]))

        if i % ctrl_stride == 0:
            tc0 = time.perf_counter()
            v_ref = float(np.hypot(ref.vx[i], ref.vy[i]))
            w_ref = float(ref.wz[i])
            if controller_name == "pure_pursuit":
                v_cmd, w_cmd, _ = ctrl.compute(px_fb, py_fb, yaw_fb, ref.t, ref.px, ref.py, ref.vx, ref.vy, i)
            elif controller_name == "mpc":
                v_cmd, w_cmd, _ = ctrl.compute(px_fb, py_fb, yaw_fb, ref.px, ref.py, ref.yaw, ref.vx, ref.vy, ref.wz, i, dt_ctrl)
            else:
                v_cmd, w_cmd, _ = ctrl.compute(px_fb, py_fb, yaw_fb, float(ref.px[i]), float(ref.py[i]), float(ref.yaw[i]), v_ref, w_ref, dt_ctrl)
            ctrl_step_ms.append((time.perf_counter() - tc0) * 1000.0)

        _, sat = plant.step(v_cmd, w_cmd, dt_sim)
        v_hist[i], w_hist[i], sat_hist[i] = plant.v_actual, plant.w_actual, sat

    sl = slice(int(5.0 * sim_hz), n) if initial_lateral_offset_m == 0.0 else slice(0, n)
    max_lat = float(np.max(np.abs(true_ey[sl])))
    dw_rate = np.abs(np.diff(w_hist)) / dt_sim

    return {
        "loc_rmse_m": float(np.sqrt(np.mean(loc_err[sl] ** 2))),
        "true_track_rmse_m": float(np.sqrt(np.mean(true_track_err[sl] ** 2))),
        "lat_rmse_m": float(np.sqrt(np.mean(true_ey[sl] ** 2))),
        "max_lat_err_m": max_lat,
        "corridor_violated": bool(max_lat > CORRIDOR_HALF_WIDTH_M),
        "corridor_violation_time_ratio": float(np.mean(np.abs(true_ey[sl]) > CORRIDOR_HALF_WIDTH_M)),
        "mean_dw_rate": float(np.mean(dw_rate[sl.start :])),
        "saturation_ratio": float(np.mean(sat_hist[sl])),
        "ctrl_mean_step_ms": float(np.mean(ctrl_step_ms)),
        "ctrl_p95_step_ms": float(np.percentile(ctrl_step_ms, 95)),
        "trace": {"t": ref.t, "ref_x": ref.px, "ref_y": ref.py, "x": true_x, "y": true_y, "ey": true_ey},
    }


def run_e12() -> dict:
    setup_matplotlib_style()
    ctrl_cfg = load_yaml("configs/controller.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E12")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E12")

    seeds = list(range(200, 210))  # 10 个全新独立闭环测试种子

    # 实验组 A: 固定 LTV-MPC (50Hz)，4 故障工况 × 4 定位链路
    faults = ["normal", "outage_10s", "outlier_5x8m", "compound"]
    pipelines = ["ungated_ekf", "fixed_gate_ekf", "huber_ekf", "huber_wheel_nhc_ekf"]
    ga_rows = []
    compound_traces = {}

    for fm in faults:
        for lp in pipelines:
            for s in seeds:
                r = run_fault_closed_loop_episode("mpc", lp, fm, s, ctrl_cfg, sen_cfg, ekf_cfg)
                tr = r.pop("trace")
                r.update({"fault_mode": fm, "loc_pipeline": lp, "seed": s})
                ga_rows.append(r)
                if fm == "compound" and s == 200:
                    compound_traces[lp] = tr

    df_ga_raw = pd.DataFrame(ga_rows)
    df_ga_raw.to_csv(out_dir / "e12_groupA_per_seed.csv", index=False, encoding="utf-8-sig")
    df_ga = df_ga_raw.groupby(["fault_mode", "loc_pipeline"], sort=False).agg(
        loc_rmse_m=("loc_rmse_m", "mean"),
        true_track_rmse_m=("true_track_rmse_m", "mean"),
        max_lat_err_m=("max_lat_err_m", "mean"),
        corridor_violation_rate=("corridor_violated", "mean"),
        mean_dw_rate=("mean_dw_rate", "mean"),
    ).reset_index()
    df_ga.to_csv(out_dir / "e12_groupA_summary.csv", index=False, encoding="utf-8-sig")

    # 实验组 B: 固定 huber_wheel_nhc_ekf，初始横向偏移 1.0m + outage_10s，对比 4 种控制器
    controllers = ["pid", "pure_pursuit", "lqr", "mpc"]
    gb_rows = []
    ctrl_traces = {}
    for cname in controllers:
        for s in seeds:
            r = run_fault_closed_loop_episode(
                cname, "huber_wheel_nhc_ekf", "outage_10s", s, ctrl_cfg, sen_cfg, ekf_cfg, initial_lateral_offset_m=1.0
            )
            tr = r.pop("trace")
            r.update({"controller": cname, "seed": s})
            gb_rows.append(r)
            if s == 200:
                ctrl_traces[cname] = tr

    df_gb_raw = pd.DataFrame(gb_rows)
    df_gb_raw.to_csv(out_dir / "e12_groupB_per_seed.csv", index=False, encoding="utf-8-sig")
    df_gb = df_gb_raw.groupby("controller", sort=False).agg(
        true_track_rmse_m=("true_track_rmse_m", "mean"),
        lat_rmse_m=("lat_rmse_m", "mean"),
        max_lat_err_m=("max_lat_err_m", "mean"),
        corridor_violation_time_ratio=("corridor_violation_time_ratio", "mean"),
        mean_dw_rate=("mean_dw_rate", "mean"),
        saturation_ratio=("saturation_ratio", "mean"),
        ctrl_mean_step_ms=("ctrl_mean_step_ms", "mean"),
        ctrl_p95_step_ms=("ctrl_p95_step_ms", "mean"),
    ).reset_index()
    df_gb.to_csv(out_dir / "e12_groupB_controllers.csv", index=False, encoding="utf-8-sig")

    # 绘图：左图 复合故障下 4 种定位链路闭环横向误差；右图 4 种控制器在大初始偏移+10s失锁下对比
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for lp, lbl, ls in [
        ("ungated_ekf", "无门限 EKF", ":"),
        ("fixed_gate_ekf", "卡方门限 EKF (无轮速)", "--"),
        ("huber_ekf", "Huber EKF (无轮速)", "-."),
        ("huber_wheel_nhc_ekf", "Huber+自适应R+轮速NHC", "-"),
    ]:
        tr = compound_traces[lp]
        axes[0].plot(tr["t"], tr["ey"], ls, lw=1.3, label=lbl)
    axes[0].axvspan(15.0, 23.0, color="red", alpha=0.10, label="8s失锁+恢复野值")
    axes[0].axhline(CORRIDOR_HALF_WIDTH_M, color="crimson", ls="--", lw=1.0, label="安全走廊 ±1.5m")
    axes[0].axhline(-CORRIDOR_HALF_WIDTH_M, color="crimson", ls="--", lw=1.0)
    axes[0].set_xlabel("时间 t [s]")
    axes[0].set_ylabel("真实横向误差 ey [m]")
    axes[0].set_title("E12 G-A: 复合故障下不同定位链路的真闭环横向偏差 (MPC)")
    axes[0].legend(fontsize=7.5, loc="best")

    for cname, lbl, ls in [
        ("pid", "离散 PID", ":"),
        ("pure_pursuit", "Pure Pursuit", "-."),
        ("lqr", "离散 LQR", "--"),
        ("mpc", "离散 LTV-MPC (预瞄+走廊约束)", "-"),
    ]:
        tr = ctrl_traces[cname]
        axes[1].plot(tr["t"], tr["ey"], ls, lw=1.35, label=lbl)
    axes[1].axvspan(15.0, 25.0, color="red", alpha=0.10, label="10s GPS 失锁")
    axes[1].axhline(CORRIDOR_HALF_WIDTH_M, color="crimson", ls="--", lw=1.0)
    axes[1].axhline(-CORRIDOR_HALF_WIDTH_M, color="crimson", ls="--", lw=1.0)
    axes[1].set_xlabel("时间 t [s]")
    axes[1].set_ylabel("真实横向误差 ey [m]")
    axes[1].set_title("E12 G-B: 1.0m 初始偏差 + 10s 失锁下四类控制器对比")
    axes[1].legend(fontsize=7.8, loc="best")
    fig.tight_layout()
    fig.savefig(rep_dir / "e12_fault_closedloop_mpc.png")
    plt.close(fig)

    result = {
        "stage": "E12",
        "corridor_half_width_m": CORRIDOR_HALF_WIDTH_M,
        "groupA_summary": df_ga.to_dict(orient="records"),
        "groupB_controllers": df_gb.to_dict(orient="records"),
    }
    with open(out_dir / "e12_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=== E12 Group A: 故障工况定位链路闭环对比 (LTV-MPC 50Hz, 10 seeds) ===")
    print(df_ga.to_string(index=False))
    print("=== E12 Group B: 四种控制器闭环对比 (1.0m偏移 + 10s失锁, 10 seeds) ===")
    print(df_gb.to_string(index=False))
    return result


if __name__ == "__main__":
    run_e12()
