"""E06: 离散控制器设计与真闭环仿真验证实验。

核心原则：
- 每个控制器独立推动自己的 Unicycle 仿真对象，禁止使用同一条历史轨迹替代闭环！
- 分别统计：定位估计误差、真实轨迹跟踪误差、控制器内部反馈误差。
- 第一组对比中，四组反馈（true_pos / gnss_only / cv_kf / ekf）使用完全相同的航向观测源以确保公平。

四组实验矩阵（每组取多个固定随机种子均值）：
1. 固定控制器 (LQR, 50Hz)，改变定位反馈方式 (true_pos, gnss_only, cv_kf, ekf)
2. 固定定位算法 (EKF, 50Hz)，改变控制器结构 (pid, pure_pursuit, lqr)
3. 固定定位算法 (EKF) 与控制器 (LQR)，改变控制频率 (20Hz, 50Hz, 100Hz)
4. 固定控制器 (LQR, 50Hz)，改变 GNSS 延迟 (0, 50, 100, 200 ms)，对比忽略延迟 vs 回滚重放补偿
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
from src.estimation.cv_kf import ConstantVelocityKF
from src.estimation.ekf import GNSSIMUEKF
from src.sensors.gnss import GNSSMeasurement
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def run_closed_loop_episode(
    controller_name: str,
    feedback_mode: str,
    control_rate_hz: float,
    gnss_delay_s: float,
    seed: int,
    ctrl_cfg: dict,
    sen_cfg: dict,
    kf_cfg: dict,
    ekf_cfg: dict,
    delay_mode: str = "compensate",
    traj_name: str = "s_curve",
    initial_lateral_offset_m: float = 0.0,
    duration_s: float = 40.0,
) -> dict:
    """运行单次完整的在线闭环仿真（传感器→滤波器→控制器→被控对象）。"""
    t0_wall = time.perf_counter()
    sim_hz = float(ctrl_cfg["sim_rate_hz"])
    dt_sim = 1.0 / sim_hz
    ctrl_stride = max(1, int(round(sim_hz / control_rate_hz)))
    dt_ctrl = ctrl_stride * dt_sim
    gnss_stride = int(round(sim_hz / float(sen_cfg["gnss"]["rate_hz"])))

    ref = generate_trajectory(traj_name, duration_s=duration_s, rate_hz=sim_hz)
    n = len(ref.t)

    # 独立随机流（配对公平）
    rng_gnss = np.random.default_rng(seed)
    rng_imu = np.random.default_rng(seed + 2000)
    rng_yaw = np.random.default_rng(seed + 4000)

    # 初始化机器人被控对象
    plant = UnicyclePlant(
        x0=float(ref.px[0]),
        y0=float(ref.py[0] + initial_lateral_offset_m),
        yaw0=float(ref.yaw[0]),
        v_min=float(ctrl_cfg["min_speed_mps"]),
        v_max=float(ctrl_cfg["max_speed_mps"]),
        w_max=float(ctrl_cfg["max_yaw_rate_radps"]),
    )

    # 初始化在线滤波器
    kf = ConstantVelocityKF(
        accel_process_std=kf_cfg["accel_process_std_mps2"],
        gnss_pos_std=kf_cfg["gnss_pos_std_m"],
        init_pos_std=kf_cfg["init_pos_std_m"],
        init_vel_std=kf_cfg["init_vel_std_mps"],
        use_joseph_form=True,
    )
    kf.initialize(plant.x, plant.y, float(ref.vx[0]), float(ref.vy[0]))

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
    )
    ekf.initialize(0.0, (plant.x, plant.y), (float(ref.vx[0]), float(ref.vy[0])), plant.yaw)

    # 初始化控制器
    if controller_name == "pid":
        ctrl = DiscretePIDTracker(ctrl_cfg["pid"], ctrl_cfg["max_speed_mps"], ctrl_cfg["min_speed_mps"], ctrl_cfg["max_yaw_rate_radps"])
    elif controller_name == "pure_pursuit":
        ctrl = PurePursuitTracker(ctrl_cfg["pure_pursuit"], ctrl_cfg["max_speed_mps"], ctrl_cfg["min_speed_mps"], ctrl_cfg["max_yaw_rate_radps"])
    elif controller_name == "lqr":
        ctrl = DiscreteLQRTracker(ctrl_cfg["lqr"], dt=dt_ctrl)
    else:
        raise ValueError(f"未知控制器: {controller_name}")

    gnss_std = float(sen_cfg["gnss"]["pos_noise_std_m"])
    imu_cfg = sen_cfg["imu"]
    yaw_std = float(ctrl_cfg["yaw_sensor_noise_std_rad"])
    bax_true, bay_true = float(imu_cfg["accel_bias_mps2"][0]), float(imu_cfg["accel_bias_mps2"][1])
    bgz_true = float(imu_cfg["gyro_bias_radps"])

    gnss_queue: list[GNSSMeasurement] = []
    latest_gnss_pos = np.array([plant.x, plant.y], dtype=float)

    true_x = np.zeros(n)
    true_y = np.zeros(n)
    true_yaw = np.zeros(n)
    est_x = np.zeros(n)
    est_y = np.zeros(n)
    loc_err = np.zeros(n)
    true_track_err = np.zeros(n)
    true_ey = np.zeros(n)
    true_eyaw = np.zeros(n)
    fb_track_err = np.zeros(n)
    v_hist = np.zeros(n)
    w_hist = np.zeros(n)
    sat_hist = np.zeros(n, dtype=bool)

    v_cmd, w_cmd = float(ref.vx[0]), float(ref.wz[0])

    for i in range(n):
        t = float(ref.t[i])
        true_x[i], true_y[i], true_yaw[i] = plant.x, plant.y, plant.yaw

        # 公平航向观测源（四组反馈方式共用完全相同的含噪航向）
        yaw_fb = float(wrap_angle(plant.yaw + rng_yaw.normal(0.0, yaw_std)))

        # 生成当前时刻 GNSS 测量并放入延迟队列
        if i % gnss_stride == 0:
            gx = plant.x + float(rng_gnss.normal(0.0, gnss_std))
            gy = plant.y + float(rng_gnss.normal(0.0, gnss_std))
            gnss_queue.append(
                GNSSMeasurement(seq_id=i, sample_time=t, arrival_time=t + gnss_delay_s, x=gx, y=gy, valid=True)
            )

        # 生成 IMU 测量（用于 KF/EKF 预测）
        ax_m = plant.ax_body + bax_true + float(rng_imu.normal(0.0, imu_cfg["accel_noise_std_mps2"]))
        ay_m = plant.ay_body + bay_true + float(rng_imu.normal(0.0, imu_cfg["accel_noise_std_mps2"]))
        wz_m = plant.w_actual + bgz_true + float(rng_imu.normal(0.0, imu_cfg["gyro_noise_std_radps"]))

        if i > 0:
            kf.predict(dt_sim)
            ekf.predict(np.array([ax_m, ay_m, wz_m]), dt_sim, record_history=(delay_mode == "compensate"))

        # 处理所有已到达的 GNSS 帧
        ready = [m for m in gnss_queue if m.arrival_time <= t + 1e-12]
        if ready:
            gnss_queue = [m for m in gnss_queue if m.arrival_time > t + 1e-12]
            for m in ready:
                latest_gnss_pos = np.array([m.x, m.y], dtype=float)
                kf.update(latest_gnss_pos)
                if delay_mode == "compensate" and (m.arrival_time - m.sample_time) > 1e-9:
                    ekf.update_with_delay_compensation(latest_gnss_pos, m.sample_time)
                else:
                    ekf.update(latest_gnss_pos)

        # 根据 feedback_mode 选择控制器输入的位置估计
        if feedback_mode == "true_pos":
            px_fb, py_fb = plant.x, plant.y
        elif feedback_mode == "gnss_only":
            px_fb, py_fb = float(latest_gnss_pos[0]), float(latest_gnss_pos[1])
        elif feedback_mode == "cv_kf":
            px_fb, py_fb = float(kf.x[0]), float(kf.x[1])
        elif feedback_mode == "ekf":
            px_fb, py_fb = float(ekf.x[0]), float(ekf.x[1])
        else:
            raise ValueError(f"未知反馈模式: {feedback_mode}")

        est_x[i], est_y[i] = px_fb, py_fb
        loc_err[i] = float(np.hypot(px_fb - plant.x, py_fb - plant.y))

        # 计算真实跟踪误差与控制器内部反馈误差（严格分开）
        _, ey_t, eyaw_t = compute_body_frame_errors(plant.x, plant.y, plant.yaw, float(ref.px[i]), float(ref.py[i]), float(ref.yaw[i]))
        true_track_err[i] = float(np.hypot(plant.x - ref.px[i], plant.y - ref.py[i]))
        true_ey[i] = ey_t
        true_eyaw[i] = eyaw_t
        fb_track_err[i] = float(np.hypot(px_fb - ref.px[i], py_fb - ref.py[i]))

        # 按控制频率更新控制量（其余仿真步零阶保持）
        if i % ctrl_stride == 0:
            v_ref = float(np.hypot(ref.vx[i], ref.vy[i]))
            w_ref = float(ref.wz[i])
            if controller_name == "pure_pursuit":
                v_cmd, w_cmd, _ = ctrl.compute(px_fb, py_fb, yaw_fb, ref.t, ref.px, ref.py, ref.vx, ref.vy, i)
            else:
                v_cmd, w_cmd, _ = ctrl.compute(px_fb, py_fb, yaw_fb, float(ref.px[i]), float(ref.py[i]), float(ref.yaw[i]), v_ref, w_ref, dt_ctrl)

        _, sat = plant.step(v_cmd, w_cmd, dt_sim)
        v_hist[i] = plant.v_actual
        w_hist[i] = plant.w_actual
        sat_hist[i] = sat

    # 统一评分区间 [5, duration)（有初始横向偏移时从 0 开始评价响应时间与超调）
    eval_sl = slice(int(5.0 * sim_hz), n) if initial_lateral_offset_m == 0.0 else slice(0, n)
    dv_rate = np.abs(np.diff(v_hist)) / dt_sim
    dw_rate = np.abs(np.diff(w_hist)) / dt_sim

    max_lat = float(np.max(np.abs(true_ey[eval_sl])))
    completed = bool(max_lat < 2.0 and np.all(np.isfinite(true_track_err)))

    # 响应时间与超调量（仅在有初始偏移时物理意义明确，其他工况为 NaN）
    settling_time = float("nan")
    overshoot_m = float("nan")
    if abs(initial_lateral_offset_m) > 1e-6:
        band = 0.05 * abs(initial_lateral_offset_m) + 0.05
        outside = np.where(np.abs(true_ey) > band)[0]
        if len(outside) > 0 and outside[-1] < n - 1:
            settling_time = float(ref.t[outside[-1] + 1])
        sign0 = np.sign(true_ey[0])
        opp = true_ey * (-sign0)
        overshoot_m = float(max(0.0, np.max(opp)))

    return {
        "loc_rmse_m": float(np.sqrt(np.mean(loc_err[eval_sl] ** 2))),
        "true_track_rmse_m": float(np.sqrt(np.mean(true_track_err[eval_sl] ** 2))),
        "fb_track_rmse_m": float(np.sqrt(np.mean(fb_track_err[eval_sl] ** 2))),
        "lat_rmse_m": float(np.sqrt(np.mean(true_ey[eval_sl] ** 2))),
        "max_lat_err_m": max_lat,
        "yaw_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(true_eyaw[eval_sl] ** 2)))),
        "mean_dv_rate": float(np.mean(dv_rate[eval_sl.start :])),
        "mean_dw_rate": float(np.mean(dw_rate[eval_sl.start :])),
        "saturation_ratio": float(np.mean(sat_hist[eval_sl])),
        "completed": completed,
        "settling_time_s": settling_time,
        "overshoot_m": overshoot_m,
        "runtime_ms": (time.perf_counter() - t0_wall) * 1000.0,
        "trace": {
            "t": ref.t, "ref_x": ref.px, "ref_y": ref.py,
            "true_x": true_x, "true_y": true_y, "true_ey": true_ey,
            "est_x": est_x, "est_y": est_y, "w": w_hist,
        },
    }


def run_e06() -> dict:
    setup_matplotlib_style()
    ctrl_cfg = load_yaml("configs/controller.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")
    kf_cfg = load_yaml("configs/kalman.yaml")["cv_kf"]
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E06")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E06")

    seeds = [0, 1, 2, 3, 4]  # 5 个独立配对种子

    def summarize(rows: list[dict], group_key: str) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        return df.groupby(group_key, sort=False).agg(
            loc_rmse_m=("loc_rmse_m", "mean"),
            true_track_rmse_m=("true_track_rmse_m", "mean"),
            fb_track_rmse_m=("fb_track_rmse_m", "mean"),
            lat_rmse_m=("lat_rmse_m", "mean"),
            max_lat_err_m=("max_lat_err_m", "mean"),
            yaw_rmse_deg=("yaw_rmse_deg", "mean"),
            mean_dw_rate=("mean_dw_rate", "mean"),
            saturation_ratio=("saturation_ratio", "mean"),
            completion_rate=("completed", "mean"),
            runtime_ms=("runtime_ms", "mean"),
        ).reset_index()

    # 第一组：固定 LQR (50Hz)，改变定位反馈方式
    g1_rows = []
    g1_traces = {}
    for fb in ["true_pos", "gnss_only", "cv_kf", "ekf"]:
        for s in seeds:
            r = run_closed_loop_episode("lqr", fb, 50.0, 0.0, s, ctrl_cfg, sen_cfg, kf_cfg, ekf_cfg)
            tr = r.pop("trace")
            r["feedback_mode"] = fb
            r["seed"] = s
            g1_rows.append(r)
            if s == 0:
                g1_traces[fb] = tr
    df_g1 = summarize(g1_rows, "feedback_mode")
    df_g1.to_csv(out_dir / "e06_group1_feedback.csv", index=False, encoding="utf-8-sig")

    # 第二组：固定 EKF (50Hz)，改变控制器结构（含初始横向偏移 1.0m 测响应时间与超调）
    g2_rows = []
    g2_step_rows = []
    for cname in ["pid", "pure_pursuit", "lqr"]:
        for s in seeds:
            r = run_closed_loop_episode(cname, "ekf", 50.0, 0.0, s, ctrl_cfg, sen_cfg, kf_cfg, ekf_cfg)
            r.pop("trace")
            r["controller"] = cname
            r["seed"] = s
            g2_rows.append(r)
        r_step = run_closed_loop_episode(cname, "ekf", 50.0, 0.0, 0, ctrl_cfg, sen_cfg, kf_cfg, ekf_cfg, traj_name="const_velocity", initial_lateral_offset_m=1.0, duration_s=20.0)
        r_step.pop("trace")
        g2_step_rows.append({"controller": cname, "settling_time_s": r_step["settling_time_s"], "overshoot_m": r_step["overshoot_m"], "true_track_rmse_m": r_step["true_track_rmse_m"]})
    df_g2 = summarize(g2_rows, "controller")
    df_g2.to_csv(out_dir / "e06_group2_controller.csv", index=False, encoding="utf-8-sig")
    df_g2_step = pd.DataFrame(g2_step_rows)
    df_g2_step.to_csv(out_dir / "e06_group2_step_response.csv", index=False, encoding="utf-8-sig")

    # 第三组：固定 EKF + LQR，改变控制频率 (20Hz / 50Hz / 100Hz)
    g3_rows = []
    for hz in [20.0, 50.0, 100.0]:
        for s in seeds:
            r = run_closed_loop_episode("lqr", "ekf", hz, 0.0, s, ctrl_cfg, sen_cfg, kf_cfg, ekf_cfg)
            r.pop("trace")
            r["control_rate_hz"] = hz
            r["seed"] = s
            g3_rows.append(r)
    df_g3 = summarize(g3_rows, "control_rate_hz")
    df_g3.to_csv(out_dir / "e06_group3_control_rate.csv", index=False, encoding="utf-8-sig")

    # 第四组：固定 LQR (50Hz) + EKF，改变定位延迟 (0 / 50 / 100 / 200 ms) 并对比 ignore vs compensate
    g4_rows = []
    for dmode in ["ignore", "compensate"]:
        for d_ms in [0, 50, 100, 200]:
            for s in seeds:
                r = run_closed_loop_episode("lqr", "ekf", 50.0, d_ms / 1000.0, s, ctrl_cfg, sen_cfg, kf_cfg, ekf_cfg, delay_mode=dmode)
                r.pop("trace")
                r["delay_label"] = f"{dmode}_{d_ms}ms"
                r["delay_mode"] = dmode
                r["delay_ms"] = d_ms
                r["seed"] = s
                g4_rows.append(r)
    df_g4_raw = pd.DataFrame(g4_rows)
    df_g4 = df_g4_raw.groupby(["delay_mode", "delay_ms"], sort=False).agg(
        loc_rmse_m=("loc_rmse_m", "mean"),
        true_track_rmse_m=("true_track_rmse_m", "mean"),
        lat_rmse_m=("lat_rmse_m", "mean"),
        max_lat_err_m=("max_lat_err_m", "mean"),
        mean_dw_rate=("mean_dw_rate", "mean"),
        completion_rate=("completed", "mean"),
    ).reset_index()
    df_g4.to_csv(out_dir / "e06_group4_delay.csv", index=False, encoding="utf-8-sig")

    # 绘图 1: 第一组闭环轨迹与真实横向误差对比
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    tr_ref = g1_traces["true_pos"]
    axes[0].plot(tr_ref["ref_x"], tr_ref["ref_y"], "k--", lw=1.6, label="参考轨迹")
    for fb, lbl in [("true_pos", "真值反馈"), ("gnss_only", "GNSS直接反馈"), ("cv_kf", "CV-KF反馈"), ("ekf", "EKF反馈")]:
        t = g1_traces[fb]
        axes[0].plot(t["true_x"], t["true_y"], lw=1.2, label=lbl)
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("E06 第一组：不同定位反馈下的真实闭环轨迹 (seed=0)")
    axes[0].legend(fontsize=8)

    for fb, lbl in [("true_pos", "真值反馈"), ("gnss_only", "GNSS直接反馈"), ("cv_kf", "CV-KF反馈"), ("ekf", "EKF反馈")]:
        t = g1_traces[fb]
        axes[1].plot(t["t"], t["true_ey"], lw=1.1, label=lbl)
    axes[1].set_xlabel("时间 t [s]")
    axes[1].set_ylabel("真实横向误差 ey [m]")
    axes[1].set_title("E06 真实闭环横向跟踪误差 (seed=0)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rep_dir / "e06_group1_feedback_closedloop.png")
    plt.close(fig)

    # 绘图 2: 四组柱状/折线汇总
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    # G1: loc error vs true tracking error vs internal feedback error
    x = np.arange(len(df_g1))
    w = 0.25
    axes[0, 0].bar(x - w, df_g1["loc_rmse_m"], w, label="定位误差")
    axes[0, 0].bar(x, df_g1["true_track_rmse_m"], w, label="真实跟踪误差")
    axes[0, 0].bar(x + w, df_g1["fb_track_rmse_m"], w, label="控制器内部误差")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(df_g1["feedback_mode"])
    axes[0, 0].set_ylabel("RMSE [m]")
    axes[0, 0].set_title("G1: 定位反馈方式对比 (LQR 50Hz)")
    axes[0, 0].legend(fontsize=7.5)

    # G2: controller comparison
    axes[0, 1].bar(df_g2["controller"], df_g2["true_track_rmse_m"], color=["#4C72B0", "#DD8452", "#55A868"])
    axes[0, 1].set_ylabel("真实跟踪 RMSE [m]")
    axes[0, 1].set_title("G2: 控制器结构对比 (EKF 50Hz)")

    # G3: control rate
    axes[1, 0].plot(df_g3["control_rate_hz"], df_g3["true_track_rmse_m"], "o-", label="真实跟踪 RMSE")
    axes[1, 0].set_xlabel("控制频率 [Hz]")
    axes[1, 0].set_ylabel("真实跟踪 RMSE [m]")
    axes[1, 0].set_title("G3: 控制频率对闭环跟踪误差的影响")

    # G4: delay ignore vs compensate
    for dmode, lbl in [("ignore", "忽略延迟"), ("compensate", "历史回滚重放补偿")]:
        sub = df_g4[df_g4["delay_mode"] == dmode]
        axes[1, 1].plot(sub["delay_ms"], sub["true_track_rmse_m"], "o-", label=lbl)
    axes[1, 1].set_xlabel("GNSS 延迟 [ms]")
    axes[1, 1].set_ylabel("真实跟踪 RMSE [m]")
    axes[1, 1].set_title("G4: 定位延迟对闭环跟踪误差的影响")
    axes[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rep_dir / "e06_summary_4groups.png")
    plt.close(fig)

    result = {
        "stage": "E06",
        "group1_feedback": df_g1.to_dict(orient="records"),
        "group2_controller": df_g2.to_dict(orient="records"),
        "group2_step_response": g2_step_rows,
        "group3_control_rate": df_g3.to_dict(orient="records"),
        "group4_delay": df_g4.to_dict(orient="records"),
    }
    with open(out_dir / "e06_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=== E06 G1: 定位反馈方式对比 (LQR 50Hz) ===")
    print(df_g1[["feedback_mode", "loc_rmse_m", "true_track_rmse_m", "fb_track_rmse_m", "max_lat_err_m", "mean_dw_rate"]].to_string(index=False))
    print("=== E06 G2: 控制器结构对比 (EKF 50Hz) ===")
    print(df_g2[["controller", "true_track_rmse_m", "lat_rmse_m", "max_lat_err_m", "mean_dw_rate", "completion_rate"]].to_string(index=False))
    print("=== E06 G2 阶跃响应 (初始横向偏移 1.0m) ===")
    print(df_g2_step.to_string(index=False))
    print("=== E06 G3: 控制频率对比 (EKF + LQR) ===")
    print(df_g3[["control_rate_hz", "true_track_rmse_m", "max_lat_err_m", "mean_dw_rate"]].to_string(index=False))
    print("=== E06 G4: 延迟对闭环影响 ===")
    print(df_g4.to_string(index=False))
    return result


if __name__ == "__main__":
    run_e06()
