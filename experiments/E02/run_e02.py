"""E02: IMU传感器误差建模与纯惯性导航漂移分析实验。

内容：
1. 6种运动场景：静止、匀速直线、匀加速直线、圆周、S形、启停
2. 三组噪声/偏置条件对比：理想无噪声、仅白噪声（无零偏）、白噪声+固定零偏+随机游走
3. 零偏敏感性分析（陀螺仪零偏、加速度计零偏）
4. 采样频率敏感性分析（100Hz / 50Hz / 20Hz / 10Hz）
5. 生成轨迹对比图、误差曲线、噪声分布图和漂移增长曲线
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation.trajectories import generate_trajectory, wrap_angle
from src.sensors.imu import generate_imu_stream, strapdown_ins_integrate
from src.evaluation.metrics import compute_position_errors, compute_rmse, compute_yaw_rmse
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def run_e02() -> dict:
    setup_matplotlib_style()
    sim_cfg = load_yaml("configs/simulation.yaml")
    sen_cfg = load_yaml("configs/sensor.yaml")

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E02")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E02")

    duration = float(sim_cfg["simulation"]["duration_s"])
    rate_hz = float(sim_cfg["simulation"]["truth_rate_hz"])
    imu_cfg = sen_cfg["imu"]

    scenarios = ["stationary", "const_velocity", "const_accel", "circle", "s_curve", "stop_and_go"]
    modes = {
        "ideal_noiseless": dict(accel_noise_std=0.0, gyro_noise_std=0.0, accel_bias=(0.0, 0.0), gyro_bias=0.0, enable_bias_rw=False),
        "white_noise_only": dict(
            accel_noise_std=imu_cfg["accel_noise_std_mps2"],
            gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
            accel_bias=(0.0, 0.0),
            gyro_bias=0.0,
            enable_bias_rw=False,
        ),
        "noisy_with_bias_rw": dict(
            accel_noise_std=imu_cfg["accel_noise_std_mps2"],
            gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
            accel_bias=tuple(imu_cfg["accel_bias_mps2"]),
            gyro_bias=imu_cfg["gyro_bias_radps"],
            accel_bias_rw_std=imu_cfg["accel_bias_rw_std"],
            gyro_bias_rw_std=imu_cfg["gyro_bias_rw_std"],
            enable_bias_rw=True,
        ),
    }

    rows = []
    s_curve_traces = {}
    sample_imu_for_hist = None

    for sc in scenarios:
        traj = generate_trajectory(sc, duration_s=duration, rate_hz=rate_hz)
        for mode_name, kw in modes.items():
            imu = generate_imu_stream(traj, seed=0, **kw)
            ins = strapdown_ins_integrate(
                imu,
                p0=(float(traj.px[0]), float(traj.py[0])),
                v0=(float(traj.vx[0]), float(traj.vy[0])),
                yaw0=float(traj.yaw[0]),
            )
            pos_err = compute_position_errors(ins["px"], ins["py"], traj.px, traj.py)
            vel_err = compute_position_errors(ins["vx"], ins["vy"], traj.vx, traj.vy)
            yaw_err = np.abs(wrap_angle(ins["yaw"] - traj.yaw))

            rows.append({
                "scenario": sc,
                "mode": mode_name,
                "pos_rmse_m": compute_rmse(pos_err),
                "pos_final_err_m": float(pos_err[-1]),
                "vel_rmse_mps": compute_rmse(vel_err),
                "vel_final_err_mps": float(vel_err[-1]),
                "yaw_rmse_deg": float(np.rad2deg(compute_yaw_rmse(ins["yaw"], traj.yaw))),
                "yaw_final_err_deg": float(np.rad2deg(yaw_err[-1])),
            })

            if sc == "s_curve":
                s_curve_traces[mode_name] = {
                    "t": traj.t, "true_px": traj.px, "true_py": traj.py,
                    "px": ins["px"], "py": ins["py"],
                    "pos_err": pos_err, "vel_err": vel_err, "yaw_err_deg": np.rad2deg(yaw_err),
                }
                if mode_name == "noisy_with_bias_rw":
                    sample_imu_for_hist = (imu, traj)

    df_modes = pd.DataFrame(rows)
    df_modes.to_csv(out_dir / "e02_scenarios_modes.csv", index=False, encoding="utf-8-sig")

    # 敏感性分析 1: 陀螺仪零偏与加速度计零偏对 S形 60s 位置漂移的影响
    traj_s = generate_trajectory("s_curve", duration_s=duration, rate_hz=rate_hz)
    bias_rows = []
    for bgz in [0.0, 0.001, 0.003, 0.006, 0.01]:
        imu = generate_imu_stream(
            traj_s, seed=0,
            accel_noise_std=imu_cfg["accel_noise_std_mps2"],
            gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
            accel_bias=(0.02, 0.02), gyro_bias=bgz, enable_bias_rw=False,
        )
        ins = strapdown_ins_integrate(imu, (traj_s.px[0], traj_s.py[0]), (traj_s.vx[0], traj_s.vy[0]), traj_s.yaw[0])
        perr = compute_position_errors(ins["px"], ins["py"], traj_s.px, traj_s.py)
        bias_rows.append({"sweep": "gyro_bias", "value": bgz, "pos_rmse_m": compute_rmse(perr), "pos_final_err_m": float(perr[-1]), "yaw_final_err_deg": float(np.rad2deg(abs(wrap_angle(ins["yaw"][-1] - traj_s.yaw[-1]))))})

    for ba in [0.0, 0.01, 0.02, 0.05, 0.1]:
        imu = generate_imu_stream(
            traj_s, seed=0,
            accel_noise_std=imu_cfg["accel_noise_std_mps2"],
            gyro_noise_std=imu_cfg["gyro_noise_std_radps"],
            accel_bias=(ba, ba), gyro_bias=0.003, enable_bias_rw=False,
        )
        ins = strapdown_ins_integrate(imu, (traj_s.px[0], traj_s.py[0]), (traj_s.vx[0], traj_s.vy[0]), traj_s.yaw[0])
        perr = compute_position_errors(ins["px"], ins["py"], traj_s.px, traj_s.py)
        bias_rows.append({"sweep": "accel_bias", "value": ba, "pos_rmse_m": compute_rmse(perr), "pos_final_err_m": float(perr[-1]), "yaw_final_err_deg": float(np.rad2deg(abs(wrap_angle(ins["yaw"][-1] - traj_s.yaw[-1]))))})

    df_bias = pd.DataFrame(bias_rows)
    df_bias.to_csv(out_dir / "e02_bias_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 敏感性分析 2: 采样频率对圆周运动纯惯导误差的影响
    traj_c = generate_trajectory("circle", duration_s=duration, rate_hz=rate_hz)
    rate_rows = []
    for stride in [1, 2, 5, 10]:
        hz = rate_hz / stride
        imu = generate_imu_stream(
            traj_c, seed=0,
            accel_noise_std=0.0, gyro_noise_std=0.0,
            accel_bias=(0.0, 0.0), gyro_bias=0.0, enable_bias_rw=False,
            rate_stride=stride,
        )
        ins = strapdown_ins_integrate(imu, (traj_c.px[0], traj_c.py[0]), (traj_c.vx[0], traj_c.vy[0]), traj_c.yaw[0])
        perr = compute_position_errors(ins["px"], ins["py"], traj_c.px[::stride], traj_c.py[::stride])
        rate_rows.append({"rate_hz": hz, "stride": stride, "pos_rmse_m": compute_rmse(perr), "pos_final_err_m": float(perr[-1])})
    df_rate = pd.DataFrame(rate_rows)
    df_rate.to_csv(out_dir / "e02_rate_sensitivity_circle.csv", index=False, encoding="utf-8-sig")

    # 绘图 1: S形轨迹纯IMU积分对比
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(traj_s.px, traj_s.py, "k-", lw=2.0, label="真值轨迹")
    for label, key, ls in [
        ("理想无噪声", "ideal_noiseless", ":"),
        ("仅白噪声(无零偏)", "white_noise_only", "--"),
        ("白噪声+零偏+随机游走", "noisy_with_bias_rw", "-"),
    ]:
        tr = s_curve_traces[key]
        ax.plot(tr["px"], tr["py"], ls, lw=1.4, label=label)
    ax.set_xlabel("东向位置 x [m]")
    ax.set_ylabel("北向位置 y [m]")
    ax.set_title("E02 S形运动下纯 IMU 积分轨迹漂移对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rep_dir / "e02_scurve_trajectory.png")
    plt.close(fig)

    # 绘图 2: 位置/速度/航向漂移增长曲线
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.8), sharex=True)
    for label, key in [
        ("理想无噪声", "ideal_noiseless"),
        ("仅白噪声", "white_noise_only"),
        ("白噪声+零偏+RW", "noisy_with_bias_rw"),
    ]:
        tr = s_curve_traces[key]
        axes[0].plot(tr["t"], tr["pos_err"], label=label)
        axes[1].plot(tr["t"], tr["vel_err"], label=label)
        axes[2].plot(tr["t"], tr["yaw_err_deg"], label=label)
    axes[0].set_ylabel("位置误差 [m]")
    axes[1].set_ylabel("速度误差 [m/s]")
    axes[2].set_ylabel("航向误差 [deg]")
    axes[2].set_xlabel("时间 t [s]")
    axes[0].set_title("E02 纯 IMU 航位推算漂移增长曲线 (S形运动)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(rep_dir / "e02_drift_growth.png")
    plt.close(fig)

    # 绘图 3: IMU 测量噪声分布直方图（扣除真值与真实零偏后）
    if sample_imu_for_hist is not None:
        imu_h, tr_h = sample_imu_for_hist
        na_x = imu_h.ax - tr_h.ax_body - imu_h.true_bax
        ng_z = imu_h.wz - tr_h.wz - imu_h.true_bgz
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
        axes[0].hist(na_x, bins=40, density=True, alpha=0.75, color="steelblue")
        axes[0].set_title(f"加速度计 x 白噪声残差 (std={np.std(na_x):.4f} m/s²)")
        axes[0].set_xlabel("误差 [m/s²]")
        axes[1].hist(ng_z, bins=40, density=True, alpha=0.75, color="darkorange")
        axes[1].set_title(f"陀螺仪 z 白噪声残差 (std={np.std(ng_z):.5f} rad/s)")
        axes[1].set_xlabel("误差 [rad/s]")
        fig.tight_layout()
        fig.savefig(rep_dir / "e02_imu_noise_hist.png")
        plt.close(fig)

    # 绘图 4: 零偏敏感性与采样频率敏感性
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    g_sub = df_bias[df_bias["sweep"] == "gyro_bias"]
    a_sub = df_bias[df_bias["sweep"] == "accel_bias"]
    axes[0].plot(g_sub["value"], g_sub["pos_final_err_m"], "o-", label="陀螺零偏 [rad/s] (底轴)")
    axes[0].set_xlabel("陀螺仪固定零偏 [rad/s]")
    axes[0].set_ylabel("60s末端位置误差 [m]")
    axes[0].set_title("零偏对纯惯导末端漂移的影响")
    ax0_top = axes[0].twiny()
    ax0_top.plot(a_sub["value"], a_sub["pos_final_err_m"], "s--", color="crimson", label="加计零偏 [m/s²] (顶轴)")
    ax0_top.set_xlabel("加速度计固定零偏 [m/s²]")
    axes[1].plot(df_rate["rate_hz"], df_rate["pos_rmse_m"], "o-", color="teal")
    axes[1].set_xlabel("IMU 采样频率 [Hz]")
    axes[1].set_ylabel("圆周运动位置 RMSE [m]")
    axes[1].set_title("采样频率对纯惯导离散积分误差的影响")
    axes[1].invert_xaxis()
    fig.tight_layout()
    fig.savefig(rep_dir / "e02_sensitivity.png")
    plt.close(fig)

    result = {
        "stage": "E02",
        "scenarios_count": len(scenarios),
        "modes_summary": df_modes.to_dict(orient="records"),
        "bias_sensitivity": bias_rows,
        "rate_sensitivity_circle": rate_rows,
    }
    with open(out_dir / "e02_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=== E02 纯IMU惯导结果（带噪声+零偏+RW） ===")
    print(df_modes[df_modes["mode"] == "noisy_with_bias_rw"][["scenario", "pos_rmse_m", "pos_final_err_m", "vel_final_err_mps", "yaw_final_err_deg"]].to_string(index=False))
    return result


if __name__ == "__main__":
    run_e02()
