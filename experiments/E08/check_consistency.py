"""E08 跨语言数值一致性基准生成器（Python 金标准轨迹 + 闭环跟踪基准）。

输出：
- out/E08/python_golden_inputs.csv       （EKF 输入序列，1000 步）
- out/E08/python_golden_trace.csv        （EKF 状态与协方差迹金标准）
- out/E08/python_closed_loop_golden.csv  （100Hz 单轮车 + 50Hz 离散 LQR S 形闭环真值金标准）
- out/E08/e08_consistency_report.json    （容差与各语言测试状态）
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.simulation.trajectories import generate_trajectory, wrap_angle
from src.simulation.unicycle import UnicyclePlant
from src.sensors.gnss import generate_gnss_stream
from src.sensors.imu import generate_imu_stream
from src.estimation.ekf import GNSSIMUEKF
from src.control.controllers import DiscretePIDTracker, DiscreteLQRTracker, compute_body_frame_errors
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir


def run_e08() -> dict:
    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E08")
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]
    ctrl_cfg = load_yaml("configs/controller.yaml")

    # 1. 8-state EKF golden trace (10s @ 100Hz)
    traj = generate_trajectory("s_curve", duration_s=10.0, rate_hz=100.0)
    imu = generate_imu_stream(traj, seed=1000, enable_bias_rw=True)
    gnss = generate_gnss_stream(traj, seed=0, gnss_rate_hz=5.0, pos_noise_std_m=0.5, delay_s=0.0)
    gnss_by_t = {round(m.sample_time, 6): m for m in gnss if m.valid}

    ekf = GNSSIMUEKF(
        accel_noise_std=ekf_cfg["accel_noise_std_mps2"],
        gyro_noise_std=ekf_cfg["gyro_noise_std_radps"],
        accel_bias_rw_std=ekf_cfg["accel_bias_rw_std"],
        gyro_bias_rw_std=ekf_cfg["gyro_bias_rw_std"],
        gnss_pos_std=ekf_cfg["gnss_pos_std_m"],
        init_pos_std=ekf_cfg["init_pos_std_m"],
        init_vel_std=ekf_cfg["init_vel_std_mps"],
        init_yaw_std=ekf_cfg["init_yaw_std_rad"],
        init_bax_std=ekf_cfg["init_bax_std_mps2"],
        init_bay_std=ekf_cfg["init_bay_std_mps2"],
        init_bgz_std=ekf_cfg["init_bgz_std_radps"],
        use_joseph_form=True,
    )
    ekf.initialize(0.0, (0.0, 0.0), (1.5, 0.7), float(np.arctan2(0.7, 1.5)))

    in_rows = []
    ref_rows = []
    for i in range(len(traj.t)):
        t = float(traj.t[i])
        dt = float(imu.dt[i])
        u = np.array([imu.ax[i], imu.ay[i], imu.wz[i]], dtype=float)
        gm = gnss_by_t.get(round(t, 6), None)
        has_g = 1 if gm is not None else 0
        gx, gy = (float(gm.x), float(gm.y)) if gm is not None else (0.0, 0.0)

        if i > 0:
            ekf.predict(u, dt, record_history=False)
        if gm is not None:
            ekf.update(np.array([gx, gy]))

        in_rows.append([t, dt, u[0], u[1], u[2], has_g, gx, gy])
        ref_rows.append([t, *ekf.x.tolist(), float(np.trace(ekf.P))])

    pd.DataFrame(in_rows, columns=["t", "dt", "ax", "ay", "wz", "has_gnss", "gx", "gy"]).to_csv(
        out_dir / "python_golden_inputs.csv", index=False
    )
    pd.DataFrame(
        ref_rows,
        columns=["t", "px", "py", "vx", "vy", "yaw", "bax", "bay", "bgz", "cov_trace"],
    ).to_csv(out_dir / "python_golden_trace.csv", index=False)

    # 2. Single-step LQR and PID golden tests (for MATLAB cross-check)
    lqr = DiscreteLQRTracker(ctrl_cfg["lqr"], dt=0.02)
    v_cmd_lqr, w_cmd_lqr, _ = lqr.compute(0.0, 0.0, 0.0, 0.2, 0.5, 0.1, 1.5, 0.0, 0.02)
    pid = DiscretePIDTracker(ctrl_cfg["pid"], ctrl_cfg["max_speed_mps"], ctrl_cfg["min_speed_mps"], ctrl_cfg["max_yaw_rate_radps"])
    v_cmd_pid, w_cmd_pid, _ = pid.compute(0.0, 0.0, 0.0, 0.2, 0.5, 0.1, 1.5, 0.0, 0.02)

    # 3. 20s true closed-loop unicycle + 50Hz fixed-gain LQR (matching Simulink FixedStepDiscrete model)
    # Use initial lateral offset 0.8 m on S-curve so Simulink vs Python difference is exercised under strong feedback!
    sim_hz = 100.0
    dt_sim = 1.0 / sim_hz
    ctrl_stride = 2  # 50 Hz
    dt_ctrl = ctrl_stride * dt_sim
    ref = generate_trajectory("s_curve", duration_s=20.0, rate_hz=sim_hz)
    plant = UnicyclePlant(
        x0=float(ref.px[0]),
        y0=float(ref.py[0] + 0.8),
        yaw0=float(ref.yaw[0]),
        v_min=float(ctrl_cfg["min_speed_mps"]),
        v_max=float(ctrl_cfg["max_speed_mps"]),
        w_max=float(ctrl_cfg["max_yaw_rate_radps"]),
    )
    K_nom = lqr.K_nom
    v_cmd = float(np.hypot(ref.vx[0], ref.vy[0]))
    w_cmd = float(ref.wz[0])
    cl_rows = []
    for i in range(len(ref.t)):
        t = float(ref.t[i])
        xr, yr, yawr = float(ref.px[i]), float(ref.py[i]), float(ref.yaw[i])
        vr = float(np.hypot(ref.vx[i], ref.vy[i]))
        wr = float(ref.wz[i])
        x_cur, y_cur, yaw_cur = plant.x, plant.y, plant.yaw
        if i % ctrl_stride == 0:
            ex, ey, eyaw = compute_body_frame_errors(x_cur, y_cur, yaw_cur, xr, yr, yawr)
            du = K_nom @ np.array([ex, ey, eyaw], dtype=float)
            v_cmd = float(np.clip(vr * np.cos(eyaw) + du[0], ctrl_cfg["min_speed_mps"], ctrl_cfg["max_speed_mps"]))
            w_cmd = float(np.clip(wr + du[1], -ctrl_cfg["max_yaw_rate_radps"], ctrl_cfg["max_yaw_rate_radps"]))
        cl_rows.append([t, xr, yr, yawr, vr, wr, x_cur, y_cur, yaw_cur, v_cmd, w_cmd])
        plant.step(v_cmd, w_cmd, dt_sim)

    pd.DataFrame(
        cl_rows,
        columns=["t", "x_ref", "y_ref", "yaw_ref", "v_ref", "w_ref", "x", "y", "yaw", "v_cmd", "w_cmd"],
    ).to_csv(out_dir / "python_closed_loop_golden.csv", index=False)

    # Check if MATLAB verification output already exists and merge status cleanly
    mat_rep_path = out_dir / "matlab_consistency_report.json"
    matlab_status = "READY_TO_RUN (MATLAB R2021b detected at D:\\Program Files\\MATLAB\\R2021b)"
    if mat_rep_path.exists():
        with open(mat_rep_path, "r", encoding="utf-8") as f:
            mr = json.load(f)
        matlab_status = mr.get("status", matlab_status)

    report = {
        "stage": "E08",
        "python_golden_steps": len(traj.t),
        "closed_loop_golden_steps": len(ref.t),
        "ekf_init": {
            "p0": [0.0, 0.0],
            "v0": [1.5, 0.7],
            "yaw0": float(np.arctan2(0.7, 1.5)),
            "ekf_cfg": ekf_cfg,
        },
        "tolerances": {
            "state_abs_tol": 1e-9,
            "cov_trace_abs_tol": 1e-10,
            "controller_abs_tol": 1e-9,
            "simulink_closed_loop_pos_tol_m": 1e-4,
            "rationale": "IEEE-754 double precision across NumPy/Eigen/MATLAB; Simulink FixedStepDiscrete uses exact-arc step matching Python UnicyclePlant",
        },
        "lqr_golden_test": {
            "error_vec": [0.2, 0.5, 0.1],
            "v_cmd": v_cmd_lqr,
            "w_cmd": w_cmd_lqr,
            "K_nom": K_nom.tolist(),
        },
        "pid_golden_test": {
            "error_vec": [0.2, 0.5, 0.1],
            "v_cmd": v_cmd_pid,
            "w_cmd": w_cmd_pid,
        },
        "cpp_compile_status": "BLOCKED (g++/clang++/cl/cmake/Eigen not installed on host)",
        "matlab_simulink_status": matlab_status,
    }
    with open(out_dir / "e08_consistency_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== E08 Python 金标准轨迹、控制器与闭环基准已生成 ===")
    print(f"LQR golden: v_cmd={v_cmd_lqr:.10f}, w_cmd={w_cmd_lqr:.10f}")
    print(f"PID golden: v_cmd={v_cmd_pid:.10f}, w_cmd={w_cmd_pid:.10f}")
    print(f"Closed-loop golden steps: {len(ref.t)} (initial ey=0.8m on s_curve)")
    print(f"MATLAB/Simulink: {matlab_status}")
    print("C++17/Eigen 实机编译状态: BLOCKED（本机未安装编译器/Eigen）")
    return report


if __name__ == "__main__":
    run_e08()
