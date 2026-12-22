"""E08 跨语言数值一致性基准生成器（Python 金标准轨迹）。

输出：
- out/E08/python_golden_inputs.csv
- out/E08/python_golden_trace.csv
- out/E08/e08_consistency_report.json
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.simulation.trajectories import generate_trajectory
from src.sensors.gnss import generate_gnss_stream
from src.sensors.imu import generate_imu_stream
from src.estimation.ekf import GNSSIMUEKF
from src.control.controllers import DiscreteLQRTracker
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir


def run_e08() -> dict:
    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E08")
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]
    ctrl_cfg = load_yaml("configs/controller.yaml")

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

    # 生成 LQR 单步金标准（供 MATLAB 脚本核对）
    lqr = DiscreteLQRTracker(ctrl_cfg["lqr"], dt=0.02)
    v_cmd, w_cmd, _ = lqr.compute(0.0, 0.0, 0.0, 0.2, 0.5, 0.1, 1.5, 0.0, 0.02)

    report = {
        "stage": "E08",
        "python_golden_steps": len(traj.t),
        "tolerances": {"state_abs_tol": 1e-9, "cov_trace_abs_tol": 1e-10, "rationale": "IEEE-754 double precision across NumPy/Eigen/MATLAB"},
        "lqr_golden_test": {"error_vec": [0.2, 0.5, 0.1], "v_cmd": v_cmd, "w_cmd": w_cmd, "K_nom": lqr.K_nom.tolist()},
        "cpp_compile_status": "BLOCKED (g++/clang++/cl/cmake/Eigen not installed on host)",
        "matlab_simulink_status": "BLOCKED (MATLAB R2021b / Simulink not installed on host)",
    }
    with open(out_dir / "e08_consistency_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== E08 Python 金标准轨迹与控制基准已生成 ===")
    print(f"LQR test: v_cmd={v_cmd:.10f}, w_cmd={w_cmd:.10f}")
    print("C++17/Eigen 与 MATLAB/Simulink 实机执行状态: BLOCKED（工具链未安装）")
    return report


if __name__ == "__main__":
    run_e08()
