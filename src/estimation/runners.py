"""四种定位算法的统一离线回放运行器（供 E03 和 E04 复用）。"""

from __future__ import annotations

import time
import numpy as np

from src.estimation.cv_kf import ConstantVelocityKF
from src.estimation.ekf import GNSSIMUEKF
from src.estimation.gnss_only import run_gnss_zoh
from src.sensors.gnss import GNSSMeasurement
from src.sensors.imu import IMUData, strapdown_ins_integrate
from src.simulation.trajectories import TrajectoryData


def run_method(
    method: str,
    traj: TrajectoryData,
    imu: IMUData,
    gnss_msgs: list[GNSSMeasurement],
    kf_cfg: dict,
    ekf_cfg: dict,
    delay_mode: str = "compensate",
    enable_gating: bool = False,
) -> dict:
    """运行指定定位算法并返回轨迹估计、创新统计与耗时。

    method: "gnss_only" | "imu_only" | "cv_kf" | "ekf"
    delay_mode:
      - "ignore": 到达时刻直接当作当前时刻更新（忽略测量延迟）
      - "compensate": 使用历史缓存回滚到 sample_time 更新并重放 IMU（仅 EKF 支持）
    """
    t0_wall = time.perf_counter()
    n = len(traj.t)
    sorted_msgs = sorted(
        [m for m in gnss_msgs if m.valid and np.isfinite(m.x) and np.isfinite(m.y)],
        key=lambda m: (m.arrival_time, m.sample_time),
    )

    step_times_ms: list[float] = []
    innovations: list[np.ndarray] = []
    nis_list: list[float] = []
    min_eigs: list[float] = []
    n_accepted = 0
    n_rejected = 0
    n_true_outliers = 0
    n_outliers_detected = 0
    n_false_rejections = 0

    if method == "gnss_only":
        ts = time.perf_counter()
        out = run_gnss_zoh(traj.t, sorted_msgs)
        elapsed_ms = (time.perf_counter() - ts) * 1000.0
        step_times_ms = [elapsed_ms / max(n, 1)] * n
        out.update({
            "bax": np.full(n, np.nan),
            "bay": np.full(n, np.nan),
            "bgz": np.full(n, np.nan),
            "innovations": np.empty((0, 2)),
            "nis": np.empty(0),
            "min_eigs": np.empty(0),
            "n_accepted": len(sorted_msgs),
            "n_rejected": 0,
            "n_true_outliers": sum(1 for m in sorted_msgs if m.is_outlier),
            "n_outliers_detected": 0,
            "n_false_rejections": 0,
            "step_times_ms": np.array(step_times_ms),
            "total_time_ms": (time.perf_counter() - t0_wall) * 1000.0,
        })
        return out

    if method == "imu_only":
        ts = time.perf_counter()
        ins = strapdown_ins_integrate(
            imu,
            p0=(float(traj.px[0]), float(traj.py[0])),
            v0=(float(traj.vx[0]), float(traj.vy[0])),
            yaw0=float(traj.yaw[0]),
        )
        elapsed_ms = (time.perf_counter() - ts) * 1000.0
        step_times_ms = [elapsed_ms / max(n, 1)] * n
        return {
            "t": traj.t,
            "px": ins["px"],
            "py": ins["py"],
            "vx": ins["vx"],
            "vy": ins["vy"],
            "yaw": ins["yaw"],
            "bax": np.full(n, np.nan),
            "bay": np.full(n, np.nan),
            "bgz": np.full(n, np.nan),
            "innovations": np.empty((0, 2)),
            "nis": np.empty(0),
            "min_eigs": np.empty(0),
            "n_accepted": 0,
            "n_rejected": 0,
            "n_true_outliers": sum(1 for m in sorted_msgs if m.is_outlier),
            "n_outliers_detected": 0,
            "n_false_rejections": 0,
            "step_times_ms": np.array(step_times_ms),
            "total_time_ms": (time.perf_counter() - t0_wall) * 1000.0,
        }

    if method == "cv_kf":
        kf = ConstantVelocityKF(
            accel_process_std=kf_cfg["accel_process_std_mps2"],
            gnss_pos_std=kf_cfg["gnss_pos_std_m"],
            init_pos_std=kf_cfg["init_pos_std_m"],
            init_vel_std=kf_cfg["init_vel_std_mps"],
            use_joseph_form=True,
            enable_gating=enable_gating,
            gate_chi2=ekf_cfg.get("outlier_gate_chi2", 13.816),
        )
        kf.initialize(float(traj.px[0]), float(traj.py[0]), float(traj.vx[0]), float(traj.vy[0]))

        px = np.zeros(n)
        py = np.zeros(n)
        vx = np.zeros(n)
        vy = np.zeros(n)
        msg_idx = 0
        for i in range(n):
            ts = time.perf_counter()
            if i > 0:
                kf.predict(float(traj.t[i] - traj.t[i - 1]))
            while msg_idx < len(sorted_msgs) and sorted_msgs[msg_idx].arrival_time <= traj.t[i] + 1e-12:
                m = sorted_msgs[msg_idx]
                msg_idx += 1
                info = kf.update(np.array([m.x, m.y]))
                innovations.append(info["innovation"])
                nis_list.append(float(info["nis"]))
                min_eigs.append(float(info["min_eig"]))
                if m.is_outlier:
                    n_true_outliers += 1
                if info["accepted"]:
                    n_accepted += 1
                else:
                    n_rejected += 1
                    if m.is_outlier:
                        n_outliers_detected += 1
                    else:
                        n_false_rejections += 1
            px[i], py[i], vx[i], vy[i] = kf.x
            step_times_ms.append((time.perf_counter() - ts) * 1000.0)

        return {
            "t": traj.t,
            "px": px,
            "py": py,
            "vx": vx,
            "vy": vy,
            "yaw": np.full(n, np.nan),
            "bax": np.full(n, np.nan),
            "bay": np.full(n, np.nan),
            "bgz": np.full(n, np.nan),
            "innovations": np.array(innovations) if innovations else np.empty((0, 2)),
            "nis": np.array(nis_list),
            "min_eigs": np.array(min_eigs),
            "n_accepted": n_accepted,
            "n_rejected": n_rejected,
            "n_true_outliers": n_true_outliers,
            "n_outliers_detected": n_outliers_detected,
            "n_false_rejections": n_false_rejections,
            "step_times_ms": np.array(step_times_ms),
            "total_time_ms": (time.perf_counter() - t0_wall) * 1000.0,
        }

    if method == "ekf":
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
            use_joseph_form=ekf_cfg.get("use_joseph_form", True),
            enable_gating=enable_gating,
            gate_chi2=ekf_cfg.get("outlier_gate_chi2", 13.816),
            min_eig_eps=ekf_cfg.get("min_eig_eps", 1e-12),
            history_buffer_s=ekf_cfg.get("history_buffer_s", 2.0),
        )
        ekf.initialize(
            float(traj.t[0]),
            p0=(float(traj.px[0]), float(traj.py[0])),
            v0=(float(traj.vx[0]), float(traj.vy[0])),
            yaw0=float(traj.yaw[0]),
        )

        px = np.zeros(n)
        py = np.zeros(n)
        vx = np.zeros(n)
        vy = np.zeros(n)
        yaw = np.zeros(n)
        bax = np.zeros(n)
        bay = np.zeros(n)
        bgz = np.zeros(n)

        msg_idx = 0
        for i in range(n):
            ts = time.perf_counter()
            if i > 0:
                u = np.array([imu.ax[i - 1], imu.ay[i - 1], imu.wz[i - 1]], dtype=float)
                ekf.predict(u, float(imu.dt[i]), record_history=(delay_mode == "compensate"))

            while msg_idx < len(sorted_msgs) and sorted_msgs[msg_idx].arrival_time <= traj.t[i] + 1e-12:
                m = sorted_msgs[msg_idx]
                msg_idx += 1
                z = np.array([m.x, m.y], dtype=float)
                if delay_mode == "compensate" and (m.arrival_time - m.sample_time) > 1e-9:
                    info = ekf.update_with_delay_compensation(z, m.sample_time)
                else:
                    info = ekf.update(z)
                innovations.append(info["innovation"])
                nis_list.append(float(info["nis"]))
                min_eigs.append(float(info["min_eig"]))
                if m.is_outlier:
                    n_true_outliers += 1
                if info["accepted"]:
                    n_accepted += 1
                else:
                    n_rejected += 1
                    if m.is_outlier:
                        n_outliers_detected += 1
                    else:
                        n_false_rejections += 1

            px[i], py[i], vx[i], vy[i], yaw[i], bax[i], bay[i], bgz[i] = ekf.x
            step_times_ms.append((time.perf_counter() - ts) * 1000.0)

        return {
            "t": traj.t,
            "px": px,
            "py": py,
            "vx": vx,
            "vy": vy,
            "yaw": yaw,
            "bax": bax,
            "bay": bay,
            "bgz": bgz,
            "innovations": np.array(innovations) if innovations else np.empty((0, 2)),
            "nis": np.array(nis_list),
            "min_eigs": np.array(min_eigs),
            "n_accepted": n_accepted,
            "n_rejected": n_rejected,
            "n_true_outliers": n_true_outliers,
            "n_outliers_detected": n_outliers_detected,
            "n_false_rejections": n_false_rejections,
            "step_times_ms": np.array(step_times_ms),
            "total_time_ms": (time.perf_counter() - t0_wall) * 1000.0,
        }

    raise ValueError(f"未知定位方法: {method}")
