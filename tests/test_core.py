"""核心模块单元测试（pytest）。"""

from __future__ import annotations

import numpy as np
import pytest

from src.simulation.trajectories import generate_trajectory, wrap_angle
from src.sensors.gnss import generate_gnss_stream, GNSSMeasurement
from src.sensors.imu import generate_imu_stream, strapdown_ins_integrate
from src.preprocessing.buffer import preprocess_gnss_stream
from src.estimation.gnss_only import run_gnss_zoh
from src.estimation.cv_kf import ConstantVelocityKF
from src.estimation.ekf import GNSSIMUEKF, check_jacobian_numerical
from src.evaluation.metrics import compute_position_errors, compute_rmse, compute_recovery_time


def test_wrap_angle():
    assert np.isclose(wrap_angle(0.0), 0.0)
    assert np.isclose(wrap_angle(2.0 * np.pi), 0.0)
    assert np.isclose(wrap_angle(-2.0 * np.pi), 0.0)
    assert np.isclose(abs(wrap_angle(3.0 * np.pi)), np.pi)
    assert np.isclose(wrap_angle(-1.5 * np.pi), 0.5 * np.pi)


def test_e01_reproducibility_seed0():
    traj = generate_trajectory("s_curve", duration_s=60.0, rate_hz=100.0)
    msgs_a = generate_gnss_stream(traj, seed=0, gnss_rate_hz=5.0, pos_noise_std_m=0.5, delay_s=0.0)
    msgs_b = generate_gnss_stream(traj, seed=0, gnss_rate_hz=5.0, pos_noise_std_m=0.5, delay_s=0.1)
    # 先生成噪声再延迟，前帧观测坐标应完全一致
    assert np.isclose(msgs_a[0].x, msgs_b[0].x)
    assert np.isclose(msgs_a[0].y, msgs_b[0].y)
    assert np.isclose(msgs_b[0].arrival_time - msgs_b[0].sample_time, 0.1)

    res_a = run_gnss_zoh(traj.t, msgs_a)
    mask = (traj.t >= 5.0) & (traj.t < 60.0)
    err = compute_position_errors(res_a["px"], res_a["py"], traj.px, traj.py)[mask]
    assert 0.5 < compute_rmse(err) < 1.0


def test_e02_noiseless_straight_line_exact():
    traj = generate_trajectory("const_velocity", duration_s=20.0, rate_hz=100.0, speed_mps=2.0)
    imu = generate_imu_stream(
        traj, seed=0, accel_noise_std=0.0, gyro_noise_std=0.0,
        accel_bias=(0.0, 0.0), gyro_bias=0.0, enable_bias_rw=False,
    )
    ins = strapdown_ins_integrate(imu, (traj.px[0], traj.py[0]), (traj.vx[0], traj.vy[0]), traj.yaw[0])
    err = compute_position_errors(ins["px"], ins["py"], traj.px, traj.py)
    assert float(np.max(err)) < 1e-10


def test_ekf_jacobian_matches_numerical():
    rng = np.random.default_rng(123)
    for _ in range(5):
        x = rng.uniform([-5, -5, -3, -3, -np.pi, -0.1, -0.1, -0.02], [5, 5, 3, 3, np.pi, 0.1, 0.1, 0.02])
        u = rng.uniform([-1.5, -1.5, -0.8], [1.5, 1.5, 0.8])
        max_err, _, _ = check_jacobian_numerical(x, u, dt=0.01, eps=1e-6)
        assert max_err < 1e-7


def test_ekf_and_kf_psd_covariance():
    kf = ConstantVelocityKF(use_joseph_form=True)
    kf.initialize(0.0, 0.0, 1.0, 0.0)
    for _ in range(20):
        kf.predict(0.01)
    info = kf.update(np.array([0.21, 0.01]))
    assert info["accepted"] is True
    assert info["min_eig"] > 0.0

    ekf = GNSSIMUEKF(use_joseph_form=True)
    ekf.initialize(0.0, (0.0, 0.0), (1.0, 0.0), 0.0)
    for _ in range(20):
        ekf.predict(np.array([0.0, 0.0, 0.0]), 0.01)
    info_e = ekf.update(np.array([0.21, -0.02]))
    assert info_e["accepted"] is True
    assert info_e["min_eig"] > 0.0


def test_ekf_outlier_gating():
    ekf = GNSSIMUEKF(enable_gating=True, gate_chi2=13.816)
    ekf.initialize(0.0, (0.0, 0.0), (0.0, 0.0), 0.0)
    ekf.predict(np.array([0.0, 0.0, 0.0]), 0.01)
    info_bad = ekf.update(np.array([20.0, 20.0]))
    assert info_bad["accepted"] is False
    assert info_bad["nis"] > 13.816


def test_preprocess_anomalies():
    sample = [
        GNSSMeasurement(seq_id=0, sample_time=0.0, arrival_time=0.0, x=0.0, y=0.0, valid=True),
        GNSSMeasurement(seq_id=2, sample_time=0.4, arrival_time=0.4, x=0.6, y=0.1, valid=True),
        GNSSMeasurement(seq_id=1, sample_time=0.2, arrival_time=0.45, x=0.3, y=0.05, valid=True),
        GNSSMeasurement(seq_id=2, sample_time=0.4, arrival_time=0.5, x=0.6, y=0.1, valid=True, is_duplicate=True),
        GNSSMeasurement(seq_id=3, sample_time=0.6, arrival_time=0.6, x=float("nan"), y=float("nan"), valid=False),
    ]
    cleaned, stats = preprocess_gnss_stream(sample)
    assert stats["missing_dropped"] == 1
    assert stats["duplicate_dropped"] == 1
    assert stats["out_of_order_seen"] == 1
    assert len(cleaned) == 3


def test_recovery_time_metric():
    t = np.arange(0.0, 10.0, 0.01)
    err = np.full_like(t, 2.0)
    err[t >= 3.5] = 0.4
    rt, ok = compute_recovery_time(t, err, first_valid_arrival_time=2.0, threshold_m=1.0, hold_duration_s=1.0)
    assert ok is True
    assert rt is not None and np.isclose(rt, 1.5, atol=0.02)
