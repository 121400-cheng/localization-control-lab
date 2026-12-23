"""E11 鲁棒自适应 EKF（Huber IRLS / 自适应 R / 轮速 NHC）单元测试。"""

from __future__ import annotations

import numpy as np
from src.estimation.robust_ekf import RobustAdaptiveEKF


def test_huber_ekf_downweights_outlier():
    ekf = RobustAdaptiveEKF(use_huber=True, huber_delta=2.5, gnss_pos_std=0.5)
    ekf.initialize(0.0, (0.0, 0.0), (1.0, 0.0), 0.0)
    # 先跑 10 步正常更新进入稳态协方差，再注入 [8, 8] 突变野值
    for k in range(1, 11):
        ekf.predict(np.array([0.0, 0.0, 0.0]), 0.05, record_history=False)
        ekf.update_robust(np.array([0.05 * k, 0.0]))
    x_before = ekf.x[:2].copy()
    ekf.predict(np.array([0.0, 0.0, 0.0]), 0.05, record_history=False)
    info = ekf.update_robust(np.array([8.5, 8.0]))
    assert info["downweighted"] is True
    assert info["weight"] < 0.20
    # 稳态下 Huber 降权后位置跳变应远小于原始 11m 野值
    assert np.hypot(ekf.x[0] - x_before[0], ekf.x[1] - x_before[1]) < 1.0
    assert info["min_eig"] > 0.0


def test_adaptive_r_stays_clamped_and_psd():
    ekf = RobustAdaptiveEKF(
        use_huber=True, use_adaptive_R=True, iae_window=10,
        gnss_pos_std=0.5, r_std_min=0.4, r_std_max=5.0,
    )
    ekf.initialize(0.0, (0.0, 0.0), (0.0, 0.0), 0.0)
    rng = np.random.default_rng(7)
    for _ in range(25):
        ekf.predict(np.array([0.0, 0.0, 0.0]), 0.05, record_history=False)
        z = rng.normal(0.0, 2.0, size=2)
        info = ekf.update_robust(z)
        assert 0.4 <= info["r_std_eff"] <= 5.0
        assert info["min_eig"] > 0.0
    # 实测噪声 std=2.0 > 标称 0.5，自适应 R 应明显上调
    assert ekf.current_r_std > 0.9


def test_wheel_nhc_constrains_lateral_velocity():
    ekf = RobustAdaptiveEKF(wheel_vel_std=0.1, nhc_lat_std=0.05)
    # 机器人朝东 (yaw=0)，误估计出 1.0 m/s 的侧向速度 vy
    ekf.initialize(0.0, (0.0, 0.0), (1.0, 1.0), 0.0)
    info = ekf.update_wheel_nhc(2.0)
    assert info["accepted"] is True
    assert info["min_eig"] > 0.0
    # 更新后前向速度应向 2.0 靠近，侧向速度应大幅压向 0
    assert ekf.x[2] > 1.7
    assert abs(ekf.x[3]) < 0.25
