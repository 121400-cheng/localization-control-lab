"""E13 三维 15 维 ESKF 流形雅可比、重力自对准与杆臂补偿单元测试。"""

from __future__ import annotations

import numpy as np
from src.estimation.eskf3d import (
    GNSSIMU3DESKF,
    check_eskf3d_jacobians_numerical,
    euler_zyx_to_quat,
    quat_to_rotmat,
    GRAVITY_ENU,
)


def test_eskf3d_manifold_jacobians_exact():
    errs = check_eskf3d_jacobians_numerical(eps=1e-6)
    assert errs["Fx_max_err"] < 1e-6
    assert errs["H_gnss_max_err"] < 1e-7
    assert errs["H_vel_max_err"] < 1e-7


def test_gravity_self_alignment_recovers_roll_and_pitch():
    true_roll, true_pitch, true_yaw = -0.11, 0.19, 0.85
    q = euler_zyx_to_quat(true_roll, true_pitch, true_yaw)
    R = quat_to_rotmat(q)
    # 静止比力 f_b = R^T (-g_w)
    fb = R.T @ (-GRAVITY_ENU)
    est_roll, est_pitch = GNSSIMU3DESKF.align_roll_pitch_from_gravity(fb)
    assert np.isclose(est_roll, true_roll, atol=1e-9)
    assert np.isclose(est_pitch, true_pitch, atol=1e-9)


def test_eskf3d_lever_arm_compensation():
    lb = (0.5, -0.25, 0.8)
    eskf = GNSSIMU3DESKF(lever_arm_b=lb, gnss_pos_std_xy=0.2, gnss_pos_std_z=0.3, use_huber=False)
    q0 = euler_zyx_to_quat(0.0, 0.0, np.pi / 2.0)
    R0 = quat_to_rotmat(q0)
    p_true = np.array([10.0, 20.0, 2.0])
    z_ant = p_true + R0 @ np.array(lb)

    # 用天线坐标 p0_is_antenna=True 初始化，应自动还原 IMU 中心坐标
    eskf.initialize(z_ant, np.zeros(3), 0.0, 0.0, np.pi / 2.0, p0_is_antenna=True)
    assert np.allclose(eskf.p, p_true, atol=1e-9)
    z_pred, _ = eskf.gnss_pred_and_H(use_3d=True)
    assert np.allclose(z_pred, z_ant, atol=1e-9)
