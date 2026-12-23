"""E12 离散 LTV-MPC 控制器单元测试。"""

from __future__ import annotations

import numpy as np
from src.simulation.trajectories import generate_trajectory
from src.simulation.unicycle import UnicyclePlant
from src.control.mpc import DiscreteLTVMPCTracker


def test_mpc_zero_error_matches_reference():
    ref = generate_trajectory("const_velocity", duration_s=5.0, rate_hz=100.0, speed_mps=1.5)
    mpc = DiscreteLTVMPCTracker(horizon=10, dt=0.02)
    v, w, ey = mpc.compute(0.0, 0.0, 0.0, ref.px, ref.py, ref.yaw, ref.vx, ref.vy, ref.wz, 0, 0.02)
    assert np.isclose(v, 1.5, atol=1e-4)
    assert np.isclose(w, 0.0, atol=1e-4)
    assert np.isclose(ey, 0.0, atol=1e-6)


def test_mpc_respects_bounds_and_converges_from_offset():
    ref = generate_trajectory("s_curve", duration_s=8.0, rate_hz=100.0)
    plant = UnicyclePlant(x0=float(ref.px[0]), y0=float(ref.py[0] + 1.2), yaw0=float(ref.yaw[0]), v_min=0.0, v_max=3.0, w_max=1.8)
    mpc = DiscreteLTVMPCTracker(horizon=12, dt=0.02, v_min=0.0, v_max=3.0, w_max=1.8)

    v_cmd, w_cmd = 1.5, 0.0
    for i in range(len(ref.t)):
        if i % 2 == 0:
            v_cmd, w_cmd, _ = mpc.compute(plant.x, plant.y, plant.yaw, ref.px, ref.py, ref.yaw, ref.vx, ref.vy, ref.wz, i, 0.02)
            assert -1e-6 <= v_cmd <= 3.0 + 1e-6
            assert -1.8 - 1e-6 <= w_cmd <= 1.8 + 1e-6
        plant.step(v_cmd, w_cmd, 0.01)

    final_err = float(np.hypot(plant.x - ref.px[-1], plant.y - ref.py[-1]))
    assert final_err < 0.08
