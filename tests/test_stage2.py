"""E05 系统辨识与 E06 闭环控制单元测试。"""

from __future__ import annotations

import numpy as np

from src.identification.sysid import (
    estimate_delay_xcorr,
    simulate_pure_delay,
    fit_pure_delay,
    fit_fopdt,
    fit_arx,
    residual_diagnostics,
)
from src.simulation.unicycle import UnicyclePlant
from src.control.controllers import DiscretePIDTracker, PurePursuitTracker, DiscreteLQRTracker
from src.utils import load_yaml


def test_pure_delay_xcorr_and_grid():
    dt = 0.01
    t = np.arange(0.0, 20.0, dt)
    u = np.sin(2.0 * np.pi * 0.2 * t) + 0.5 * np.sin(2.0 * np.pi * 0.7 * t)
    for d_samp in [0, 5, 10, 20]:
        y = simulate_pure_delay(u, d_samp, gain=1.0)
        lag_s, lag_n, _, _ = estimate_delay_xcorr(u, y, dt, max_lag_s=0.4)
        assert lag_n == d_samp
        pd_res = fit_pure_delay(u, y, dt, max_delay_s=0.4)
        assert pd_res["delay_samples"] == d_samp
        assert pd_res["fit_pct"] > 99.0


def test_fopdt_and_arx_fit():
    dt = 0.01
    t = np.arange(0.0, 20.0, dt)
    u = np.sin(2.0 * np.pi * 0.15 * t) + 0.6 * np.sin(2.0 * np.pi * 0.45 * t)
    y = simulate_pure_delay(u, 10, gain=1.0)
    res_f = fit_fopdt(u, y, dt, init_delay_s=0.08)
    assert abs(res_f["delay_s"] - 0.10) < 0.02
    res_a = fit_arx(u, y, na=1, nb=2, nk=10)
    assert res_a["fit_1step_pct"] > 95.0
    diag = residual_diagnostics(u[res_a["start"]:], y[res_a["start"]:] - res_a["y_hat_1step"][res_a["start"]:])
    assert len(diag["acf"]) == 20


def test_unicycle_exact_straight_and_circle():
    # Straight line
    p = UnicyclePlant(0.0, 0.0, 0.0)
    for _ in range(100):
        p.step(1.5, 0.0, 0.01)
    assert np.isclose(p.x, 1.5, atol=1e-6)
    assert np.isclose(p.y, 0.0, atol=1e-6)

    # Quarter circle: v=1.0, w=pi/2 for 1s -> (r, r) with r = 2/pi
    p2 = UnicyclePlant(0.0, 0.0, 0.0)
    w = np.pi / 2.0
    for _ in range(100):
        p2.step(1.0, w, 0.01)
    r = 1.0 / w
    assert np.isclose(p2.x, r, atol=1e-4)
    assert np.isclose(p2.y, r, atol=1e-4)
    assert np.isclose(p2.yaw, np.pi / 2.0, atol=1e-6)


def test_controllers_zero_error_feedforward():
    cfg = load_yaml("configs/controller.yaml")
    pid = DiscretePIDTracker(cfg["pid"])
    v, w, ey = pid.compute(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.2, 0.02)
    assert np.isclose(v, 1.5) and np.isclose(w, 0.2) and np.isclose(ey, 0.0)

    lqr = DiscreteLQRTracker(cfg["lqr"], dt=0.02)
    v2, w2, ey2 = lqr.compute(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.2, 0.02)
    assert np.isclose(v2, 1.5) and np.isclose(w2, 0.2) and np.isclose(ey2, 0.0)
    # Positive lateral error (ref is to the left) should produce positive turn rate
    _, w_left, _ = lqr.compute(0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.5, 0.0, 0.02)
    assert w_left > 0.0
