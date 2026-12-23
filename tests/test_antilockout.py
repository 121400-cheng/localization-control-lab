"""防门限锁死软重初始化保护单元测试（不修改冻结的 test_core.py）。"""

from __future__ import annotations

import numpy as np
from src.estimation.cv_kf import ConstantVelocityKF
from src.estimation.ekf import GNSSIMUEKF


def test_cv_kf_antilockout_prevents_permanent_rejection():
    # 固定门限会一直拒绝偏移观测
    kf_fixed = ConstantVelocityKF(enable_gating=True, gate_chi2=13.816, max_consecutive_rejects=0)
    kf_fixed.initialize(0.0, 0.0, 0.0, 0.0)
    rejected_count = 0
    for _ in range(10):
        kf_fixed.predict(0.05)
        info = kf_fixed.update(np.array([15.0, 0.0]))
        if not info["accepted"]:
            rejected_count += 1
    assert rejected_count == 10

    # 防锁死 N=5 在第 5 次连续拒收时触发软重初始化并重新锁定
    kf_safe = ConstantVelocityKF(enable_gating=True, gate_chi2=13.816, max_consecutive_rejects=5, cov_inflate_factor=10.0)
    kf_safe.initialize(0.0, 0.0, 0.0, 0.0)
    resets = 0
    for _ in range(10):
        kf_safe.predict(0.05)
        info = kf_safe.update(np.array([15.0, 0.0]))
        if info.get("lockout_reset"):
            resets += 1
    assert resets >= 1
    assert abs(kf_safe.x[0] - 15.0) < 2.0


def test_ekf_antilockout_keeps_short_outlier_rejected_and_recovers_long_shift():
    ekf = GNSSIMUEKF(enable_gating=True, gate_chi2=13.816, max_consecutive_rejects=5, cov_inflate_factor=10.0)
    ekf.initialize(0.0, (0.0, 0.0), (0.0, 0.0), 0.0)
    # 连续 3 个野值仍应被完全拒收（不误触发重置）
    for _ in range(3):
        ekf.predict(np.array([0.0, 0.0, 0.0]), 0.05, record_history=False)
        info = ekf.update(np.array([20.0, 20.0]))
        assert info["accepted"] is False
    assert ekf.lockout_resets == 0

    # 再来 2 个持续偏移（累计 5 次）触发防锁死软重初始化
    ekf.predict(np.array([0.0, 0.0, 0.0]), 0.05, record_history=False)
    info4 = ekf.update(np.array([20.0, 20.0]))
    assert info4["accepted"] is False
    ekf.predict(np.array([0.0, 0.0, 0.0]), 0.05, record_history=False)
    info5 = ekf.update(np.array([20.0, 20.0]))
    assert info5["accepted"] is True
    assert info5["lockout_reset"] is True
    assert ekf.lockout_resets == 1
    assert np.allclose(ekf.x[:2], [20.0, 20.0])
