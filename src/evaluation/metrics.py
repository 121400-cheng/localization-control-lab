"""统一评价指标计算模块。

所有指标均以真值轨迹为基准在指定评分区间（默认 [5, 60) s）内计算。
"""

from __future__ import annotations

import numpy as np
from src.simulation.trajectories import wrap_angle


def compute_position_errors(
    est_x: np.ndarray,
    est_y: np.ndarray,
    true_x: np.ndarray,
    true_y: np.ndarray,
) -> np.ndarray:
    """计算逐时刻欧氏水平位置误差 [m]。"""
    return np.hypot(est_x - true_x, est_y - true_y)


def compute_rmse(err: np.ndarray) -> float:
    """均方根误差 (RMSE)。"""
    valid = err[np.isfinite(err)]
    if len(valid) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(valid**2)))


def compute_mae(err: np.ndarray) -> float:
    """平均绝对误差 (MAE)。"""
    valid = err[np.isfinite(err)]
    if len(valid) == 0:
        return float("nan")
    return float(np.mean(np.abs(valid)))


def compute_p95(err: np.ndarray) -> float:
    """95分位误差 (P95)。"""
    valid = err[np.isfinite(err)]
    if len(valid) == 0:
        return float("nan")
    return float(np.percentile(valid, 95))


def compute_max(err: np.ndarray) -> float:
    """最大误差。"""
    valid = err[np.isfinite(err)]
    if len(valid) == 0:
        return float("nan")
    return float(np.max(np.abs(valid)))


def compute_recovery_time(
    t: np.ndarray,
    pos_err: np.ndarray,
    first_valid_arrival_time: float | None,
    threshold_m: float = 1.0,
    hold_duration_s: float = 1.0,
) -> tuple[float | None, bool]:
    """计算 GNSS 失锁恢复时间。

    研究实验定义：从 GNSS 恢复后的首个有效数据包到达开始计时，
    直到水平定位误差低于 threshold_m 并连续保持 hold_duration_s 秒。
    返回：(恢复时间[s] 或 None, 是否成功恢复)。
    """
    if first_valid_arrival_time is None:
        return None, False

    idxs = np.where(t >= first_valid_arrival_time - 1e-9)[0]
    if len(idxs) == 0:
        return None, False

    dt = float(t[1] - t[0]) if len(t) > 1 else 0.01
    hold_steps = int(round(hold_duration_s / dt))

    consec = 0
    start_idx = None
    for idx in idxs:
        if np.isfinite(pos_err[idx]) and pos_err[idx] < threshold_m:
            if consec == 0:
                start_idx = idx
            consec += 1
            if consec >= hold_steps:
                return float(t[start_idx] - first_valid_arrival_time), True
        else:
            consec = 0
            start_idx = None

    return None, False


def compute_outage_metrics(
    t: np.ndarray,
    pos_err: np.ndarray,
    outage_start_s: float,
    outage_end_s: float,
) -> dict[str, float]:
    """计算 GNSS 中断末端误差与单位时间漂移率 [m/s]。"""
    mask = (t >= outage_start_s) & (t < outage_end_s)
    if not np.any(mask):
        return {"outage_end_err_m": float("nan"), "drift_rate_mps": float("nan")}
    errs = pos_err[mask]
    start_err = float(errs[0])
    end_err = float(errs[-1])
    dur = max(outage_end_s - outage_start_s, 1e-6)
    return {
        "outage_end_err_m": end_err,
        "drift_rate_mps": (end_err - start_err) / dur,
    }


def compute_yaw_rmse(est_yaw: np.ndarray, true_yaw: np.ndarray) -> float:
    """航向角 RMSE [rad]（考虑 (-pi, pi] 周期性包裹）。"""
    diff = wrap_angle(est_yaw - true_yaw)
    return compute_rmse(diff)
