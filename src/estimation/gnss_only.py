"""GNSS Only 零阶保持定位器（E01基线与E03/E04对比基准）。"""

from __future__ import annotations

import numpy as np
from src.sensors.gnss import GNSSMeasurement


def run_gnss_zoh(
    t_eval: np.ndarray,
    measurements: list[GNSSMeasurement],
) -> dict[str, np.ndarray]:
    """在评估时间轴上使用最新已到达有效 GNSS 测量值进行零阶保持输出。

    严格遵守因果性：在算法输出时刻 t，只能使用 arrival_time <= t 的最新有效帧。
    """
    n = len(t_eval)
    est_x = np.full(n, np.nan, dtype=float)
    est_y = np.full(n, np.nan, dtype=float)
    sample_time_used = np.full(n, np.nan, dtype=float)
    arrival_time_used = np.full(n, np.nan, dtype=float)
    data_age = np.full(n, np.nan, dtype=float)
    meas_delay = np.full(n, np.nan, dtype=float)
    has_valid = np.zeros(n, dtype=bool)

    sorted_msgs = sorted(
        [m for m in measurements if m.valid and np.isfinite(m.x) and np.isfinite(m.y)],
        key=lambda m: (m.arrival_time, m.sample_time),
    )

    msg_idx = 0
    latest: GNSSMeasurement | None = None

    for i, t in enumerate(t_eval):
        while msg_idx < len(sorted_msgs) and sorted_msgs[msg_idx].arrival_time <= t + 1e-12:
            latest = sorted_msgs[msg_idx]
            msg_idx += 1
        if latest is not None:
            est_x[i] = latest.x
            est_y[i] = latest.y
            sample_time_used[i] = latest.sample_time
            arrival_time_used[i] = latest.arrival_time
            data_age[i] = t - latest.sample_time
            meas_delay[i] = latest.arrival_time - latest.sample_time
            has_valid[i] = True

    return {
        "t": t_eval,
        "px": est_x,
        "py": est_y,
        "vx": np.full(n, np.nan, dtype=float),
        "vy": np.full(n, np.nan, dtype=float),
        "yaw": np.full(n, np.nan, dtype=float),
        "sample_time_used": sample_time_used,
        "arrival_time_used": arrival_time_used,
        "data_age": data_age,
        "meas_delay": meas_delay,
        "has_valid": has_valid,
    }
