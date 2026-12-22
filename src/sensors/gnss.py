"""GNSS传感器误差模型与异常注入模块。

严格遵循 E01 可复现协议：
- 使用 Python 标准库 random.Random(seed)
- 每个 GNSS 采样时刻分别调用两次 gauss(0, std) 生成东/北两个方向的独立噪声
- 先生成噪声，再执行丢包/延迟/异常值注入，保证不同工况之间噪声样本严格配对一致
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import numpy as np

from src.simulation.trajectories import TrajectoryData


@dataclass
class GNSSMeasurement:
    """单帧 GNSS 测量数据。"""

    seq_id: int              # 帧序号
    sample_time: float       # 测量采样时间（真实物理时刻）[s]
    arrival_time: float      # 数据到达时间（含传输/解算延迟）[s]
    x: float                 # 东向位置观测 [m]（缺失时为 nan）
    y: float                 # 北向位置观测 [m]（缺失时为 nan）
    valid: bool              # 是否为有效帧（未中断/未缺失）
    is_outlier: bool = False # 是否为人工注入的异常帧（仅用于离线评价统计，算法禁止读取）
    is_duplicate: bool = False


def generate_gnss_stream(
    traj: TrajectoryData,
    seed: int,
    gnss_rate_hz: float = 5.0,
    pos_noise_std_m: float = 0.5,
    delay_s: float = 0.0,
    outage_intervals: list[tuple[float, float]] | None = None,
    outlier_start_s: float | None = None,
    outlier_count: int = 0,
    outlier_offset_m: float = 0.0,
    outlier_direction_deg: float = 45.0,
    inject_missing: bool = False,
    missing_indices: set[int] | None = None,
) -> list[GNSSMeasurement]:
    """根据真值轨迹生成带噪声、延迟、中断和异常偏移的 GNSS 测量流。"""
    rng = random.Random(seed)
    truth_rate_hz = 1.0 / float(traj.t[1] - traj.t[0])
    stride = int(round(truth_rate_hz / gnss_rate_hz))
    if abs(stride * gnss_rate_hz - truth_rate_hz) > 1e-6:
        raise ValueError(
            f"真值频率 ({truth_rate_hz} Hz) 必须是 GNSS 频率 ({gnss_rate_hz} Hz) 的整数倍"
        )

    outage_intervals = outage_intervals or []
    missing_indices = missing_indices or set()

    # 若需注入连续异常值，先确定起始帧序号
    outlier_ids: set[int] = set()
    if outlier_start_s is not None and outlier_count > 0 and outlier_offset_m != 0.0:
        first_idx = None
        for seq_id, idx in enumerate(range(0, len(traj.t), stride)):
            if traj.t[idx] >= outlier_start_s - 1e-9:
                first_idx = seq_id
                break
        if first_idx is not None:
            for k in range(outlier_count):
                outlier_ids.add(first_idx + k)

    rad = np.deg2rad(outlier_direction_deg)
    ox = outlier_offset_m * float(np.cos(rad))
    oy = outlier_offset_m * float(np.sin(rad))

    measurements: list[GNSSMeasurement] = []
    for seq_id, idx in enumerate(range(0, len(traj.t), stride)):
        t_s = float(traj.t[idx])
        # 严格先生成噪声（保证各工况配对一致）
        nx = rng.gauss(0.0, pos_noise_std_m)
        ny = rng.gauss(0.0, pos_noise_std_m)

        in_outage = any(start <= t_s < end for (start, end) in outage_intervals)
        if in_outage:
            # 丢包期间不产生有效到达帧
            continue

        is_missing = inject_missing and (seq_id in missing_indices)
        if is_missing:
            measurements.append(
                GNSSMeasurement(
                    seq_id=seq_id,
                    sample_time=t_s,
                    arrival_time=t_s + delay_s,
                    x=float("nan"),
                    y=float("nan"),
                    valid=False,
                    is_outlier=False,
                )
            )
            continue

        mx = float(traj.px[idx]) + nx
        my = float(traj.py[idx]) + ny
        is_outlier = seq_id in outlier_ids
        if is_outlier:
            mx += ox
            my += oy

        measurements.append(
            GNSSMeasurement(
                seq_id=seq_id,
                sample_time=t_s,
                arrival_time=t_s + delay_s,
                x=mx,
                y=my,
                valid=True,
                is_outlier=is_outlier,
            )
        )

    return measurements
