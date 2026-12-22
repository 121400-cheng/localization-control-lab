"""GNSS测量预处理模块：去重、缺失过滤与乱序重排。"""

from __future__ import annotations

import math
from src.sensors.gnss import GNSSMeasurement


def preprocess_gnss_stream(
    raw_stream: list[GNSSMeasurement],
    max_backward_jump_s: float = 0.0,
) -> tuple[list[GNSSMeasurement], dict[str, int]]:
    """对到达的 GNSS 帧进行有效性检查、去重与时间戳排序统计。

    返回：(清洗后的帧列表, 诊断计数)
    """
    stats = {
        "total_in": len(raw_stream),
        "missing_dropped": 0,
        "duplicate_dropped": 0,
        "out_of_order_seen": 0,
        "kept": 0,
    }

    seen_seq_ids: set[int] = set()
    last_sample_time = -math.inf
    cleaned: list[GNSSMeasurement] = []

    for msg in raw_stream:
        if not msg.valid or math.isnan(msg.x) or math.isnan(msg.y):
            stats["missing_dropped"] += 1
            continue
        if msg.seq_id in seen_seq_ids or msg.is_duplicate:
            stats["duplicate_dropped"] += 1
            continue
        if msg.sample_time < last_sample_time - max_backward_jump_s:
            stats["out_of_order_seen"] += 1
        seen_seq_ids.add(msg.seq_id)
        if msg.sample_time > last_sample_time:
            last_sample_time = msg.sample_time
        cleaned.append(msg)

    # 按到达时间稳定排序，模拟在线接收队列
    cleaned.sort(key=lambda m: (m.arrival_time, m.sample_time))
    stats["kept"] = len(cleaned)
    return cleaned, stats
