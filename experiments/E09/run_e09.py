"""E09: 标准化测试与性能评价平台。

功能：
- 自动聚合已冻结的 E01–E08 实验结果与 pytest 报告
- 核验需求追踪矩阵 (configs/rtm.csv)
- 执行异常数据注入自检（乱序/重复/缺失/野值）
- 自动生成 JSON 统计摘要与中文 Markdown 综合验收报告 (reports/E09_AUTO_REPORT.md)
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from src.sensors.gnss import GNSSMeasurement
from src.preprocessing.buffer import preprocess_gnss_stream
from src.utils import PROJECT_ROOT, ensure_dir


def run_e09() -> dict:
    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E09")
    rtm_path = PROJECT_ROOT / "configs" / "rtm.csv"
    rtm = pd.read_csv(rtm_path)

    # 汇总各阶段核心 JSON
    stages = {}
    for st, fname in [
        ("E01", "e01_result.json"),
        ("E02", "e02_result.json"),
        ("E03", "e03_result.json"),
        ("E04", "e04_result.json"),
        ("E05", "e05_result.json"),
        ("E06", "e06_result.json"),
        ("E07", "e07_result.json"),
        ("E08", "e08_consistency_report.json"),
    ]:
        p = PROJECT_ROOT / "out" / st / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                stages[st] = json.load(f)
        else:
            stages[st] = {"status": "MISSING"}

    # 在线异常帧注入自检
    sample = [
        GNSSMeasurement(0, 0.0, 0.0, 0.0, 0.0, True),
        GNSSMeasurement(2, 0.4, 0.4, 0.6, 0.1, True),
        GNSSMeasurement(1, 0.2, 0.45, 0.3, 0.05, True),
        GNSSMeasurement(2, 0.4, 0.5, 0.6, 0.1, True, is_duplicate=True),
        GNSSMeasurement(3, 0.6, 0.6, float("nan"), float("nan"), False),
    ]
    _, prep_stats = preprocess_gnss_stream(sample)

    summary = {
        "stage": "E09",
        "rtm_total": int(len(rtm)),
        "rtm_pass": int((rtm["status"] == "PASS").sum()),
        "rtm_blocked": int((rtm["status"] == "BLOCKED").sum()),
        "fault_injection_check": prep_stats,
        "available_stages": [k for k, v in stages.items() if v.get("status") != "MISSING"],
    }
    with open(out_dir / "e09_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 自动生成中文综合验收 Markdown 报告
    lines = [
        "# E09 自动化汇总评价报告",
        "",
        f"- 需求追踪矩阵总计：**{summary['rtm_total']}** 项（`PASS`: **{summary['rtm_pass']}**，`BLOCKED`: **{summary['rtm_blocked']}**）",
        f"- 已归档阶段：`{', '.join(summary['available_stages'])}`",
        f"- 异常帧注入自检：`missing_dropped={prep_stats['missing_dropped']}`, `duplicate_dropped={prep_stats['duplicate_dropped']}`, `out_of_order_seen={prep_stats['out_of_order_seen']}`, `kept={prep_stats['kept']}`",
        "",
        "## 需求追踪矩阵 (RTM)",
        "",
        "| 需求编号 | 阶段 | 需求描述 | 测试用例 | 评价指标 | 复现命令 | 状态 |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in rtm.iterrows():
        lines.append(
            f"| {r['req_id']} | {r['stage']} | {r['requirement']} | {r['test_case_id']} | {r['metric']} | `{r['repro_command']}` | **{r['status']}** |"
        )

    rep_path = PROJECT_ROOT / "reports" / "E09_AUTO_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"=== E09 完成: PASS={summary['rtm_pass']}, BLOCKED={summary['rtm_blocked']} -> {rep_path} ===")
    return summary


if __name__ == "__main__":
    run_e09()
