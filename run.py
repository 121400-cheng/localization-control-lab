"""统一实验入口 CLI。

示例：
    python run.py --stage E01
    python run.py --stage E02
    python run.py --stage E03
    python run.py --stage E04
    python run.py --stage all-sim
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="GNSS/IMU融合定位与闭环控制研究平台")
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["E01", "E02", "E03", "E04", "E04_fix", "E05", "E06", "E07", "E07_ext", "E08", "E09", "E11", "E12", "E13", "all-sim"],
        help="要运行的实验阶段",
    )
    args = parser.parse_args()

    if args.stage in ("E01", "all-sim"):
        from experiments.E01.run_e01 import run_e01
        run_e01()
    if args.stage in ("E02", "all-sim"):
        from experiments.E02.run_e02 import run_e02
        run_e02()
    if args.stage in ("E03", "all-sim"):
        from experiments.E03.run_e03 import run_e03
        run_e03()
    if args.stage in ("E04", "all-sim"):
        from experiments.E04.run_e04 import run_e04
        run_e04()
    if args.stage == "E04_fix":
        from experiments.E04_fix.run_e04_antilockout import run_e04_antilockout
        run_e04_antilockout()
    if args.stage in ("E05", "all-sim"):
        from experiments.E05.run_e05 import run_e05
        run_e05()
    if args.stage in ("E06", "all-sim"):
        from experiments.E06.run_e06 import run_e06
        run_e06()
    if args.stage == "E07":
        from experiments.E07.run_e07 import run_e07
        run_e07()
    if args.stage == "E07_ext":
        from experiments.E07.run_e07_extended import run_e07_extended
        run_e07_extended()
    if args.stage == "E08":
        from experiments.E08.check_consistency import run_e08
        run_e08()
    if args.stage == "E09":
        from experiments.E09.run_e09 import run_e09
        run_e09()
    if args.stage == "E11":
        from experiments.E11.run_e11_nclt_advanced import run_e11
        run_e11()
    if args.stage == "E12":
        from experiments.E12.run_e12_fault_closed_loop_mpc import run_e12
        run_e12()
    if args.stage == "E13":
        from experiments.E13.run_e13_eskf3d import run_e13
        run_e13()


if __name__ == "__main__":
    main()
