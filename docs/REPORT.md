# `localization-control-lab` 综合技术报告（E00–E10）

> 详细分阶段报告：[FIRST_ROUND_REPORT.md](../reports/FIRST_ROUND_REPORT.md)（E00–E04）、[E05_E06_REPORT.md](../reports/E05_E06_REPORT.md)（E05–E06）、[E09_AUTO_REPORT.md](../reports/E09_AUTO_REPORT.md)（RTM 汇总）。
> 数学推导：[MATH_DERIVATIONS.md](MATH_DERIVATIONS.md)｜失败分析：[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)｜面试总册：[INTERVIEW.md](INTERVIEW.md)。

## 1. 各阶段核心结论汇总

| 阶段 | 实验类型 | 状态 | 核心量化结果 |
|---|---|---|---|
| E00 | 环境审计与规范 | PASS | Python 3.11 venv 与 **MATLAB R2021b / Simulink** 就绪（E00 初检漏扫 D 盘已修正）；C++/Eigen 缺失标记 `BLOCKED` |
| E01 | 合成离线仿真 | PASS | A=`0.730246 m`、B=`0.776080 m`、C=`1.666479 m`、D=`1.723506 m`（偏差 `< 5e-5 m`） |
| E02 | 合成离线仿真 | PASS | 6 场景纯 IMU 60s 漂移：静止 `50.01 m`、S 形 `47.48 m`、圆周 `8.10 m` |
| E03 | 合成离线仿真 | PASS | 手写 8 维 EKF 雅可比误差 `7.484e-10`；S 形 RMSE `0.2195 m`（NIS `1.9858`）；100ms 延迟补偿 `0.2584 → 0.2254 m` |
| E04 | 合成离线仿真 | PASS | **1920/1920** 独立测试运行；EKF `outlier_3x8m` `0.2227 m`（100% 检出率）；保留 `CV-KF` 门限锁死发散（`62.30 m`） |
| E04_fix | 防锁死改进验证 | PASS | 可选软重初始化 (`N=5`) 将 `CV-KF` 圆周从 `62.30 m` 降至 **`1.65 m`** (-97.4%)、启停 `7.30 → 1.28 m` (-82.5%)，`EKF` 零退化 |
| E05 | 系统辨识仿真 | PASS | 纯延迟精确命中；拆分四类延迟；`ARX(1,4,15)` 一步 FIT `97.79%` / 自由滚动 `54.35%` |
| E06 | 真闭环控制仿真 | PASS | 证实 `cv_kf` 定位更优 (`0.689 vs 0.775 m`) 但真闭环跟踪更差 (`0.643 vs 0.281 m`)；EKF 补偿 `200ms` 延迟 `0.370 → 0.218 m` |
| E07 | **公开实测数据 (NCLT)** | PASS | `2012-01-08` 双窗口回放；`winB`: raw `4.90 m` / KF `5.85 m` / EKF `6.21 m`；`winA`: 复现固定门限锁死 (`232/462` 拒收, `241.51 m`) |
| E07_ext | **NCLT 跨日期与修复** | PASS | 新增 `2012-01-15`（`winC`/`winD` 均为 `0` 拒收）；`winA` 防锁死 `241.51 → 10.42 m` (-95.7%)；模拟 5s 失锁全部恢复 |
| E08 | 跨平台工程对照 | **四端全 PASS** | **MATLAB R2021b** EKF `max|dx|=1.776e-15`；**Simulink** 2000步闭环 `2.083e-12 m`；**C++17/Eigen** GitHub Actions Run `51216749584` 实机编译比对 **`PASS`** |
| E09 | 自动化评价平台 | PASS | 需求追踪矩阵 RTM **`17 PASS / 0 BLOCKED`**；自动输出 CSV/JSON/MD |
| E11 | **鲁棒/自适应/轮速NHC** | PASS | `src/estimation/robust_ekf.py`；NCLT `winB` `2.81 m`（较 `raw_gps 4.90 m` 降 **42.7%**）；`winC` 15s 失锁末端 `10.18 m`（较无轮速 `31.46 m` 降 **67.6%**） |
| E12 | **故障闭环 + 离散 LTV-MPC** | PASS | `src/control/mpc.py`；`huber_wheel_nhc_ekf` 将 10s 失锁走廊越界率从 `40%` 降至 **`0%`**（复合故障跟踪 `2.25 → 0.40 m`）；LTV-MPC 角速度变化率较 LQR 降低 **83.6%**（`0%` 饱和，单步 `1.02 ms`） |
| E13 | **三维 15 维 ESKF + 杆臂补偿** | PASS | `src/estimation/eskf3d.py`；$SO(3)$ 流形雅可比误差 `~2e-10`；三维坡道杆臂补偿 `1.05 → 0.36 m`（+3D轮速NHC `0.13 m`）；**NCLT 彻底移除外部 `roll/pitch` 依赖**，较无外援 2D-EKF 误差降低 **61%–71%**，`winB` (`3.45 m`) 与 `winC` (`5.84 m`) 均击败 `raw_gps`，自估计横滚/俯仰精度 **`1.17°~3.25°`** |
| E10 | GitHub 交付准备 | PASS | README、CI (`ci.yml`)、文档、隐私/大文件审计与本地 Git 提交就绪 |

## 2. E07 NCLT 公开实测数据专项分析（含真实门限锁死案例）

- **数据来源**：密歇根大学 NCLT 数据集 `2012-01-08` 轻量传感器包（`gps.csv`, `ms25.csv`, `groundtruth_2012-01-08.csv`；原始文件仅保存在 `.gitignore` 忽略的 `data/raw/nclt/` 中，不上传 GitHub）。
- **坐标系与重力补偿校验**：`winA` 原始 `mean(az) = -9.7916 m/s²` → 补偿后 `mean(ax_FLU) = -0.1524 m/s²`, `mean(ay_FLU) = +0.1241 m/s²`；`winB` 原始 `mean(az) = -9.7928 m/s²` → 补偿后 `mean(ax_FLU) = -0.0147 m/s²`, `mean(ay_FLU) = -0.0461 m/s²`。
- **真值不确定性声明**：`groundtruth_2012-01-08.csv` 为离线激光 SLAM + RTK/GPS 融合平滑轨迹，非绝对零误差真值。
- **关键实测发现**：在 `winA_300_420s` 上，固定门限 `chi2(2, 0.9999)=18.42` 的 EKF 因实测多径/外参/振动残差连续拒收了 **`232 / 462`** 帧真实 GPS 数据，导致 **门限锁死发散 (`241.51 m`, 末端 `675.09 m`)**。这与 E04 仿真中 `CV-KF` 的锁死机制完全同源，证明了实机工程中**必须配备“连续拒收软重初始化 / 协方差膨胀”保护逻辑**。

![E07 NCLT 真实回放](../reports/figures/E07/e07_nclt_replay.png)
