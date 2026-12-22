# localization-control-lab

**基于 GNSS/IMU 融合定位的移动机器人状态估计与闭环控制性能验证**

[![CI](https://github.com/121400-cheng/localization-control-lab/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

本项目是面向机器人定位与控制耦合问题的独立研究工程，覆盖合成离线仿真、公开实测数据回放（NCLT）与离散真闭环控制验证。不连接真实机器人，不输出真实硬件控制指令。

## 整体架构

```text
configs/               参数配置、测试用例与需求追踪矩阵 (RTM)
src/
  simulation/          ENU/FLU 二维轨迹与精确圆弧离散 Unicycle 对象
  sensors/             GNSS (配对噪声/延迟/中断/野值) 与 IMU 误差模型
  preprocessing/       乱序重排、重复帧与缺失值清洗
  estimation/          手写 GNSS ZOH、CV-KF 与 8 维松耦合 EKF (回滚重放)
  identification/      纯延迟 / FOPDT / ARX / FIR 系统辨识与残差诊断
  control/             离散 PID、Pure Pursuit 与误差模型 LQR
  datasets/            NCLT 公开数据集读取、ENU/NED 转换与三维重力补偿
  evaluation/          统一指标 (RMSE/P95/漂移/恢复时间/NIS)
experiments/E01..E09/  分阶段可复现实验脚本
cpp/ matlab/ simulink/ 跨平台工程对照实现（当前主机无编译器/MATLAB，标记 BLOCKED）
tests/                 pytest 自动化回归测试 (12 项)
docs/ reports/         中文技术报告、数学推导、运行日志、失败分析与面试复盘
```

## 核心结果速览

- **E01 GNSS 基线复现**（10 种子均值 RMSE）：A=`0.7302 m`、B=`0.7761 m`、C=`1.6665 m`、D=`1.7235 m`（与参考基线最大偏差 `< 5e-5 m`）
- **E03 手写 8 维 EKF**：雅可比数值校验最大误差 `7.484e-10`；S 形正常工况 RMSE **`0.2195 m`**（较 GNSS Only 降低 **69.9%**，NIS 均值 `1.9858`）；100ms 延迟补偿 `0.2584 m → 0.2254 m`
- **E04 1920 次独立测试集矩阵**：`1920/1920` 成功执行；EKF 在 `outlier_3x8m` 下达 **`0.2227 m`**（100% 检出率）；完整保留并剖析 `CV-KF` 门限锁死发散样本（圆周 `62.30 m`）
- **E05 动态特性辨识**：拆分四类延迟；证实 `cv_kf` 强滤波引起严重相位滞后（`>500 ms`），`ekf_compensate` 计算耗时随回放窗线性增长而 RMSE 保持 `0.125–0.133 m`
- **E06 真闭环控制验证**：定量证实 **`cv_kf` 定位更准 (`0.689 vs 0.775 m`) 但真实跟踪误差反而比 `gnss_only` 差 2.29 倍 (`0.643 vs 0.281 m`)**；EKF 历史重放补偿将 `200 ms` 延迟闭环误差从 `0.370 m` 稳至 **`0.218 m`**
- **E07 NCLT 公开实测数据**：完成 `2012-01-08` 双独立时间窗口真实回放（含严格三维姿态重力补偿）
- **E08 跨平台工程对照**：已提供 `cpp/` (C++17/Eigen)、`matlab/` 与 `simulink/` 实现及 Python 金标准基准；本机缺失工具链，实机执行明确标记为 `BLOCKED`

## 快速运行

```powershell
python -m pytest -v
python run.py --stage E01
python run.py --stage E05
python run.py --stage E06
python run.py --stage E09
```

完整复现步骤见 [docs/REPRODUCE.md](docs/REPRODUCE.md)，报告与面试材料见 [reports/FIRST_ROUND_REPORT.md](reports/FIRST_ROUND_REPORT.md)、[reports/E05_E06_REPORT.md](reports/E05_E06_REPORT.md) 与 [docs/INTERVIEW.md](docs/INTERVIEW.md)。

## 局限性与后续方向

1. 本机尚未安装 C++/Eigen 与 MATLAB/Simulink，未完成跨语言实机数值比对。
2. 尚未接入真机在线验证与硬件时间同步。
3. 后续拟补充连续门限拒收软重初始化保护、更多 NCLT 日期交叉验证及紧耦合/因子图扩展。
