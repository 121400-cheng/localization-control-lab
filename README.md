# localization-control-lab

**面向移动机器人的 GNSS/IMU 融合定位、系统辨识与离散闭环控制研究平台**

[![CI](https://github.com/121400-cheng/localization-control-lab/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

这是一个从零搭建的端到端机器人定位与控制离线研究项目，围绕 **“传感器误差建模 → 手写状态估计 → 动态特性辨识 → 真闭环轨迹跟踪 → 公开数据集验证 → 自动化测试”** 构建了完整的、可复现的实验链路。

---

## 项目亮点

- **独立手写核心算法**：不依赖现成滤波库，从零实现常速度 KF、2D 8 维松耦合 EKF 与 **3D 15 维误差状态卡尔曼滤波（ESKF，含四元数右乘切空间更新、$SO(3)$ 右雅可比 $J_r$、天线杆臂外参补偿 $\mathbf{l}^b$、三维轮速/NHC、Huber 鲁棒核、Joseph 更新及历史回滚重放延迟补偿）**，解析雅可比全部通过中心差分校验（误差 **`1.6e-10 ~ 7.5e-10`**）。
- **大规模严格隔离评测**：完成 **1920 次**独立测试集鲁棒性矩阵实验（4 方法 × 4 轨迹 × 6 工况 × 20 种子，配对噪声、开发/测试集严格隔离），完整保留异常样本并定位典型失效机理。
- **揭示定位-控制耦合规律**：在独立推动的单轮车真闭环仿真中，定量证实了 **“定位 RMSE 降低并不等价于闭环控制变好”**——低频滤波相位滞后会直接恶化轨迹跟踪精度，而融合高频 IMU 预测的 EKF 与延迟补偿可兼顾低误差与平滑控制。
- **公开实测数据闭环验证**：基于密歇根大学 **NCLT (`2012-01-08`)** 真实传感器数据完成微秒时间戳校验、WGS84→ENU 坐标转换、NED/FRD→ENU/FLU 转换及三维姿态重力补偿回放。
- **工程化与可复现体系**：统一 CLI 入口、YAML 参数配置、22 项 `pytest` 单元测试、需求追踪矩阵 (**17/17 PASS**)、GitHub Actions CI，以及 **Python / MATLAB R2021b / Simulink / C++17+Eigen 四端实机验证通过**的跨语言数值一致性体系。

---

## 核心实验结果

| 模块 | 实验内容 | 关键量化指标 |
|---|---|---|
| **E01 基线复现** | 5Hz GNSS 零阶保持四工况（10 种子均值） | A `0.7302 m` / B `0.7761 m` / C `1.6665 m` / D `1.7235 m`（与参考基线偏差 **`< 5e-5 m`**） |
| **E03 KF/EKF 融合** | S 形轨迹（开发种子 `0~9`） | 正常工况 EKF RMSE **`0.2195 m`**（较 GNSS Only 降低 **69.9%**），NIS 均值 **`1.9858`**（95% 内占比 **`94.7%`**）；5s 失锁 **`0.2503 m`**（降低 **85.0%**） |
| **E03 延迟补偿** | 100ms 延迟下历史缓存回滚重放 | 忽略延迟 `0.2584 m` → 补偿后 **`0.2254 m`**（基本恢复无延迟精度） |
| **E04 鲁棒性矩阵** | 1920 次独立测试集（种子 `100~119`） | EKF 异常偏移工况 (`3×8m`) RMSE **`0.2227 m`**，检出率 **`100.0%`**，正常帧误拒率 **`~0.1%`**，失锁恢复率 **`100%`**；单步耗时 **`0.048 ms`** |
| **E04_fix 防锁死** | 连续拒收软重初始化 (`N=5`) | `CV-KF` 圆周从 `62.30 m` 压至 **`1.65 m`** (-97.4%)，启停 `7.30 → 1.28 m`；`EKF` 零退化（**100%** 检出率） |
| **E05 动态辨识** | 纯延迟 / FOPDT / ARX / FIR 辨识 | 纯延迟自检精确命中 `0/50/100/200 ms`；`ARX(1,4,15)` 一步预测 FIT **`97.79%`**；定量拆分通信延迟、滤波滞后与计算耗时 |
| **E06 真闭环控制** | 固定 `LQR 50Hz` 对比定位反馈方式 | `EKF` 实现最佳综合表现：真实跟踪 RMSE **`0.206 m`**、角速度变化率 **`2.14 rad/s²`**；对比 `cv_kf`（`0.643 m`）与 `gnss_only`（`0.281 m`, `8.03 rad/s²`） |
| **E06 延迟闭环** | 200ms GNSS 延迟下的闭环轨迹跟踪 | 忽略延迟 `0.370 m` → 历史回滚重放补偿 **`0.218 m`**（降低 **41.1%**） |
| **E07 / E07_ext 实测** | NCLT `2012-01-08` & `2012-01-15` 跨日期回放 | 跨日期 `winD` `ekf 2.91 m`（优于 `cv_kf 3.44 m`）；`winA` 防锁死将 EKF 从 `241.51 m` 压至 **`10.42 m`** (-95.7%)；模拟 5s 失锁全部恢复 |
| **E08 跨平台校验** | Python / MATLAB / Simulink / C++17+Eigen | **MATLAB EKF `1.776e-15`**、**Simulink `2.083e-12 m`**、**C++17/Eigen CI 实机编译比对 `< 1e-9`**（四端全 **`PASS`**） |
| **E11 鲁棒/轮速融合** | Huber IRLS + 自适应 `R` + 轮速/NHC + KVH | NCLT `winB` RMSE **`2.81 m`**（较 `raw_gps 4.90 m` 降低 **42.7%**）；15s 实测失锁末端误差 **`10.18 m`**（较无轮速 `31.46 m` 降低 **67.6%**） |
| **E12 故障闭环 & MPC** | 离散 LTV-MPC + 失锁/野值/复合故障闭环 | `huber_wheel_nhc_ekf` 将 10s 失锁走廊越界率从 `40%` 压至 **`0%`**，复合故障跟踪 RMSE 从 `2.25 m` 降至 **`0.405 m`**；`LTV-MPC` 角速度变化率较 `LQR` 降低 **83.6%**（`0%` 饱和，单步 **`1.02 ms`**） |
| **E13 三维 15 维 ESKF** | 免外部姿态真值 + 天线杆臂补偿 + 3D NHC | $SO(3)$ 雅可比误差 **`~2e-10`**；坡道杆臂补偿 `1.05 → 0.36 m`（+3D NHC **`0.13 m`**）；**NCLT 彻底脱离外部 `roll/pitch`**，较无外援 2D-EKF 降低 **61%–71%**，`winB` (**`3.45 m`**) 与 `winC` (**`5.84 m`**) 均胜原始 GPS，在线自估计横滚/俯仰 **`1.17°~3.25°`** |

---

## 关键实验图览

<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E03/e03_outage5s_comparison.png" alt="E03 5s GNSS中断融合对比" width="100%"/>
      <br/><sub><b>E03</b>：5s GNSS 中断下 GNSS Only / CV-KF / EKF 轨迹与误差对比</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E04/e04_heatmap_rmse.png" alt="E04 1920次多工况性能热力图" width="100%"/>
      <br/><sub><b>E04</b>：1920 次独立测试集多工况平均 RMSE 热力图</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E06/e06_group1_feedback_closedloop.png" alt="E06 真闭环跟踪对比" width="100%"/>
      <br/><sub><b>E06</b>：不同定位反馈方式下的真实单轮车闭环跟踪误差</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E08/e08_simulink_vs_python.png" alt="E08 Simulink 与 Python 一致性校验" width="100%"/>
      <br/><sub><b>E08</b>：Simulink vs Python 真闭环逐周期误差（最大 2.08e-12 m）</sub>
    </td>
  </tr>
</table>

---

## 系统架构

```text
configs/               仿真、传感器、滤波器、控制器配置与测试追踪矩阵 (RTM)
src/
  simulation/          ENU/FLU 二维轨迹生成与精确圆弧离散 Unicycle 被控对象
  sensors/             GNSS (配对噪声/延迟/中断/野值) 与 IMU 误差模型
  preprocessing/       时间戳乱序重排、重复帧与缺失值清洗
  estimation/          GNSS ZOH、CV-KF、8维鲁棒自适应 EKF 与 3D 15维 ESKF (含杆臂与3D NHC)
  identification/      纯延迟 / FOPDT / ARX / FIR 系统辨识与残差诊断
  control/             离散 PID、Pure Pursuit、LQR 与带预瞄走廊约束的 LTV-MPC
  datasets/            NCLT 公开数据集读取、ENU/NED 转换与三维姿态评估
  evaluation/          统一指标计算 (RMSE / P95 / 漂移 / 恢复时间 / NIS)
experiments/E01..E13/  分阶段可复现实验脚本与自动化评价平台
cpp/ matlab/ simulink/ C++17/Eigen 与 MATLAB/Simulink 跨平台对照代码
tests/                 pytest 自动化回归测试 (22 项全部通过)
docs/ reports/         中文技术报告、数学推导、失败案例分析与面试复盘
```

---

## 快速开始

```powershell
# 1. 运行自动化单元测试
python -m pytest -v

# 2. 按阶段复现实验
python run.py --stage E01   # GNSS 基线复现
python run.py --stage E02   # IMU 误差建模与漂移分析
python run.py --stage E03   # KF/EKF 融合与延迟补偿
python run.py --stage E04   # 1920 次独立测试集鲁棒性矩阵
python run.py --stage E05   # 定位系统动态特性与延迟辨识
python run.py --stage E06   # 离散控制器与真闭环验证
python run.py --stage E11   # NCLT 鲁棒/自适应/轮速NHC/KVH 进阶融合
python run.py --stage E12   # 故障工况闭环 + 离散 LTV-MPC 验证
python run.py --stage E13   # 3D 15维 ESKF + 杆臂补偿 + 免外部姿态 NCLT 验证
python run.py --stage E09   # 汇总报告与需求追踪矩阵 (RTM)
```

> 详细复现步骤（含 NCLT 轻量数据获取与 C++ 编译说明）见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

---

## 文档导航

- 综合技术报告：[docs/REPORT.md](docs/REPORT.md)
- 数学推导与参数依据：[docs/MATH_DERIVATIONS.md](docs/MATH_DERIVATIONS.md)
- 第一阶段报告（E00–E04）：[reports/FIRST_ROUND_REPORT.md](reports/FIRST_ROUND_REPORT.md)
- 第二阶段报告（E05–E06）：[reports/E05_E06_REPORT.md](reports/E05_E06_REPORT.md)
- 故障与边界案例分析：[docs/FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md)
- 自动化验收汇总（RTM）：[reports/E09_AUTO_REPORT.md](reports/E09_AUTO_REPORT.md)
- 评价指标定义：[docs/METRICS.md](docs/METRICS.md)
- 开源协议：[MIT License](LICENSE)

---

## 当前工程边界与后续演进

本项目现阶段已覆盖 **二维/三维状态估计（8 维 EKF → 15 维 ESKF）、系统动态辨识、离散闭环控制（PID / Pure Pursuit / LQR / LTV-MPC）与 NCLT 公开实测数据回放**，后续可继续向以下方向演进：

- **可观测性与平滑后端**：开展分段线性化可观测性矩阵奇异值定量分析，并扩展 RTS 固定区间平滑与滑动窗口因子图优化（IMU 预积分）。
- **三维动力学闭环**：补充轮胎滑移与执行器二阶动态特性，将 15 维 3D-ESKF 与三维坡道 MPC 进一步闭合联调。
- **跨平台验证**：**Python、MATLAB R2021b、Simulink 与 C++17/Eigen（GitHub Actions `ubuntu-latest`）四端数值一致性已全部通过校验**（误差 `1e-10 ~ 1e-15`）。
- **实测与真机扩展**：计划补充更多 NCLT 日期与 KITTI/EuRoC 数据集交叉验证，并结合硬件时间同步（PPS/PTP）开展真机闭环测试。
