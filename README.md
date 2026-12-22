# localization-control-lab

**面向移动机器人的 GNSS/IMU 融合定位、系统辨识与离散闭环控制研究平台**

[![CI](https://github.com/121400-cheng/localization-control-lab/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

这是一个从零搭建的端到端机器人定位与控制离线研究项目，围绕 **“传感器误差建模 → 手写状态估计 → 动态特性辨识 → 真闭环轨迹跟踪 → 公开数据集验证 → 自动化测试”** 构建了完整的、可复现的实验链路。

---

## 项目亮点

- **独立手写核心算法**：不依赖现成滤波库，从零实现常速度 KF、8 维 GNSS/IMU 松耦合 EKF（Joseph 形式协方差更新、NIS 创新检验、卡方门限剔除、基于历史状态缓存回滚重放的延迟补偿），解析雅可比矩阵通过中心差分校验（最大误差 **`7.484e-10`**）。
- **大规模严格隔离评测**：完成 **1920 次**独立测试集鲁棒性矩阵实验（4 方法 × 4 轨迹 × 6 工况 × 20 种子，配对噪声、开发/测试集严格隔离），完整保留异常样本并定位典型失效机理。
- **揭示定位-控制耦合规律**：在独立推动的单轮车真闭环仿真中，定量证实了 **“定位 RMSE 降低并不等价于闭环控制变好”**——低频滤波相位滞后会直接恶化轨迹跟踪精度，而融合高频 IMU 预测的 EKF 与延迟补偿可兼顾低误差与平滑控制。
- **公开实测数据闭环验证**：基于密歇根大学 **NCLT (`2012-01-08`)** 真实传感器数据完成微秒时间戳校验、WGS84→ENU 坐标转换、NED/FRD→ENU/FLU 转换及三维姿态重力补偿回放。
- **工程化与可复现体系**：统一 CLI 入口、YAML 参数配置、12 项 `pytest` 单元测试、需求追踪矩阵 (RTM)、GitHub Actions CI 以及完整的 C++17/Eigen 与 MATLAB/Simulink 对照实现。

---

## 核心实验结果

| 模块 | 实验内容 | 关键量化指标 |
|---|---|---|
| **E01 基线复现** | 5Hz GNSS 零阶保持四工况（10 种子均值） | A `0.7302 m` / B `0.7761 m` / C `1.6665 m` / D `1.7235 m`（与参考基线偏差 **`< 5e-5 m`**） |
| **E03 KF/EKF 融合** | S 形轨迹（开发种子 `0~9`） | 正常工况 EKF RMSE **`0.2195 m`**（较 GNSS Only 降低 **69.9%**），NIS 均值 **`1.9858`**（95% 内占比 **`94.7%`**）；5s 失锁 **`0.2503 m`**（降低 **85.0%**） |
| **E03 延迟补偿** | 100ms 延迟下历史缓存回滚重放 | 忽略延迟 `0.2584 m` → 补偿后 **`0.2254 m`**（基本恢复无延迟精度） |
| **E04 鲁棒性矩阵** | 1920 次独立测试集（种子 `100~119`） | EKF 异常偏移工况 (`3×8m`) RMSE **`0.2227 m`**，检出率 **`100.0%`**，正常帧误拒率 **`~0.1%`**，失锁恢复率 **`100%`**；单步耗时 **`0.048 ms`** |
| **E05 动态辨识** | 纯延迟 / FOPDT / ARX / FIR 辨识 | 纯延迟自检精确命中 `0/50/100/200 ms`；`ARX(1,4,15)` 一步预测 FIT **`97.79%`**；定量拆分通信延迟、滤波滞后与计算耗时 |
| **E06 真闭环控制** | 固定 `LQR 50Hz` 对比定位反馈方式 | `EKF` 实现最佳综合表现：真实跟踪 RMSE **`0.206 m`**、角速度变化率 **`2.14 rad/s²`**；对比 `cv_kf`（`0.643 m`）与 `gnss_only`（`0.281 m`, `8.03 rad/s²`） |
| **E06 延迟闭环** | 200ms GNSS 延迟下的闭环轨迹跟踪 | 忽略延迟 `0.370 m` → 历史回滚重放补偿 **`0.218 m`**（降低 **41.1%**） |
| **E07 实测验证** | NCLT `2012-01-08` 双独立窗口回放 | 完成三维重力补偿与零非单调时间戳核验；`winB` 窗口 `raw_gps 4.90 m` / `cv_kf 5.85 m` / `ekf 6.21 m`（`0` 帧拒收） |

---

## 系统架构

```text
configs/               仿真、传感器、滤波器、控制器配置与测试追踪矩阵 (RTM)
src/
  simulation/          ENU/FLU 二维轨迹生成与精确圆弧离散 Unicycle 被控对象
  sensors/             GNSS (配对噪声/延迟/中断/野值) 与 IMU 误差模型
  preprocessing/       时间戳乱序重排、重复帧与缺失值清洗
  estimation/          GNSS ZOH、CV-KF 与 8 维松耦合 EKF (回滚重放延迟补偿)
  identification/      纯延迟 / FOPDT / ARX / FIR 系统辨识与残差诊断
  control/             离散 PID、Pure Pursuit 与基于 DARE 的离散 LQR
  datasets/            NCLT 公开数据集读取、ENU/NED 转换与三维重力补偿
  evaluation/          统一指标计算 (RMSE / P95 / 漂移 / 恢复时间 / NIS)
experiments/E01..E09/  分阶段可复现实验脚本与自动化评价平台
cpp/ matlab/ simulink/ C++17/Eigen 与 MATLAB/Simulink 跨平台对照代码
tests/                 pytest 自动化回归测试 (12 项全部通过)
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
- 评价指标定义：[docs/METRICS.md](docs/METRICS.md)

---

## 当前工程边界与后续演进

本项目现阶段聚焦于 **二维离线仿真、离散闭环验证与公开数据回放**，并已为后续工程化落地预留接口：

- **算法演进**：在现有固定 $\chi^2$ 门限基础上，进一步引入连续拒收计数触发的软重初始化与自适应 $Q/R$ 调整机制，提升极端机动与真实多径场景下的恢复鲁棒性（相关边界现象已归档于 [FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md)）。
- **模型升级**：从二维 8 维 EKF 扩展至三维 15 维 ESKF，显式建模天线杆臂外参、轮胎滑移与执行器动态特性。
- **跨平台验证**：`cpp/`（C++17 + Eigen）、`matlab/` 与 `simulink/` 对照实现及 Python 金标准基准已就绪，后续可在配备相应编译/仿真工具链的环境中完成逐周期数值一致性核对与实时性基准测试。
- **实测与真机扩展**：计划补充更多 NCLT 日期与 KITTI/EuRoC 数据集交叉验证，并结合硬件时间同步（PPS/PTP）开展真机闭环测试。
