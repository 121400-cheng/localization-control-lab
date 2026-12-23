# localization-control-lab

**面向移动机器人的多源融合定位（2D-EKF / 3D 15维 ESKF）、系统动态辨识与离散闭环控制（PID / PP / LQR / LTV-MPC）研究平台**

[![CI](https://github.com/121400-cheng/localization-control-lab/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](#快速开始)
[![C++17 / Eigen3](https://img.shields.io/badge/C%2B%2B17-Eigen3-00599C.svg)](cpp/)
[![MATLAB / Simulink](https://img.shields.io/badge/MATLAB%20%2F%20Simulink-R2021b-e16737.svg)](simulink/)
[![Pytest](https://img.shields.io/badge/pytest-22%20passed-brightgreen.svg)](tests/)
[![RTM](https://img.shields.io/badge/RTM-17%2F17%20PASS-success.svg)](reports/E09_AUTO_REPORT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

本项目从零构建了一套完整的**机器人状态估计与闭环控制工程研究体系**，打通 **“传感器误差建模 → 手写 2D/3D 状态估计 → 动态滞后辨识 → 离散真闭环控制与 LTV-MPC → NCLT 公开实测数据跨日期验证 → 四语言数值一致性校验与 CI 自动化测试”** 全链路，所有核心滤波器、辨识器与控制器均独立手写实现并配有严格的数学推导与回归单测。

---

## 目录

1. [核心技术亮点](#1-核心技术亮点)
2. [端到端系统架构](#2-端到端系统架构)
3. [核心数学模型速览](#3-核心数学模型速览)
4. [全阶段实验矩阵与量化结果总表（E00–E13）](#4-全阶段实验矩阵与量化结果总表e00e13)
5. [核心实验图集（分板块展示）](#5-核心实验图集分板块展示)
6. [跨平台工程实现与数值一致性（Python / MATLAB / Simulink / C++17）](#6-跨平台工程实现与数值一致性python--matlab--simulink--c17)
7. [仓库目录结构与快速复现](#7-仓库目录结构与快速复现)
8. [完整文档导航](#8-完整文档导航)
9. [工程边界与后续演进](#9-工程边界与后续演进)

---

## 1. 核心技术亮点

- **手写 2D → 3D 状态估计演进体系**：不调用任何现成滤波库，从零实现常速度 `CV-KF`、8 维 `GNSS/IMU EKF`（含历史状态缓存回滚重放延迟补偿）、鲁棒自适应 `Huber + IAE + 轮速/NHC EKF`，直至 **15 维三维误差状态卡尔曼滤波（3D-ESKF，含四元数右乘切空间更新、$SO(3)$ 右雅可比 $J_r$、GNSS 天线杆臂外参补偿 $\mathbf{l}^b$ 与静止重力自对准）**；全部解析雅可比通过中心差分校验（最大误差 **`1.6e-10 ~ 7.5e-10`**）。
- **大规模严格隔离与故障机制剖析**：在严格隔离的独立测试集上完成 **1920 次**配对噪声鲁棒性矩阵测试；定量复现并修复了**“固定卡方门限锁死级联发散”**与**“长失锁协方差膨胀导致恢复期 Huber 核漏放多径野值”**两类真实工程失效模式。
- **动态辨识与“定位-控制”耦合机理验证**：实现纯延迟 / FOPDT / ARX / FIR 四类辨识模型拆分四类延迟；在独立推动的单轮车真闭环仿真中，用实测数据证伪“定位 RMSE 降低必然改善控制”——揭示了**低频滤波相位滞后会使真实闭环跟踪误差恶化 2.29 倍**，并设计带预瞄走廊约束的**离散 LTV-MPC** 将角速度变化率降低 **83.6%**、10s 失锁安全走廊越界率从 `40%` 压至 **`0%`**。
- **NCLT 公开实测数据集跨日期闭环验证**：基于密歇根大学 **NCLT (`2012-01-08` & `2012-01-15`)** 真实 GPS、MS25 MEMS IMU、KVH 光纤陀螺与轮速计数据完成跨日期验证；升级至 15 维 3D-ESKF 后**彻底摆脱对外部参考 `roll/pitch` 的依赖**，在多个真实窗口击败原始 GPS，纯在线自估计横滚/俯仰精度达 **`1.17° ~ 3.25°`**。
- **四端跨语言机器精度对齐与自动化测试平台**：同一套算法与测试基准在 **Python、MATLAB R2021b、Simulink R2021b 与 C++17/Eigen3（GitHub Actions `ubuntu-latest` 自动编译）** 四端完成逐周期比对（误差 **`1.8e-15 ~ 2.1e-12`**），配套 **22 项 `pytest`** 与 **17/17 `PASS`** 需求追踪矩阵 (RTM)。

---

## 2. 端到端系统架构

```mermaid
flowchart LR
    subgraph Sensors["传感器与数据源"]
        S1["合成 2D/3D 运动学真值<br/>(6类平面 + 三维起伏坡道)"]
        S2["误差与故障注入模型<br/>(延迟 / 5-15s失锁 / 8m多径野值)"]
        S3["NCLT 公开实测数据集<br/>(GPS / MS25 / Wheels / KVH)"]
    end

    subgraph Pre["预处理与时间同步"]
        P1["微秒时间戳单调性核验<br/>乱序重排 / 去重 / 缺失过滤"]
        P2["WGS84 -> ENU (pyproj)<br/>NED/FRD -> ENU/FLU"]
    end

    subgraph Est["手写状态估计器库"]
        E1["GNSS ZOH / CV-KF"]
        E2["2D 8维松耦合 EKF<br/>(历史缓存回滚重放延迟补偿)"]
        E3["鲁棒自适应 EKF<br/>(Huber + IAE自适应R + 轮速NHC)"]
        E4["3D 15维 ESKF<br/>(SO(3)右雅可比 + 杆臂补偿 + 重力自对准)"]
    end

    subgraph SysID_Ctrl["动态辨识与真闭环控制"]
        I1["SISO 动态特性辨识<br/>(Pure Delay / FOPDT / ARX / FIR)"]
        C1["离散 PID / Pure Pursuit / LQR"]
        C2["离散 LTV-MPC<br/>(12步预瞄 + 盒式饱和 + 安全走廊)"]
        U1["独立二维单轮车对象<br/>(100Hz 精确圆弧离散)"]
    end

    subgraph Eval["跨平台与自动化验收"]
        V1["MATLAB / Simulink R2021b<br/>C++17 / Eigen3 (CI云端编译)"]
        V2["17/17 RTM 追踪矩阵<br/>22项 pytest + 自动报告生成"]
    end

    S1 & S2 & S3 --> P1 --> P2 --> E1 & E2 & E3 & E4
    E1 & E2 & E3 --> I1
    E1 & E2 & E3 --> C1 & C2 --> U1
    U1 -. "真实轨迹在线生成传感器流" .-> S2
    E2 & C1 --> V1
    E1 & E2 & E3 & E4 & I1 & C2 --> V2
```

---

## 3. 核心数学模型速览

1. **三维 15 维误差状态卡尔曼滤波（`E13`, [`src/estimation/eskf3d.py`](src/estimation/eskf3d.py)）**
   - **标称状态**：$\mathbf{x} = [\mathbf{p}^T, \mathbf{v}^T, \mathbf{q}^T, \mathbf{b}_a^T, \mathbf{b}_g^T]^T$（ENU 位置/速度、Hamilton 四元数 $R_{wb}(\mathbf{q})$、三轴加计/陀螺零偏）；**切空间误差状态**：$\delta\mathbf{x} = [\delta\mathbf{p}^T, \delta\mathbf{v}^T, \delta\boldsymbol{\theta}^T, \delta\mathbf{b}_a^T, \delta\mathbf{b}_g^T]^T \in \mathbb{R}^{15}$，右乘局部扰动 $R_{\text{true}} = R(\mathbf{q})\,\mathrm{Exp}(\delta\boldsymbol{\theta})$。
   - **含天线杆臂外参的 GNSS 观测与三维轮速/NHC 观测**：

$$\mathbf{h}_{\text{gnss}}(\mathbf{x}) = \mathbf{p} + R(\mathbf{q})\mathbf{l}^b, \quad H_{\text{gnss}} = \begin{bmatrix} I_3 & \mathbf{0} & -R[\mathbf{l}^b]_\times & \mathbf{0} & \mathbf{0} \end{bmatrix}$$

$$\mathbf{h}_{\text{vel}}(\mathbf{x}) = R(\mathbf{q})^T \mathbf{v} = \begin{bmatrix} v_{\text{wheel}} \\ 0 \\ 0 \end{bmatrix}, \quad H_{\text{vel}} = \begin{bmatrix} \mathbf{0} & R^T & [R^T\mathbf{v}]_\times & \mathbf{0} & \mathbf{0} \end{bmatrix}$$

2. **离散 LTV-MPC 轨迹跟踪与安全走廊控制（`E12`, [`src/control/mpc.py`](src/control/mpc.py)）**
   - 围绕未来 $N_p=12$ 步参考轨迹 $(v_{r,k}, \omega_{r,k})$ 线性化切线系误差 $\mathbf{e}_k = [e_{x,k}, e_{y,k}, e_{\psi,k}]^T$，展开稠密预测 $\mathbf{E} = \Phi \mathbf{e}_0 + \Gamma \Delta\mathbf{U}$，求解带解析梯度与盒式执行器饱和的有界规划：

$$\min_{\Delta\mathbf{U}} \; \frac{1}{2}\mathbf{E}^T \bar{Q}\mathbf{E} + \frac{1}{2}\Delta\mathbf{U}^T \bar{R}\Delta\mathbf{U} + \frac{1}{2}(D\Delta\mathbf{U})^T \bar{R}_{\Delta}(D\Delta\mathbf{U}) + \frac{\rho}{2}\sum_{k=1}^{N_p}\max\!\left(0,\, |e_{y,k}| - e_{y,\lim}\right)^2$$

> 完整推导（含 2D 8 维 EKF 雅可比、Joseph 协方差更新、NIS 卡方检验与回滚重放机制）见 [docs/MATH_DERIVATIONS.md](docs/MATH_DERIVATIONS.md)。

---

## 4. 全阶段实验矩阵与量化结果总表（E00–E13）

| 阶段 | 实验主题 | 数据/环境类型 | 核心量化指标与结论 |
|---|---|---|---|
| **E00** | 环境审计与测试规范 | 工具链与规范 | Python 3.11 独立虚拟环境、MATLAB/Simulink R2021b 与 GitHub Actions C++17/Eigen 就绪；建立结构化测试用例库 |
| **E01** | GNSS 零阶保持基线复现 | 合成仿真 (10种子) | 四工况均值 RMSE：A `0.7302 m` / B `0.7761 m` / C `1.6665 m` / D `1.7235 m`（与参考基线最大偏差 **`4.6e-5 m`**） |
| **E02** | IMU 误差建模与纯惯导漂移 | 合成仿真 (6场景) | 60s 带零偏+随机游走末端漂移：静止 `50.01 m`、S 形 `47.48 m`、圆周 `8.10 m`（定量验证旋转对固定加计零偏的周期抵消效应） |
| **E03** | 手写 KF/EKF 融合与延迟补偿 | 合成仿真 (开发集) | 雅可比中心差分误差 **`7.484e-10`**；S 形 EKF RMSE **`0.2195 m`**（较 GNSS 降 **69.9%**，NIS 均值 **`1.9858`**）；100ms 延迟回滚重放 `0.2584 → 0.2254 m` |
| **E04** | 1920 次多工况鲁棒性矩阵 | 合成仿真 (独立测试集) | **`1920/1920`** 运行完成；EKF `3×8m` 野值工况 **`0.2227 m`**（检出率 **100%**，误拒率 `~0.1%`，恢复率 **100%**，单步 **`0.048 ms`**）；捕获 `CV-KF` 圆周门限锁死 (`62.30 m`) |
| **E04_fix** | 防门限锁死软重初始化 | 合成仿真 (独立测试集) | 连续拒收协方差膨胀重置 (`N=5`) 将 `CV-KF` 圆周从 `62.30 m` 压至 **`1.65 m` (-97.4%)**，启停 `7.30 → 1.28 m` (-82.5%)，`EKF` 零退化 |
| **E05** | 定位系统动态特性与延迟辨识 | 系统辨识 (训/验/测隔离) | 纯延迟自检精确命中 `0/50/100/200 ms`；`ARX(1,4,15)` 一步 FIT **`97.79%`**；证实小 $Q$ 强滤波导致相位滞后超 `500 ms`，而 EKF 延迟补偿保持零等效滞后 |
| **E06** | 离散控制器与真闭环耦合验证 | 独立对象真闭环仿真 | **核心发现**：`cv_kf` 定位更准 (`0.689 vs 0.775 m`) 但因相位滞后使**真实闭环跟踪误差恶化 2.29 倍 (`0.643 vs 0.281 m`)**；EKF 达 **`0.206 m`** 且 `200ms` 延迟补偿 `0.370 → 0.218 m` |
| **E07 / ext** | NCLT 公开实测数据跨日期回放 | 公开实测 (`01-08` & `01-15`) | 复现 `winA` 固定门限锁死并通过软重初始化从 `241.51 m` 压至 **`10.42 m` (-95.7%)**；跨日期 `2012-01-15` 零拒收（`winD` EKF `2.91 m` 优于 `CV-KF 3.44 m`） |
| **E08** | 四语言跨平台数值一致性校验 | Python / MATLAB / Simulink / C++ | MATLAB EKF 1000 步误差 **`1.776e-15`**；Simulink 2000 步真闭环误差 **`2.083e-12 m`**；C++17/Eigen 云端 CI 编译比对 **`< 1e-9`**（四端全 **PASS**） |
| **E09 / E10** | 自动化评价平台与 CI 交付体系 | 工程测试与 CI | 需求追踪矩阵 RTM **`17/17 PASS, 0 BLOCKED`**；`pytest` **22 项全通过**；自动生成 Markdown/JSON 验收汇总 |
| **E11** | Huber + 自适应 `R` + 轮速/NHC + KVH | 公开实测 + 15s 全失锁 | NCLT `winB` RMSE **`2.81 m`**（较原始 GPS `4.90 m` 降 **42.7%**）；15s 实测 GPS 全失锁末端误差从 `31.46 m` 压至 **`10.18 m` (-67.6%)**；修正 `kvh.csv` 极性与重复帧 |
| **E12** | 故障闭环与离散 LTV-MPC 控制 | 独立对象故障真闭环 | `huber_wheel_nhc_ekf` 将 10s 失锁安全走廊越界率从 `40%` 压至 **`0%`**，复合故障跟踪 `2.25 → 0.405 m` (-82%)；`LTV-MPC` 角速度变化率较 `LQR` 降 **83.6%**（`0%` 饱和，单步 **`1.02 ms`**） |
| **E13** | **三维 15 维 ESKF + 杆臂补偿** | 三维坡道 + 免外援 NCLT | $SO(3)$ 雅可比误差 **`~2e-10`**；三维坡道杆臂补偿 `1.05 → 0.36 m`（+3D NHC **`0.13 m`**）；**NCLT 彻底脱离外部 `roll/pitch`**，较无外援 2D-EKF 降 **61%–71%**，`winB` (**`3.45 m`**) 与 `winC` (**`5.84 m`**) 均胜原始 GPS，自估计姿态 **`1.17°~3.25°`** |

---

## 5. 核心实验图集（分板块展示）

### 5.1 状态估计、一致性检验与大规模鲁棒性矩阵（E02–E04）

<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E03/e03_outage5s_comparison.png" alt="E03 5s GNSS中断融合对比" width="100%"/>
      <br/><sub><b>E03</b>：5s GNSS 失锁下 GNSS Only / CV-KF / EKF 轨迹与位置误差对比</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E03/e03_ekf_bias_and_nis.png" alt="E03 EKF 零偏估计与 NIS 一致性" width="100%"/>
      <br/><sub><b>E03</b>：EKF 加计/陀螺零偏在线收敛与 NIS 卡方一致性检验（95% 内占比 94.7%）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E04/e04_heatmap_rmse.png" alt="E04 1920次多工况性能热力图" width="100%"/>
      <br/><sub><b>E04</b>：1920 次独立测试集（4 轨迹 × 6 工况 × 20 种子）平均 RMSE 热力图</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E04_fix/e04_antilockout_comparison.png" alt="E04_fix 防门限锁死对比" width="100%"/>
      <br/><sub><b>E04_fix</b>：连续拒收软重初始化消除圆周/启停工况门限锁死发散（62.30m → 1.65m）</sub>
    </td>
  </tr>
</table>

### 5.2 系统动态滞后辨识与跨平台机器精度一致性（E05 & E08）

<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E05/e05_delay_vs_equiv_lag.png" alt="E05 注入延迟与等效动态滞后" width="100%"/>
      <br/><sub><b>E05</b>：不同滤波链路的注入通信延迟 vs 辨识等效动态滞后对比</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E08/e08_matlab_ekf_consistency.png" alt="E08 MATLAB vs Python EKF 一致性" width="100%"/>
      <br/><sub><b>E08</b>：MATLAB R2021b vs Python 8 维 EKF 1000 步逐周期误差（最大 1.78e-15）</sub>
    </td>
  </tr>
</table>

### 5.3 真闭环轨迹跟踪耦合规律与故障工况 LTV-MPC（E06 & E12）

<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E06/e06_group1_feedback_closedloop.png" alt="E06 真闭环跟踪对比" width="100%"/>
      <br/><sub><b>E06</b>：不同定位反馈下的真实单轮车闭环轨迹与横向误差（证伪“定位准=控制好”）</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E12/e12_fault_closedloop_mpc.png" alt="E12 复合故障闭环与 LTV-MPC" width="100%"/>
      <br/><sub><b>E12</b>：复合故障（延迟+失锁+恢复期野值）下轮速 NHC 护航与四类控制器（含 LTV-MPC）对比</sub>
    </td>
  </tr>
</table>

### 5.4 NCLT 公开实测多源融合与三维 15 维 ESKF 姿态自估计（E11 & E13）

<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E11/e11_nclt_fusion_comparison.png" alt="E11 NCLT 轮速NHC与15s失锁对比" width="100%"/>
      <br/><sub><b>E11</b>：NCLT 真实数据多方案融合与 15s GPS 全失锁抗漂移对比（末端误差降 67.6%）</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E13/e13_eskf3d_slope_and_attitude.png" alt="E13 15维 3D-ESKF 坡道杆臂与姿态自估计" width="100%"/>
      <br/><sub><b>E13</b>：15 维 3D-ESKF 在 ±19° 起伏坡道 + 0.98m 杆臂下的定位误差与纯在线 Roll/Pitch 自估计</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>点击展开查看其余阶段实验图表（E01 / E02 / E04 / E05 / E06 / E07 / E08）</b></summary>
<br/>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E01/e01_rmse_comparison.png" alt="E01 基线复现" width="100%"/>
      <br/><sub><b>E01</b>：GNSS 四工况 10 种子 RMSE 与参考基线精确复现对比</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E02/e02_drift_growth.png" alt="E02 纯惯导漂移增长" width="100%"/>
      <br/><sub><b>E02</b>：纯 IMU 捷联惯导位置/速度/航向漂移增长曲线</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E04/e04_boxplot_rmse.png" alt="E04 误差箱线图" width="100%"/>
      <br/><sub><b>E04</b>：独立测试集多工况定位误差箱线图</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E05/e05_chirp_validation.png" alt="E05 扫频验证" width="100%"/>
      <br/><sub><b>E05</b>：线性扫频验证集上 FOPDT 与 ARX 自由滚动预测对比</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/E06/e06_summary_4groups.png" alt="E06 四组闭环汇总" width="100%"/>
      <br/><sub><b>E06</b>：反馈源 / 控制器结构 / 控制频率 / 测量延迟四组闭环实验汇总</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/E08/e08_simulink_vs_python.png" alt="E08 Simulink vs Python" width="100%"/>
      <br/><sub><b>E08</b>：Simulink R2021b vs Python 2000 步真闭环逐周期误差（最大 2.08e-12 m）</sub>
    </td>
  </tr>
</table>
</details>

---

## 6. 跨平台工程实现与数值一致性（Python / MATLAB / Simulink / C++17）

| 实现端 | 源码位置 | 覆盖算法 | 与 Python 金标准最大绝对误差 | 验证方式 |
|---|---|---|---:|---|
| **Python 3.11** | [`src/`](src/) | ZOH / CV-KF / 8D-EKF / Huber-IAE-NHC / **15D-ESKF** / SysID / PID / PP / LQR / **LTV-MPC** | 基准 (`0.0`) | 本地 & GitHub Actions `pytest` (`22 passed`) |
| **MATLAB R2021b** | [`matlab/discrete_controllers_verify.m`](matlab/discrete_controllers_verify.m) | 8 维松耦合 EKF (1000 步) + 离散 LQR (`idare`) + 离散 PID | **`1.776e-15`** (`tr(P): 8.88e-16`) | 本机 MATLAB R2021b 无头批处理实测 **PASS** |
| **Simulink R2021b** | [`simulink/unicycle_closed_loop.slx`](simulink/unicycle_closed_loop.slx) | 100Hz 精确圆弧单轮车 + 50Hz 离散 LQR 真闭环跟踪 (2000 步) | **`2.083e-12 m`** (`yaw: 6.44e-13 rad`) | 本机 Simulink `FixedStepDiscrete` 实测 **PASS** |
| **C++17 + Eigen3** | [`cpp/ekf.hpp`](cpp/ekf.hpp), [`cpp/ekf.cpp`](cpp/ekf.cpp) | 8 维松耦合 EKF（含历史缓存回滚重放延迟补偿与防门限锁死） | **`< 1.0e-9`** (`tr(P) < 1.0e-10`) | GitHub Actions `ubuntu-latest` `g++` 编译实测 **PASS** |

---

## 7. 仓库目录结构与快速复现

```text
localization-control-lab/
├── configs/                 # YAML 参数配置 (simulation/sensor/kalman/controller/experiment) 与 RTM 追踪矩阵
├── src/
│   ├── simulation/          # ENU/FLU 6类平面轨迹、三维起伏坡道与精确圆弧离散 Unicycle 对象
│   ├── sensors/             # GNSS (严格配对噪声/延迟/中断/野值) 与 IMU 误差模型
│   ├── preprocessing/       # 微秒时间戳单调性检查、乱序重排、去重与缺失值清洗
│   ├── estimation/          # GNSS ZOH、CV-KF、8维 EKF、Huber/自适应R/轮速NHC EKF、3D 15维 ESKF
│   ├── identification/      # 纯延迟 / FOPDT / ARX / FIR 系统辨识与残差相关性诊断
│   ├── control/             # 离散 PID、Pure Pursuit、离散 LQR 与带预瞄走廊约束的 LTV-MPC
│   ├── datasets/            # NCLT 公开实测数据集读取、pyproj WGS84->ENU 与 NED/FRD 转换
│   └── evaluation/          # 统一评价指标 (RMSE / MAE / P95 / 失锁漂移 / 恢复时间 / NIS)
├── experiments/E01..E13/    # 分阶段可复现实验脚本与 E09 自动化汇总评价平台
├── cpp/                     # C++17 + Eigen3 EKF 工程实现与 CMake 构建配置
├── matlab/                  # MATLAB R2021b EKF 与离散控制器数值一致性核对脚本
├── simulink/                # Simulink R2021b 单轮车闭环模型 (.slx) 与自动建模校验脚本
├── tests/                   # 22 项 pytest 自动化回归测试（覆盖运动学、流形雅可比、PSD、鲁棒核、MPC）
├── docs/                    # 综合报告、数学推导、环境清单、指标定义、失败案例分析、复现指南与面试总册
├── reports/                 # 分阶段中文深度报告与全部 27 张实验高清图表 (reports/figures/)
└── run.py                   # 统一实验入口 CLI
```

### 快速开始

```powershell
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. 运行全部 22 项单元测试
.\.venv\Scripts\python.exe -m pytest -v

# 3. 通过统一 CLI 按阶段复现实验
.\.venv\Scripts\python.exe run.py --stage E01       # GNSS 四工况基线精确复现
.\.venv\Scripts\python.exe run.py --stage E02       # IMU 误差建模与 6 场景漂移分析
.\.venv\Scripts\python.exe run.py --stage E03       # 8维 EKF 融合、NIS 检验与 100ms 延迟补偿
.\.venv\Scripts\python.exe run.py --stage E04       # 1920 次独立测试集多工况鲁棒性矩阵
.\.venv\Scripts\python.exe run.py --stage E04_fix   # 连续拒收软重初始化防门限锁死验证
.\.venv\Scripts\python.exe run.py --stage E05       # 定位系统动态滞后与四类模型辨识
.\.venv\Scripts\python.exe run.py --stage E06       # 离散 PID / PP / LQR 真闭环耦合实验
.\.venv\Scripts\python.exe run.py --stage E07       # NCLT 2012-01-08 公开实测回放 (需先按 REPRODUCE.md 下载轻量 CSV)
.\.venv\Scripts\python.exe run.py --stage E07_ext   # NCLT 01-08 & 01-15 跨日期回放与失锁恢复测试
.\.venv\Scripts\python.exe run.py --stage E08       # 生成跨平台金标准基准并汇总一致性报告
.\.venv\Scripts\python.exe run.py --stage E11       # Huber + 自适应 R + 轮速/NHC + KVH 光纤陀螺融合
.\.venv\Scripts\python.exe run.py --stage E12       # 故障工况真闭环 + 离散 LTV-MPC 安全走廊控制
.\.venv\Scripts\python.exe run.py --stage E13       # 3D 15维 ESKF + 杆臂补偿 + 免外部姿态 NCLT 三维验证
.\.venv\Scripts\python.exe run.py --stage E09       # 刷新 17/17 RTM 需求追踪矩阵与自动化验收报告
```

> 含 NCLT 轻量传感器包下载命令、MATLAB/Simulink 批处理命令与 C++17/Eigen 编译命令的完整操作手册见 **[docs/REPRODUCE.md](docs/REPRODUCE.md)**。

---

## 8. 完整文档导航

| 文档类别 | 链接 | 内容说明 |
|---|---|---|
| **综合技术总报告** | [docs/REPORT.md](docs/REPORT.md) | `E00–E13` 全阶段实验结论与状态一页总览 |
| **数学推导与参数依据** | [docs/MATH_DERIVATIONS.md](docs/MATH_DERIVATIONS.md) | 坐标系变换、IMU 漂移解析解、CV-KF 与 8 维 EKF / Joseph 更新完整推导 |
| **第一阶段深度报告** | [reports/FIRST_ROUND_REPORT.md](reports/FIRST_ROUND_REPORT.md) | `E00–E04` 基线复现、1920 次测试矩阵与 5 大基础理论问题详解 |
| **第二阶段深度报告** | [reports/E05_E06_REPORT.md](reports/E05_E06_REPORT.md) | `E05–E06` 四类系统辨识模型、真闭环误差分离与 6 大耦合问题详解 |
| **第三阶段进阶报告** | [reports/E07_E13_ADVANCED_REPORT.md](reports/E07_E13_ADVANCED_REPORT.md) | `E07–E13` NCLT 跨日期实测、四语言机器精度校验、轮速 NHC、LTV-MPC 与 15 维 3D-ESKF |
| **故障与边界案例复盘** | [docs/FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md) | 门限锁死级联发散、长失锁协方差膨胀漏放野值、滤波滞后反噬闭环等真实案例剖析 |
| **自动化验收与 RTM** | [reports/E09_AUTO_REPORT.md](reports/E09_AUTO_REPORT.md) | `17/17 PASS` 需求追踪矩阵、测试用例编号与复现命令映射 |
| **环境、规范与运行日志** | [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) · [docs/TEST_PLAN.md](docs/TEST_PLAN.md) · [docs/METRICS.md](docs/METRICS.md) · [docs/RUN_LOG.md](docs/RUN_LOG.md) | 工具链版本、分层测试规范、全部指标数学定义与真实执行耗时日志 |
| **复现手册与技术答辩** | [docs/REPRODUCE.md](docs/REPRODUCE.md) · [docs/INTERVIEW.md](docs/INTERVIEW.md) | 跨平台一键复现步骤、项目技术脉络梳理与 20 道核心算法问答 |

---

## 9. 工程边界与后续演进

- **已覆盖范围**：二维/三维多源松耦合状态估计（ZOH / CV-KF / 8D-EKF / Huber-IAE-NHC / 15D-ESKF）、SISO 动态特性辨识、四类离散轨迹跟踪控制器（PID / Pure Pursuit / LQR / LTV-MPC）、NCLT 双日期多传感器实测验证以及 Python / MATLAB / Simulink / C++17 四端数值一致性闭环。
- **后续演进方向**：
  1. **可观测性与平滑后端**：补充各机动阶段分段线性化可观测性矩阵奇异值谱分析，并扩展 RTS 固定区间双向平滑与基于 IMU 预积分的滑动窗口因子图优化后端。
  2. **三维动力学与执行器建模**：引入电机/转向二阶动态滞后与轮地滑移力学，将 15 维 3D-ESKF 与三维坡道 MPC 进一步闭合联调。
  3. **多场景实测与真机同步**：扩展更多 NCLT 季节序列及 KITTI / EuRoC 公开数据集交叉评估，结合硬件 PPS/PTP 时间同步向嵌入式实车平台迁移。
