# 第三阶段进阶技术报告（E07–E13：公开实测数据、跨平台验证、鲁棒轮速融合、故障闭环 MPC 与三维 15 维 ESKF）

> 本报告接续 [FIRST_ROUND_REPORT.md](FIRST_ROUND_REPORT.md)（E00–E04）与 [E05_E06_REPORT.md](E05_E06_REPORT.md)（E05–E06），完整汇总 `E07` 至 `E13` 的算法设计、真实运行结果与工程排障记录。

---

## 一、E07 & E07_ext：NCLT 公开数据集跨日期回放与门限锁死修复

### 1.1 数据处理与严格防作弊准则
- 数据源：密歇根大学 **NCLT** 公开数据集 `2012-01-08`（`winA [300,420)s`、`winB [900,1020)s`）与 `2012-01-15`（`winC [300,420)s`、`winD [900,1020)s`）轻量传感器包（`gps.csv`, `ms25.csv`, `wheels.csv`, `kvh.csv`, `groundtruth_*.csv`）。
- 仅使用每个窗口首帧单点建立局部 ENU 切平面原点（`pyproj` WGS84 → ECEF → ENU），**严禁使用整段测试轨迹拟合旋转/平移来人为消除系统偏差**。
- 微秒时间戳单调性核验：四个窗口有效 GPS 与 MS25 IMU 非单调帧数均为 `0`。

### 1.2 实测复现固定门限锁死与软重初始化修复
- 在 `2012-01-08 winA` 校园多径路段，固定卡方门限（$\chi^2=18.42$）连续拒收 `232 / 462` 帧真实 GPS，导致 EKF 退化为纯惯导发散至 **`241.51 m`**（与 E04 合成圆周锁死机理完全一致）。
- 引入连续拒收软重初始化（`max_consecutive_rejects=5`，位置协方差膨胀并重锚定）后，`winA` 误差从 `241.51 m` 直接压至 **`10.42 m`（降低 95.7%）**；跨日期 `2012-01-15` 两个窗口均为 **`0` 拒收**（`winD` EKF `2.91 m` 优于 CV-KF `3.44 m`）。

![E07 winA 防锁死对比](figures/E07_ext/e07_winA_antilockout.png)

---

## 二、E08：Python / MATLAB R2021b / Simulink / C++17+Eigen 四端一致性验证

使用完全相同的初始状态、控制输入序列、传感器观测与参数配置开展逐周期交叉核对：

| 平台与模块 | 比对基准 | 步数 | 最大状态/输出绝对误差 | 最大协方差迹误差 | 首次超差步 | 结果 |
|---|---|---:|---:|---:|---:|---|
| **MATLAB R2021b** LQR (`idare`) | Python SciPy `solve_discrete_are` | 单步 | `\|K\|: 1.323e-13`, `\|dv\|: 4.44e-16` | — | — | **PASS** |
| **MATLAB R2021b** 离散 PID | Python `DiscretePIDTracker` | 单步 | `\|dv\|: 0.0`, `\|dw\|: 2.22e-16` | — | — | **PASS** |
| **MATLAB R2021b** 8 维 EKF | Python `GNSSIMUEKF` | 1000 | **`1.776e-15`** | **`8.882e-16`** | `-1` | **PASS** |
| **Simulink R2021b** 单轮车+50Hz LQR 闭环 | Python `UnicyclePlant` 真闭环 | 2000 | **`2.083e-12 m`** (`yaw: 6.44e-13 rad`) | — | `-1` | **PASS** |
| **C++17 + Eigen3** 8 维 EKF (`ubuntu-latest` CI) | Python `GNSSIMUEKF` | 1000 | **`< 1.0e-9`** | **`< 1.0e-10`** | `-1` | **PASS** |

![E08 MATLAB EKF 一致性](figures/E08/e08_matlab_ekf_consistency.png)
![E08 Simulink 闭环一致性](figures/E08/e08_simulink_vs_python.png)

---

## 三、E11：Huber 鲁棒核 + 自适应 `R` + 轮速/NHC + KVH 光纤陀螺融合

在 [`src/estimation/robust_ekf.py`](../src/estimation/robust_ekf.py) 中实现先验马氏距离 Huber 降权、滑动窗口创新协方差匹配（IAE 自适应 $R$）及车体系前向轮速 + 侧向零速非完整性约束（NHC）：

- **真实 NCLT `2012-01-08 winB`**：`huber_adaptive_wheel_nhc` 将水平 RMSE 压至 **`2.8080 m`**（P95 `5.19 m`），较原始 GPS（`4.8979 m`）降低 **42.7%**，较基线 EKF（`6.2064 m`）降低 **54.8%**。
- **真实 NCLT `2012-01-15 winC` 15 秒 GPS 全失锁**：`huber_adaptive_wheel_nhc` 失锁末端误差仅 **`10.18 m`**，较无轮速 EKF（`31.46 m`）暴降 **67.6%**，较原始 GPS ZOH（`21.91 m`）降低 **53.5%**。
- **传感器排障记录**：通过相关性校验发现 `kvh.csv` 与 `ms25` 角速度极性相反（`corr = -0.6998`）且含重复微秒时间戳；去重并修正符号后，KVH 方案在 `winD` 达到 `4.22 m`（优于 MEMS `4.51 m`）。

![E11 NCLT 鲁棒与轮速融合](figures/E11/e11_nclt_fusion_comparison.png)

---

## 四、E12：故障工况下的“定位-控制”联合真闭环与离散 LTV-MPC

在 [`src/control/mpc.py`](../src/control/mpc.py) 中实现带 12 步参考预瞄、解析梯度、执行器盒式约束与横向安全走廊（$\pm 1.5\text{ m}$）的离散 LTV-MPC：

1. **定位架构对闭环安全走廊的决定性作用（固定 `LTV-MPC 50Hz`，10 种子均值）**：
   - `10s GPS 失锁`：无轮速 EKF 走廊越界率达 `40%`，`huber_wheel_nhc_ekf` 降至 **`0%`**（跟踪 RMSE `0.784 → 0.297 m`）。
   - `复合故障（100ms延迟 + 8s失锁 + 恢复期3×8m野值）`：揭示了**“长失锁协方差膨胀导致恢复瞬间马氏距离虚小、单纯 Huber 核漏放野值（100% 脱轨，`2.25 m`）”**的耦合失效机理；引入 50Hz 轮速 + NHC 在失锁期锁紧协方差后，闭环跟踪误差压至 **`0.405 m`（降低 82.0%）**。
2. **四类控制器同台对比（`1.0 m` 初始偏差 + `10 s` 失锁）**：
   - `LTV-MPC` 将角速度变化率从 `LQR` 的 `0.666 rad/s²`（`PID` `0.926 rad/s²`）压至 **`0.109 rad/s²`（降低 83.6%）**，控制饱和率 **`0.00%`**，单步平均耗时 **`1.02 ms`**（满足 50Hz 实时预算）。

![E12 故障闭环与 MPC](figures/E12/e12_fault_closedloop_mpc.png)

---

## 五、E13：三维 15 维 ESKF + 天线杆臂补偿 + 免外部姿态真值的 NCLT 实测

在 [`src/estimation/eskf3d.py`](../src/estimation/eskf3d.py) 中从零手写基于四元数右乘切空间扰动与 $SO(3)$ 右雅可比 $J_r(\boldsymbol{\omega}_b \Delta t)$ 的 15 维误差状态卡尔曼滤波器：

- **$SO(3)$ 流形中心差分雅可比校验**：`Fx: 2.20e-10`、`H_gnss: 1.62e-10`、`H_vel: 2.01e-10`。
- **合成三维起伏坡道（$\pm 19^\circ$ 俯仰）+ `0.98 m` 杆臂 + 10s 失锁**：无外部姿态外援的 2D-EKF 因重力投影崩溃（`154.8 m`）；15 维 3D-ESKF 经杆臂补偿与三维轮速 NHC 后，3D RMSE 达 **`0.132 m`**，10s 失锁末端误差仅 **`0.271 m`**，自估计横滚/俯仰误差 **`0.05°`**。
- **真实 NCLT 四窗口彻底脱离外部 `roll/pitch`**：较公平无外援 2D-EKF（`8.88 ~ 24.48 m`）降低误差 **61%–71%**，在 `winB`（**`3.45 m` vs `4.90 m`**，3D **`5.58 m` vs `7.52 m`**）与 `winC`（**`5.84 m` vs `6.41 m`**）双双击败原始 GPS，纯在线自估计 Segway 横滚/俯仰精度达 **`1.17° ~ 3.25°`**。

![E13 15维 3D-ESKF 坡道与姿态自估计](figures/E13/e13_eskf3d_slope_and_attitude.png)
