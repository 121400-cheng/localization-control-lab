# 定位算法数学推导与参数设计依据 (`MATH_DERIVATIONS.md`)

## 1. 坐标系与角度约定

- 世界坐标系：**ENU**（东 $x$、北 $y$、天 $z$，右手系）。
- 车体坐标系：**FLU**（前 $x_b$、左 $y_b$、上 $z_b$，右手系）。
- 航向角 $\psi$：从东向（世界系 $x$ 轴）逆时针旋转至车体前向（$x_b$ 轴）为正，单位 rad，归一化到 $[-\pi, \pi)$。
- 平面旋转矩阵（车体系到世界系）：

$$
R_{bw}(\psi) = \begin{bmatrix} \cos\psi & -\sin\psi \\ \sin\psi & \cos\psi \end{bmatrix}
$$

二维模型采用**去重力后的平面加速度** $\mathbf{a}_b = [a_x, a_y]^T$，因此世界系加速度为：

$$
\begin{bmatrix} a_{wx} \\ a_{wy} \end{bmatrix} = R_{bw}(\psi) \begin{bmatrix} a_x \\ a_y \end{bmatrix} = \begin{bmatrix} a_x \cos\psi - a_y \sin\psi \\ a_x \sin\psi + a_y \cos\psi \end{bmatrix}
$$

---

## 2. IMU 误差模型（E02）

在采样时刻 $t_k$，测量值由真值、时变零偏与高斯白噪声叠加构成：

$$
a_{x,m}(t_k) = a_{x,\text{true}}(t_k) + b_{ax}(t_k) + n_{ax}(t_k), \quad n_{ax} \sim \mathcal{N}(0, \sigma_a^2)
$$
$$
a_{y,m}(t_k) = a_{y,\text{true}}(t_k) + b_{ay}(t_k) + n_{ay}(t_k), \quad n_{ay} \sim \mathcal{N}(0, \sigma_a^2)
$$
$$
\omega_{z,m}(t_k) = \omega_{z,\text{true}}(t_k) + b_{gz}(t_k) + n_{gz}(t_k), \quad n_{gz} \sim \mathcal{N}(0, \sigma_g^2)
$$

零偏随机游走（离散维纳过程）：

$$
b_{k+1} = b_k + \sigma_{rw}\sqrt{\Delta t}\, w_k, \quad w_k \sim \mathcal{N}(0, 1)
$$

### 漂移增长规律解析解释
- **陀螺固定零偏 $b_{gz}$** 经一次积分导致航向角**线性漂移**：$\Delta \psi(t) \approx b_{gz} t$。
- **加速度计固定零偏 $b_a$** 经一次积分导致速度**线性漂移** $\Delta v(t) \approx b_a t$，二次积分导致位置**二次方漂移** $\Delta p(t) \approx \frac{1}{2} b_a t^2$。
- **圆周运动中固定零偏的抵消效应**：车体持续旋转时，车体系固定加速度计零偏投影到世界系呈正弦/余弦振荡，一个完整周期内积分均值趋于零，因此圆周运动纯惯导位置漂移显著小于直线与静止场景（E02 实测圆周 `8.10 m` vs 静止 `50.01 m`）。

---

## 3. 常速度线性卡尔曼滤波器 (CV-KF)

状态向量：$\mathbf{x}_k = [p_x, p_y, v_x, v_y]^T$，观测向量：$\mathbf{z}_k = [p_x, p_y]^T$。

离散状态转移矩阵与白加速度过程噪声协方差：

$$
F = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \quad
Q = q_a \begin{bmatrix} \frac{\Delta t^4}{4} & 0 & \frac{\Delta t^3}{2} & 0 \\ 0 & \frac{\Delta t^4}{4} & 0 & \frac{\Delta t^3}{2} \\ \frac{\Delta t^3}{2} & 0 & \Delta t^2 & 0 \\ 0 & \frac{\Delta t^3}{2} & 0 & \Delta t^2 \end{bmatrix}
$$

其中 $q_a = \sigma_{\text{acc,proc}}^2$。观测矩阵 $H = [I_2 \;\; 0_2]$，观测噪声 $R = \mathrm{diag}(\sigma_{gnss}^2, \sigma_{gnss}^2)$。

---

## 4. GNSS/IMU 松耦合 EKF（E03）

### 4.1 状态、输入与观测
- 状态向量 (8维)：
$$
\mathbf{x} = [p_x, p_y, v_x, v_y, \psi, b_{ax}, b_{ay}, b_{gz}]^T
$$
- 控制输入 (3维)：
$$
\mathbf{u} = [a_x, a_y, \omega_z]^T
$$
- GNSS 观测 (2维)：
$$
\mathbf{z} = [p_x, p_y]^T
$$

### 4.2 非线性离散状态转移方程
令去零偏后的 IMU 测量值为：
$$
\hat{a}_x = a_x - b_{ax}, \quad \hat{a}_y = a_y - b_{ay}, \quad \hat{\omega}_z = \omega_z - b_{gz}
$$
世界系加速度为：
$$
a_{wx} = \hat{a}_x \cos\psi - \hat{a}_y \sin\psi, \quad a_{wy} = \hat{a}_x \sin\psi + \hat{a}_y \cos\psi
$$
离散状态转移 $\mathbf{x}_{k+1} = f(\mathbf{x}_k, \mathbf{u}_k, \Delta t)$：
$$
\begin{aligned}
p_{x,k+1} &= p_{x,k} + v_{x,k}\Delta t + \tfrac{1}{2} a_{wx} \Delta t^2 \\
p_{y,k+1} &= p_{y,k} + v_{y,k}\Delta t + \tfrac{1}{2} a_{wy} \Delta t^2 \\
v_{x,k+1} &= v_{x,k} + a_{wx}\Delta t \\
v_{y,k+1} &= v_{y,k} + a_{wy}\Delta t \\
\psi_{k+1} &= \mathrm{wrap}(\psi_k + \hat{\omega}_z \Delta t) \\
b_{ax,k+1} &= b_{ax,k}, \quad b_{ay,k+1} = b_{ay,k}, \quad b_{gz,k+1} = b_{gz,k}
\end{aligned}
$$

### 4.3 状态转移雅可比矩阵 $F = \frac{\partial f}{\partial \mathbf{x}}$
世界系加速度关于 $\psi, b_{ax}, b_{ay}$ 的偏导数为：
$$
\frac{\partial a_{wx}}{\partial \psi} = -a_{wy}, \quad \frac{\partial a_{wy}}{\partial \psi} = a_{wx}
$$
$$
\frac{\partial a_{wx}}{\partial b_{ax}} = -\cos\psi, \quad \frac{\partial a_{wx}}{\partial b_{ay}} = \sin\psi, \quad
\frac{\partial a_{wy}}{\partial b_{ax}} = -\sin\psi, \quad \frac{\partial a_{wy}}{\partial b_{ay}} = -\cos\psi
$$
由此得到 $8 \times 8$ 解析雅可比 $F$（非零非对角块如下）：
- $F_{0,2} = F_{1,3} = \Delta t$
- $F_{0,4} = -\frac{1}{2}\Delta t^2 a_{wy}, \quad F_{1,4} = \frac{1}{2}\Delta t^2 a_{wx}$
- $F_{2,4} = -\Delta t a_{wy}, \quad F_{3,4} = \Delta t a_{wx}$
- $F_{0:2,5:7} = -\frac{1}{2}\Delta t^2 R_{bw}(\psi), \quad F_{2:4,5:7} = -\Delta t R_{bw}(\psi)$
- $F_{4,7} = -\Delta t$

数值中心差分校验最大绝对误差为 **$7.484 \times 10^{-10}$**，完全通过验证。

### 4.4 噪声映射矩阵 $G$ 与离散过程噪声协方差 $Q_d$
噪声向量 $\mathbf{w} = [n_{ax}, n_{ay}, n_{gz}, w_{bax}, w_{bay}, w_{bgz}]^T$：
$$
G = \begin{bmatrix}
\frac{1}{2}\Delta t^2 R_{bw}(\psi) & \mathbf{0}_{2\times 1} & \mathbf{0}_{2\times 3} \\
\Delta t R_{bw}(\psi) & \mathbf{0}_{2\times 1} & \mathbf{0}_{2\times 3} \\
\mathbf{0}_{1\times 2} & \Delta t & \mathbf{0}_{1\times 3} \\
\mathbf{0}_{3\times 2} & \mathbf{0}_{3\times 1} & I_3
\end{bmatrix}, \quad
Q_w = \mathrm{diag}\!\left(\sigma_a^2, \sigma_a^2, \sigma_g^2, \sigma_{ba}^2 \Delta t, \sigma_{ba}^2 \Delta t, \sigma_{bg}^2 \Delta t\right)
$$
$$
Q_d = G Q_w G^T
$$

### 4.5 预测、观测更新与 Joseph 形式协方差
预测步：
$$
\mathbf{x}_{k|k-1} = f(\mathbf{x}_{k-1|k-1}, \mathbf{u}_{k-1}, \Delta t), \quad P_{k|k-1} = F P_{k-1|k-1} F^T + Q_d
$$
观测矩阵 $H = [I_2 \;\; \mathbf{0}_{2\times 6}]$，创新与创新协方差：
$$
\mathbf{y}_k = \mathbf{z}_k - H \mathbf{x}_{k|k-1}, \quad S_k = H P_{k|k-1} H^T + R
$$
归一化创新平方（NIS）与卡方异常门限：
$$
\mathrm{NIS}_k = \mathbf{y}_k^T S_k^{-1} \mathbf{y}_k
$$
若开启门限剔除且 $\mathrm{NIS}_k > \chi^2(2, 0.999)=13.816$，则拒绝该帧观测。否则计算卡尔曼增益并执行 **Joseph 形式**协方差更新：
$$
K_k = P_{k|k-1} H^T S_k^{-1}
$$
$$
\mathbf{x}_{k|k} = \mathbf{x}_{k|k-1} + K_k \mathbf{y}_k
$$
$$
P_{k|k} = (I - K_k H) P_{k|k-1} (I - K_k H)^T + K_k R K_k^T
$$
随后强制对称化 $P \leftarrow \frac{1}{2}(P + P^T)$ 并检查最小特征值以确保正定性。
