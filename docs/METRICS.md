# 评价指标定义与计算依据 (`METRICS.md`)

所有离线仿真评价默认在统一评分区间 `t ∈ [5, 60) s` 内计算（以避开初始瞬态）。

| 指标 | 数学定义 | 单位 | 物理含义 |
|---|---|---|---|
| 水平位置误差 $e_p(t)$ | $\sqrt{(\hat{p}_x(t)-p_x(t))^2 + (\hat{p}_y(t)-p_y(t))^2}$ | m | 估计位置与真值的欧氏距离 |
| 位置 RMSE | $\sqrt{\frac{1}{N}\sum_{k=1}^{N} e_p(t_k)^2}$ | m | 对大误差更敏感的均方根精度 |
| 位置 MAE | $\frac{1}{N}\sum_{k=1}^{N} e_p(t_k)$ | m | 平均绝对误差 |
| 位置 P95 | 95th percentile of $e_p(t)$ | m | 95%时刻的误差上界 |
| 最大误差 Max | $\max_k e_p(t_k)$ | m | 最坏时刻定位偏差 |
| 速度 RMSE | $\sqrt{\frac{1}{N}\sum_{k=1}^N \| \hat{\mathbf{v}}_k - \mathbf{v}_k \|_2^2}$ | m/s | 速度估计精度 |
| 航向角 RMSE | $\sqrt{\frac{1}{N}\sum_{k=1}^N \mathrm{wrap}(\hat{\psi}_k - \psi_k)^2}$ | deg / rad | 考虑 $(- \pi, \pi]$ 周期包裹的航向误差 |
| 数据有效率 | $\text{评分区间内有效到达GNSS帧数} / \text{理论期望帧数}$ | - | 反映丢包/中断程度 |
| 数据延迟 | $t_{\text{arrival}} - t_{\text{sample}}$ | ms | 传输与解算引入的固定/随机延迟 |
| 数据年龄 | $t_{\text{output}} - t_{\text{sample,latest}}$ | ms | 当前输出值相对于物理采样时刻的陈旧度 |
| 中断末端误差 | $e_p(t_{\text{outage\_end}}^-)$ | m | 失锁结束瞬间的累积误差 |
| 单位时间漂移率 | $(e_p(t_{\text{end}}^-) - e_p(t_{\text{start}})) / (t_{\text{end}}-t_{\text{start}})$ | m/s | 中断期间平均漂移速率 |
| 恢复时间 | 失锁恢复后首个有效GNSS到达起，至 $e_p < 1.0\text{ m}$ 且连续保持 $1.0\text{ s}$ 的耗时 | s | **研究实验定义**，不作为真实产品要求 |
| 异常检测率 | $\text{被门限剔除的真实异常帧数} / \text{真实异常帧总数}$ | - | 门限检测灵敏度 |
| 错误剔除率 | $\text{被门限剔除的正常帧数} / \text{正常帧总数}$ | - | 门限误报率 |
| NIS (归一化创新平方) | $y_k^T S_k^{-1} y_k$ | - | 对 2 维位置观测，一致滤波器理论均值应为 2，95% 置信阈值 $\chi^2(2,0.95)=5.991$ |
