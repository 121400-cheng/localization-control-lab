# E09 自动化汇总评价报告

- 需求追踪矩阵总计：**17** 项（`PASS`: **17**，`BLOCKED`: **0**）
- 已归档阶段：`E01, E02, E03, E04, E05, E06, E07, E08`
- 异常帧注入自检：`missing_dropped=1`, `duplicate_dropped=1`, `out_of_order_seen=1`, `kept=3`

## 需求追踪矩阵 (RTM)

| 需求编号 | 阶段 | 需求描述 | 测试用例 | 评价指标 | 复现命令 | 状态 |
|---|---|---|---|---|---|---|
| REQ-01 | E00 | 环境审计与独立虚拟环境 | TC-E00-01 | 依赖版本完整度 | `python --version` | **PASS** |
| REQ-02 | E01 | GNSS基线四工况误差复现 | TC-E01-01..04 | RMSE偏差<0.001m | `python run.py --stage E01` | **PASS** |
| REQ-03 | E02 | IMU误差模型与纯惯导漂移分析 | TC-E02-01..02 | 6场景漂移/敏感性 | `python run.py --stage E02` | **PASS** |
| REQ-04 | E03 | 独立手写KF与EKF融合与数值校验 | TC-E03-01..03 | 雅可比误差<1e-6 / NIS≈2 | `python run.py --stage E03` | **PASS** |
| REQ-05 | E04 | 1920次多工况鲁棒性矩阵测试 | TC-E04-01..02 | 1920/1920运行并保留失败 | `python run.py --stage E04` | **PASS** |
| REQ-05b | E04_fix | 防门限锁死软重初始化对比验证 | TC-E04-03 | 圆周CV-KF 62.30->1.65m / EKF零退化 | `python experiments/E04_fix/run_e04_antilockout.py` | **PASS** |
| REQ-06 | E05 | 定位系统动态特性与延迟辨识 | TC-E05-01 | 纯延迟自检/ARX/FOPDT/残差 | `python run.py --stage E05` | **PASS** |
| REQ-07 | E06 | 二维单轮车离散控制器与真闭环验证 | TC-E06-01 | 三类误差分离/4组对比 | `python run.py --stage E06` | **PASS** |
| REQ-08 | E07 | NCLT公开真实数据集验证(2012-01-08) | TC-E07-01 | 双窗口真实回放RMSE | `python run.py --stage E07` | **PASS** |
| REQ-08b | E07_ext | NCLT跨日期(01-08&01-15)与防锁死验证 | TC-E07-02 | winA 241.51->10.42m / 跨日期0拒收 | `python experiments/E07/run_e07_extended.py` | **PASS** |
| REQ-09a | E08 | MATLAB R2021b与Simulink数值一致性 | TC-E08-01 | EKF<1e-14 / Simulink<1e-11 | `matlab -batch discrete_controllers_verify;build_closed_loop_model` | **PASS** |
| REQ-09b | E08 | C++17/Eigen工程实现与CI编译比对 | TC-E08-02 | 状态误差<1e-9 / 协方差迹<1e-10 | `cmake --build cpp/build && ./cpp/build/ekf_check` | **PASS** |
| REQ-10 | E09 | 标准化自动化测试与报告生成平台 | TC-E09-01 | CSV/JSON/MD自动输出 | `python run.py --stage E09` | **PASS** |
| REQ-11 | E10 | GitHub交付、CI与面试验收材料 | TC-E10-01 | CI通过+文档完整+本地提交 | `pytest -v` | **PASS** |
| REQ-12 | E11 | Huber/自适应R/轮速NHC/KVH进阶定位验证 | TC-E11-01 | winB 2.81m优于rawGPS / 15s失锁末端10.18m | `python run.py --stage E11` | **PASS** |
| REQ-13 | E12 | 故障工况定位-控制联合闭环与离散LTV-MPC | TC-E12-01 | 10s失锁越界率40%->0% / MPC抖动降83.6% / 单步1.02ms | `python run.py --stage E12` | **PASS** |
| REQ-14 | E13 | 三维15维ESKF+杆臂补偿+免外部姿态NCLT实测 | TC-E13-01 | SO(3)雅可比~2e-10 / 坡道0.11m / NCLT自估计姿态1.2~3.3deg且winB&winC胜rawGPS | `python run.py --stage E13` | **PASS** |
