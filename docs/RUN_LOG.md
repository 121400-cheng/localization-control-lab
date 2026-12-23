# 实验运行日志 (`RUN_LOG.md`)

项目目录：`D:\localization-control-lab`
执行环境：`D:\localization-control-lab\.venv\Scripts\python.exe` (`Python 3.11.4`)

| 阶段 | 执行命令 | 状态 | 耗时 | 核心输出与指标 |
|---|---|---|---|---|
| E00 | `C:\Users\1\AppData\Local\Programs\Python\Python311\python.exe -m venv d:\localization-control-lab\.venv` | PASS | ~5s | 独立虚拟环境创建完成 |
| E00 | `pip install numpy scipy pandas matplotlib pyyaml pytest pyproj` | PASS | 38s | 安装 numpy 2.4.6, scipy 1.17.1, pandas 3.1.2, matplotlib 3.11.2, pyyaml 6.0.5, pytest 9.2.0, pyproj 3.7.2 |
| E00 | 工具链检查 (`g++`, `clang++`, `cl`, `cmake`, `Eigen`, `MATLAB R2021b`) | **BLOCKED** | <1s | 未检测到 C++ 编译器、Eigen 与 MATLAB R2021b/Simulink |
| E01 | `python run.py --stage E01` | PASS | ~3s | A=`0.730246 m` (ref `0.7302`), B=`0.776080 m` (ref `0.7761`), C=`1.666479 m` (ref `1.6665`), D=`1.723506 m` (ref `1.7235`) |
| E02 | `python run.py --stage E02` | PASS | ~5s | 6场景×3噪声模式 + 零偏敏感性 + 采样频率敏感性；S形带噪声+零偏+RW末端位置误差 `47.48 m`，圆周 `8.10 m` |
| E03 | `python run.py --stage E03` | PASS | ~16s | 雅可比校验最大误差 `7.484e-10`；正常工况 EKF RMSE `0.2195 m` (NIS `1.9858`, 95%内 `94.7%`)；100ms延迟补偿 `0.2584 m -> 0.2254 m` |
| TEST | `python -m pytest -v` | PASS | 0.11s | 首轮 `test_wrap_angle` 因 `[-pi, pi)` 边界符号断言失败，修正断言后 **8/8 passed** |
| E04 | `python run.py --stage E04` | PASS | 198.59s | **1920/1920 成功**（独立测试种子 100~119）；完整保留 `cv_kf` 在圆周/启停工况的发散与未恢复失败样本 |
| E05 | `python run.py --stage E05` | PASS | ~18s | 纯延迟自检精确命中 0/50/100/200ms；最优 ARX(1,4,15) 1步FIT=97.79% / 自由滚动FIT=54.35%；`ekf_compensate` 计算耗时随延迟线性增长而 RMSE 保持 0.125~0.133m |
| E06 | `python run.py --stage E06` | PASS | ~129s | 四组独立真闭环验证完成；发现并定量证实 `cv_kf` 定位更优 (0.689 vs 0.775m) 但真实跟踪误差反而比 `gnss_only` 差 2.29 倍 (0.643 vs 0.281m) |
| TEST2 | `python -m pytest -v` | PASS | 0.91s | 新增 `tests/test_stage2.py`，全量 **12/12 passed** |
| E07 | `python run.py --stage E07` | PASS | ~10s | 下载并回放真实 NCLT `2012-01-08` 双独立窗口（`winA`/`winB`）；验证三维重力补偿有效；保留 `winA` 固定门限锁死 (`232/462` 拒收) 真实失败案例 |
| E08 | `python run.py --stage E08` | **BLOCKED** | <1s | 生成 Python 金标准轨迹与 LQR 核对基准；C++17/Eigen 与 MATLAB/Simulink 因工具链缺失未执行 |
| E09 | `python run.py --stage E09` | PASS | <1s | RTM 汇总 `10 PASS / 1 BLOCKED`，生成 `reports/E09_AUTO_REPORT.md` |
| E08-MAT | `matlab -batch "discrete_controllers_verify(); build_closed_loop_model();"` | PASS | ~45s | 修正 E00 漏检 D 盘 MATLAB R2021b；LQR `|K|=1.323e-13`、PID `|dv|=0`、EKF 1000步 `max|dx|=1.776e-15`；Simulink 2000步真闭环 `max_pos_err=2.083e-12 m` |
| E04_fix | `python experiments/E04_fix/run_e04_antilockout.py` | PASS | ~25s | 防门限锁死软重初始化 (`N=5`) 将 `CV-KF` 圆周从 `62.30 m` 压至 **`1.65 m`** (-97.4%)，启停从 `7.30 m` 压至 **`1.28 m`** (-82.5%)，`EKF` 零退化 |
| E07_ext | `python experiments/E07/run_e07_extended.py` | PASS | ~35s | 新增 NCLT `2012-01-15` 跨日期验证（`winC`/`winD` 均为 `0` 拒收）；`2012-01-08 winA` 防锁死将 EKF 从 `241.51 m` 压至 **`10.42 m`** (-95.7%)；模拟 5s 失锁全部恢复 |
| E11 | `python experiments/E11/run_e11_nclt_advanced.py` | PASS | ~63s | 修复 `kvh.csv` 重复时间戳与符号（`corr=-0.70`）；`winB` **`huber_adaptive_wheel_nhc = 2.81 m`**（较 `raw_gps 4.90 m` 降 **42.7%**）；`winC` 15s 实测失锁末端 **`10.18 m`**（较无轮速 `31.46 m` 降 **67.6%**） |
| TEST3 | `python -m pytest -v` | PASS | 0.91s | 新增 `tests/test_e11_robust.py`（修复 Huber 迭代残差回弹），全量 **17/17 passed** |
| E08-CI | GitHub Actions `cpp-eigen-consistency` (Run `51216749584`) | PASS | ~40s | `ubuntu-latest` 自动安装 `g++/cmake/libeigen3-dev` 编译运行 `ekf_check` 一次通过（状态误差 `<1e-9`，协方差迹 `<1e-10`） |
| E12 | `python run.py --stage E12` | PASS | ~9m | 故障闭环 + 离散 LTV-MPC（单测捕获并修复误差系 `-B` 符号）；`huber_wheel_nhc_ekf` 将 10s 失锁走廊越界率从 `40%` 压至 **`0%`**，复合故障从 `100%` 压至 **`10%`**；MPC 角速度变化率较 LQR 降 **83.6%**（`0%` 饱和，单步 `1.02 ms`） |
| TEST4 | `python -m pytest -v` | PASS | 1.38s | 新增 `tests/test_e12_mpc.py`，全量 **19/19 passed** |
| E13 | `python run.py --stage E13` | PASS | ~95s | 独立手写 **15 维 3D-ESKF**（含 $SO(3)$ 右雅可比 $J_r$，三项流形雅可比误差 `1.6e-10~2.2e-10`）；三维坡道杆臂补偿 `1.05→0.36 m`，加 3D 轮速/NHC 后 10s 失锁末端仅 `0.27 m`；**真实 NCLT 完全移除外部姿态真值外援**，`winB` (`3.45 vs 4.90 m`) 与 `winC` (`5.84 vs 6.41 m`) 均击败 `raw_gps`，在线自估计 Roll/Pitch 精度 **`1.17°~3.25°`** |
| TEST5 | `python -m pytest -v` | PASS | 1.39s | 新增 `tests/test_e13_eskf3d.py`，全量 **22/22 passed** |
