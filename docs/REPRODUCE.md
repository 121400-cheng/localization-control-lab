# 完整复现指南 (`REPRODUCE.md`)

## 1. 环境准备

```powershell
# 创建独立虚拟环境（Python 3.11）
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## 2. 一键运行各阶段

```powershell
# 单元测试（覆盖运动学、雅可比校验、PSD、门限剔除、辨识与控制器）
.\.venv\Scripts\python.exe -m pytest -v

# 第一阶段（合成离线仿真）
.\.venv\Scripts\python.exe run.py --stage E01   # GNSS 基线复现
.\.venv\Scripts\python.exe run.py --stage E02   # IMU 误差模型与漂移分析
.\.venv\Scripts\python.exe run.py --stage E03   # KF/EKF 融合与延迟补偿
.\.venv\Scripts\python.exe run.py --stage E04   # 1920 次独立测试集鲁棒性矩阵

# 第二阶段（辨识与真闭环控制）
.\.venv\Scripts\python.exe run.py --stage E05   # 定位系统动态特性与延迟辨识
.\.venv\Scripts\python.exe run.py --stage E06   # 离散控制器与真闭环仿真

# 第三阶段（实测数据、跨平台与自动化平台）
.\.venv\Scripts\python.exe run.py --stage E07   # 需预先下载 NCLT 2012-01-08 至 data/raw/nclt/
.\.venv\Scripts\python.exe run.py --stage E08   # 生成 Python 金标准轨迹（C++/MATLAB 需对应工具链）
.\.venv\Scripts\python.exe run.py --stage E09   # 自动化汇总报告与 RTM 核验
```

## 3. E07 NCLT 轻量数据获取命令

> 注意：`data/raw/` 已在 `.gitignore` 中忽略，请勿将原始数据提交至 GitHub。

```powershell
mkdir data\raw\nclt
curl.exe -L -o data\raw\nclt\groundtruth_2012-01-08.csv https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/ground_truth/groundtruth_2012-01-08.csv
curl.exe -L -o data\raw\nclt\2012-01-08_sen.tar.gz https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/sensor_data/2012-01-08_sen.tar.gz
tar -xzf data\raw\nclt\2012-01-08_sen.tar.gz -C data\raw\nclt 2012-01-08/gps.csv 2012-01-08/ms25.csv
```

## 4. C++17 / Eigen 编译命令（需安装 GCC/MSVC + CMake + Eigen3）

```bash
cd cpp
mkdir build && cd build
cmake .. && cmake --build .
./ekf_check
```
