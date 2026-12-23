# E00 环境审计报告 (`ENVIRONMENT.md`)

审计日期：2026-12-22
工作目录：`D:\localization-control-lab`

## 1. 基础工具链检查结果

| 组件 | 要求 | 检测结果 | 状态 | 说明 |
|---|---|---|---|---|
| 操作系统 | Windows | Windows (PowerShell 5.1) | PASS | 本地工作站 |
| Git | 必需 | `git version 2.52.0.windows.1` | PASS | 已初始化本地仓库 |
| Python (虚拟环境) | 必需 | `Python 3.11.4` (`D:\localization-control-lab\.venv`) | PASS | 独立虚拟环境，与系统 Anaconda 隔离 |
| NumPy | 必需 | `2.4.6` | PASS | pip 安装完成 |
| SciPy | 必需 | `1.17.1` | PASS | pip 安装完成 |
| Pandas | 必需 | `3.1.2` | PASS | pip 安装完成 |
| Matplotlib | 必需 | `3.11.2` | PASS | pip 安装完成（支持中文微软雅黑字体） |
| PyYAML | 必需 | `6.0.5` | PASS | pip 安装完成 |
| PyProj | 必需 | `3.7.2` | PASS | 为后续 E08 公开实测数据经纬度转 ENU 预留 |
| Pytest | 必需 | `9.2.0` | PASS | 单元测试框架就绪 |
| C++ 编译器 (`g++`/`clang++`/`cl`/`cmake`) | 后续阶段 | 未在 PATH 或标准安装路径中检测到 | **BLOCKED** | 需安装 MinGW-w64 或 Visual Studio Build Tools 后执行 `cpp/` 实机编译 |
| Eigen | 后续阶段 | 未在标准路径中检测到 | **BLOCKED** | 依赖 C++ 工具链及头文件库 |
| MATLAB R2021b & Simulink | 跨平台验证 | `9.11.0.1769968 (R2021b)` (`D:\Program Files\MATLAB\R2021b\bin\matlab.exe`) | **PASS** | E00 初检漏扫 `D:\Program Files\MATLAB\`；现已补跑 E08 数值一致性与 Simulink 真闭环验证（含 Control System / Simulink / Navigation / Robotics / System Identification 等工具箱） |

## 2. 独立虚拟环境创建与启动命令

```powershell
# 创建虚拟环境
C:\Users\1\AppData\Local\Programs\Python\Python311\python.exe -m venv d:\localization-control-lab\.venv

# 安装依赖
d:\localization-control-lab\.venv\Scripts\pip.exe install -r d:\localization-control-lab\requirements.txt

# 统一实验入口
d:\localization-control-lab\.venv\Scripts\python.exe d:\localization-control-lab\run.py --stage E01
d:\localization-control-lab\.venv\Scripts\python.exe d:\localization-control-lab\run.py --stage E02
d:\localization-control-lab\.venv\Scripts\python.exe d:\localization-control-lab\run.py --stage E03
d:\localization-control-lab\.venv\Scripts\python.exe d:\localization-control-lab\run.py --stage E04
d:\localization-control-lab\.venv\Scripts\python.exe d:\localization-control-lab\run.py --stage all-sim

# 运行单元测试
d:\localization-control-lab\.venv\Scripts\pytest.exe d:\localization-control-lab\tests\
```

## 3. 实验类型标识声明

- **合成离线仿真 (Synthetic Simulation)**：E01、E02、E03、E04 全部基于可控真值轨迹与传感器误差模型离线生成。
- **公开实测数据验证 (Public Dataset Replay)**：规划于第二阶段 E08，当前未执行。
- **闭环控制仿真 (Closed-loop Control Simulation)**：规划于第二阶段 E06~E07，当前未执行。
- **真实硬件验证 (Real Hardware Validation)**：本项目不连接真实机器人，不输出真实硬件控制指令。
