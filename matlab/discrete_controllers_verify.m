% E08: MATLAB R2021b 离散控制器数值一致性复现脚本
% 与 Python src/control/controllers.py 及 src/simulation/unicycle.py 一一对应
% 注：当前本机未安装 MATLAB R2021b，请在已安装环境中直接运行本脚本。

clear; clc;

dt = 0.02;
v_ref = 1.5;
w_ref = 0.0;
Q = diag([2.0, 6.0, 3.0]);
R = diag([0.8, 1.2]);

% 连续/离散线性化误差模型: [ex; ey; eyaw]
A_c = [0, w_ref, 0; -w_ref, 0, v_ref; 0, 0, 0];
B_c = [1, 0; 0, 0; 0, 1];
A_d = eye(3) + A_c * dt;
B_d = B_c * dt;

% 求解离散代数黎卡提方程 (需要 Control System Toolbox)
[P, ~, K] = dare(A_d, B_d, Q, R);

fprintf('MATLAB DARE Gain K:\n');
disp(K);

% 单步一致性核对测试：给定 e = [0.2; 0.5; 0.1]
e = [0.2; 0.5; 0.1];
du = K * e;
v_cmd = v_ref * cos(e(3)) + du(1);
w_cmd = w_ref + du(2);
fprintf('Test input e=[0.2, 0.5, 0.1] -> v_cmd=%.10f, w_cmd=%.10f\n', v_cmd, w_cmd);
