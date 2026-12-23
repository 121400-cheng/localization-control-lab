% E08: Simulink 二维单轮车非线性运动学 + 50Hz 离散 LQR 闭环跟踪模型搭建与仿真校验
% 模型架构（严格对齐 Python FixedStepDiscrete 时序，消除 RateTransition 额外一拍延迟）：
%   From Workspace (S形参考轨迹 100Hz: [x_ref, y_ref, yaw_ref, v_ref, w_ref])
%   -> MATLAB Function: LQR_Controller_50Hz (每 2 步更新一次控制量并零阶保持)
%   -> MATLAB Function: Unicycle_Step_100Hz (精确圆弧离散运动学 + 速度/角速度饱和)
%   -> Unit Delay (初始状态 [0; 0.8; 0]) -> 反馈与 To Workspace 记录

function slx_report = build_closed_loop_model()
    this_dir = fileparts(mfilename('fullpath'));
    root_dir = fileparts(this_dir);
    e08_dir = fullfile(root_dir, 'out', 'E08');
    fig_dir = fullfile(root_dir, 'reports', 'figures', 'E08');
    if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

    golden = readmatrix(fullfile(e08_dir, 'python_closed_loop_golden.csv'));
    t_vec = golden(:, 1);
    ref_mat = golden(:, 2:6);  % [x_ref, y_ref, yaw_ref, v_ref, w_ref]
    py_state = golden(:, 7:9); % [x, y, yaw]
    py_cmd = golden(:, 10:11); % [v_cmd, w_cmd]

    assignin('base', 'ref_ts', struct('time', t_vec, 'signals', struct('values', ref_mat, 'dimensions', 5)));
    Q = diag([2.0, 6.0, 3.0]);
    R = diag([0.8, 1.2]);
    A_d = eye(3) + [0, 0, 0; 0, 0, 1.5; 0, 0, 0] * 0.02;
    B_d = [1, 0; 0, 0; 0, 1] * 0.02;
    [~, K_nom] = idare(A_d, B_d, Q, R);
    assignin('base', 'K_lqr_nom', K_nom);

    modelName = 'unicycle_closed_loop_v2';
    if bdIsLoaded(modelName)
        close_system(modelName, 0);
    end
    new_system(modelName);
    set_param(modelName, 'StopTime', num2str(t_vec(end)), ...
        'FixedStep', '0.01', 'Solver', 'FixedStepDiscrete', ...
        'SaveTime', 'on', 'TimeSaveName', 'tout');

    % 1. 参考轨迹与 LQR 增益
    add_block('simulink/Sources/From Workspace', [modelName '/Ref_Traj'], ...
        'VariableName', 'ref_ts', 'SampleTime', '0.01', 'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', ...
        'Position', [40 95 140 135]);
    add_block('simulink/Sources/Constant', [modelName '/K_Gain'], ...
        'Value', 'K_lqr_nom', 'SampleTime', '0.01', ...
        'Position', [40 190 140 220]);

    % 2. 50Hz 离散 LQR 控制器（在 100Hz 基础节拍下每 2 步更新并零阶保持）
    add_block('simulink/User-Defined Functions/MATLAB Function', [modelName '/LQR_Controller_50Hz'], ...
        'Position', [210 95 390 195]);

    % 3. 100Hz 精确圆弧离散单轮车动力学更新 + Unit Delay 状态寄存器
    add_block('simulink/User-Defined Functions/MATLAB Function', [modelName '/Unicycle_Step_100Hz'], ...
        'Position', [450 105 630 180]);
    x0_str = sprintf('[%.16g; %.16g; %.16g]', py_state(1,1), py_state(1,2), py_state(1,3));
    add_block('simulink/Discrete/Unit Delay', [modelName '/State_Reg'], ...
        'InitialCondition', x0_str, 'SampleTime', '0.01', ...
        'Position', [680 125 720 165]);

    % 4. 输出记录
    add_block('simulink/Sinks/To Workspace', [modelName '/State_Out'], ...
        'VariableName', 'slx_state', 'SaveFormat', 'Array', 'SampleTime', '0.01', ...
        'Position', [780 90 865 120]);
    add_block('simulink/Sinks/To Workspace', [modelName '/Cmd_Out'], ...
        'VariableName', 'slx_cmd', 'SaveFormat', 'Array', 'SampleTime', '0.01', ...
        'Position', [450 35 535 65]);

    rt = sfroot;
    m_obj = rt.find('-isa', 'Stateflow.EMChart', 'Path', [modelName '/LQR_Controller_50Hz']);
    m_obj.Script = sprintf([ ...
        'function u_cmd = lqr_ctrl_50hz(ref_vec, x_cur, K)\n' ...
        'persistent idx u_hold;\n' ...
        'if isempty(idx)\n' ...
        '    idx = 0;\n' ...
        '    u_hold = [0.0; 0.0];\n' ...
        'end\n' ...
        'if mod(idx, 2) == 0\n' ...
        '    xr = ref_vec(1); yr = ref_vec(2); yawr = ref_vec(3);\n' ...
        '    vr = ref_vec(4); wr = ref_vec(5);\n' ...
        '    dx = xr - x_cur(1); dy = yr - x_cur(2);\n' ...
        '    c = cos(yawr); s = sin(yawr);\n' ...
        '    ex = c*dx + s*dy;\n' ...
        '    ey = -s*dx + c*dy;\n' ...
        '    eyaw = mod(yawr - x_cur(3) + pi, 2*pi) - pi;\n' ...
        '    du = K * [ex; ey; eyaw];\n' ...
        '    v = min(max(vr * cos(eyaw) + du(1), 0.0), 3.0);\n' ...
        '    w = min(max(wr + du(2), -1.8), 1.8);\n' ...
        '    u_hold = [v; w];\n' ...
        'end\n' ...
        'idx = idx + 1;\n' ...
        'u_cmd = u_hold;\n' ...
        'end\n']);

    u_obj = rt.find('-isa', 'Stateflow.EMChart', 'Path', [modelName '/Unicycle_Step_100Hz']);
    u_obj.Script = sprintf([ ...
        'function x_next = unicycle_step(u_cmd, x_cur)\n' ...
        'dt = 0.01;\n' ...
        'v = min(max(u_cmd(1), 0.0), 3.0);\n' ...
        'w = min(max(u_cmd(2), -1.8), 1.8);\n' ...
        'x = x_cur(1); y = x_cur(2); yaw = x_cur(3);\n' ...
        'if abs(w) < 1e-6\n' ...
        '    yaw_mid = yaw + 0.5*w*dt;\n' ...
        '    x = x + v*cos(yaw_mid)*dt;\n' ...
        '    y = y + v*sin(yaw_mid)*dt;\n' ...
        '    yaw = mod(yaw + w*dt + pi, 2*pi) - pi;\n' ...
        'else\n' ...
        '    yaw_new = yaw + w*dt;\n' ...
        '    x = x + (v/w)*(sin(yaw_new) - sin(yaw));\n' ...
        '    y = y - (v/w)*(cos(yaw_new) - cos(yaw));\n' ...
        '    yaw = mod(yaw_new + pi, 2*pi) - pi;\n' ...
        'end\n' ...
        'x_next = [x; y; yaw];\n' ...
        'end\n']);

    add_line(modelName, 'Ref_Traj/1', 'LQR_Controller_50Hz/1', 'autorouting', 'on');
    add_line(modelName, 'State_Reg/1', 'LQR_Controller_50Hz/2', 'autorouting', 'on');
    add_line(modelName, 'K_Gain/1', 'LQR_Controller_50Hz/3', 'autorouting', 'on');
    add_line(modelName, 'LQR_Controller_50Hz/1', 'Unicycle_Step_100Hz/1', 'autorouting', 'on');
    add_line(modelName, 'LQR_Controller_50Hz/1', 'Cmd_Out/1', 'autorouting', 'on');
    add_line(modelName, 'Unicycle_Step_100Hz/1', 'State_Reg/1', 'autorouting', 'on');
    add_line(modelName, 'State_Reg/1', 'Unicycle_Step_100Hz/2', 'autorouting', 'on');
    add_line(modelName, 'State_Reg/1', 'State_Out/1', 'autorouting', 'on');

    slx_path = fullfile(this_dir, 'unicycle_closed_loop.slx');
    if bdIsLoaded('unicycle_closed_loop')
        close_system('unicycle_closed_loop', 0);
    end
    save_system(modelName, slx_path);
    modelRun = 'unicycle_closed_loop';

    t_sim = tic;
    simOut = sim(modelRun);
    sim_ms = toc(t_sim) * 1000.0;

    slx_state = simOut.get('slx_state');
    slx_cmd = simOut.get('slx_cmd');
    if ndims(slx_state) == 3, slx_state = squeeze(slx_state)'; end
    if ndims(slx_cmd) == 3, slx_cmd = squeeze(slx_cmd)'; end

    n_cmp = min(size(slx_state, 1), size(py_state, 1));
    pos_err = hypot(slx_state(1:n_cmp, 1) - py_state(1:n_cmp, 1), slx_state(1:n_cmp, 2) - py_state(1:n_cmp, 2));
    yaw_err = abs(mod(slx_state(1:n_cmp, 3) - py_state(1:n_cmp, 3) + pi, 2*pi) - pi);
    cmd_err = max(abs(slx_cmd(1:n_cmp, :) - py_cmd(1:n_cmp, :)), [], 2);

    max_pos_err = max(pos_err);
    max_yaw_err = max(yaw_err);
    max_cmd_err = max(cmd_err);
    first_pos_diff_idx = find(pos_err > 1e-9, 1) - 1;
    if isempty(first_pos_diff_idx), first_pos_diff_idx = -1; end

    slx_report = struct();
    slx_report.model_path = slx_path;
    slx_report.sim_steps = n_cmp;
    slx_report.sim_runtime_ms = sim_ms;
    slx_report.max_pos_err_m = max_pos_err;
    slx_report.rmse_pos_err_m = sqrt(mean(pos_err.^2));
    slx_report.max_yaw_err_rad = max_yaw_err;
    slx_report.max_cmd_err = max_cmd_err;
    slx_report.first_pos_diff_gt_1e9_idx = first_pos_diff_idx;
    if max_pos_err < 1e-9
        slx_report.status = 'PASS';
    elseif max_pos_err < 1e-4
        slx_report.status = 'PASS_TOL_1e4';
    else
        slx_report.status = 'FAIL';
    end

    fid = fopen(fullfile(e08_dir, 'simulink_closed_loop_result.json'), 'w');
    fwrite(fid, jsonencode(slx_report, 'PrettyPrint', true), 'char');
    fclose(fid);

    f = figure('Visible', 'off', 'Position', [100 100 1000 400]);
    subplot(1,2,1);
    plot(ref_mat(:,1), ref_mat(:,2), 'k:', 'LineWidth', 1.5); hold on;
    plot(py_state(1:n_cmp,1), py_state(1:n_cmp,2), 'b-', 'LineWidth', 1.4);
    plot(slx_state(1:n_cmp,1), slx_state(1:n_cmp,2), 'r--', 'LineWidth', 1.2);
    grid on; xlabel('x [m]'); ylabel('y [m]');
    legend('Reference', 'Python Closed-Loop', 'Simulink Closed-Loop', 'Location', 'best');
    title('E08 2D Unicycle + 50Hz LQR Closed-Loop Trajectory');
    subplot(1,2,2);
    semilogy(t_vec(1:n_cmp), max(pos_err, 1e-16), 'LineWidth', 1.2);
    yline(1e-9, 'r--', 'Tol 1e-9 m');
    grid on; xlabel('Time [s]'); ylabel('||p_{Simulink} - p_{Python}|| [m]');
    title(sprintf('Simulink vs Python Diff (max=%.2e m)', max_pos_err));
    saveas(f, fullfile(fig_dir, 'e08_simulink_vs_python.png'));
    close(f);

    fprintf('=== Simulink Closed-Loop Verification ===\n');
    fprintf('steps=%d, max_pos_err=%.3e m, max_yaw_err=%.3e rad, max_cmd_err=%.3e, first_diff=%d, status=%s\n', ...
        n_cmp, max_pos_err, max_yaw_err, max_cmd_err, first_pos_diff_idx, slx_report.status);
    close_system(modelRun, 0);
end
