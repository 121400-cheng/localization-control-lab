% E08: MATLAB R2021b 跨语言数值一致性验证脚本
% 核对对象：
%   1) 离散 LQR DARE 增益 K 及单步输出 (v_cmd, w_cmd) 与 Python 基准比对
%   2) 离散 PID 单步输出 (v_cmd, w_cmd) 与 Python 基准比对
%   3) 8状态 GNSS/IMU 松耦合 EKF 逐周期 (1000步) 状态误差、协方差迹误差与耗时

function report = discrete_controllers_verify()
    this_dir = fileparts(mfilename('fullpath'));
    root_dir = fileparts(this_dir);
    e08_dir = fullfile(root_dir, 'out', 'E08');
    fig_dir = fullfile(root_dir, 'reports', 'figures', 'E08');
    if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

    py_rep = jsondecode(fileread(fullfile(e08_dir, 'e08_consistency_report.json')));

    %% 1. 离散 LQR 单步核对
    dt_ctrl = 0.02;
    v_ref = 1.5;
    w_ref = 0.0;
    Q = diag([2.0, 6.0, 3.0]);
    R = diag([0.8, 1.2]);
    A_c = [0, w_ref, 0; -w_ref, 0, v_ref; 0, 0, 0];
    B_c = [1, 0; 0, 0; 0, 1];
    A_d = eye(3) + A_c * dt_ctrl;
    B_d = B_c * dt_ctrl;

    [~, K_mat] = idare(A_d, B_d, Q, R);
    K_py = py_rep.lqr_golden_test.K_nom;
    if iscell(K_py), K_py = cell2mat(K_py); end
    lqr_K_err = max(abs(K_mat(:) - K_py(:)));

    % 与 Python compute_body_frame_errors(0, 0, 0, 0.2, 0.5, 0.1) 一致：先投影至参考切线坐标系
    dx = 0.2; dy = 0.5; yaw_r = 0.1;
    ex = cos(yaw_r) * dx + sin(yaw_r) * dy;
    ey = -sin(yaw_r) * dx + cos(yaw_r) * dy;
    eyaw = wrap_angle_m(yaw_r - 0.0);
    e = [ex; ey; eyaw];
    du = K_mat * e;
    v_lqr = v_ref * cos(e(3)) + du(1);
    w_lqr = w_ref + du(2);
    lqr_v_err = abs(v_lqr - py_rep.lqr_golden_test.v_cmd);
    lqr_w_err = abs(w_lqr - py_rep.lqr_golden_test.w_cmd);

    %% 2. 离散 PID 单步核对
    alpha = 0.25;
    ey_int = min(max(ey * dt_ctrl, -2.0), 2.0);
    ey_d = alpha * (ey / dt_ctrl);
    eyaw_d = alpha * (eyaw / dt_ctrl);
    v_pid = v_ref * cos(eyaw) + 1.0 * ex;
    w_pid = 0.9 * ey + 0.05 * ey_int + 0.15 * ey_d + 2.2 * eyaw + 0.05 * eyaw_d;
    pid_v_err = abs(v_pid - py_rep.pid_golden_test.v_cmd);
    pid_w_err = abs(w_pid - py_rep.pid_golden_test.w_cmd);

    %% 3. 8状态 GNSS/IMU EKF 逐周期核对 (1000步)
    in_tbl = readmatrix(fullfile(e08_dir, 'python_golden_inputs.csv'));
    ref_tbl = readmatrix(fullfile(e08_dir, 'python_golden_trace.csv'));
    n_steps = size(in_tbl, 1);

    cfg = py_rep.ekf_init.ekf_cfg;
    x = [0; 0; 1.5; 0.7; wrap_angle_m(atan2(0.7, 1.5)); 0; 0; 0];
    P = diag([ ...
        cfg.init_pos_std_m^2, cfg.init_pos_std_m^2, ...
        cfg.init_vel_std_mps^2, cfg.init_vel_std_mps^2, ...
        cfg.init_yaw_std_rad^2, ...
        cfg.init_bax_std_mps2^2, cfg.init_bay_std_mps2^2, cfg.init_bgz_std_radps^2]);
    H = [eye(2), zeros(2, 6)];
    R_gnss = diag([cfg.gnss_pos_std_m^2, cfg.gnss_pos_std_m^2]);
    I8 = eye(8);

    mat_trace = zeros(n_steps, 10);
    state_err_hist = zeros(n_steps, 1);
    cov_tr_err_hist = zeros(n_steps, 1);
    first_diff_idx = -1;

    t_start = tic;
    for i = 1:n_steps
        dt = in_tbl(i, 2);
        u = in_tbl(i, 3:5)';
        has_g = in_tbl(i, 6) > 0.5;
        z = in_tbl(i, 7:8)';

        if i > 1
            yaw = x(5);
            ax_u = u(1) - x(6);
            ay_u = u(2) - x(7);
            wz_u = u(3) - x(8);
            c = cos(yaw); s = sin(yaw);
            ax_w = c * ax_u - s * ay_u;
            ay_w = s * ax_u + c * ay_u;
            dt2 = 0.5 * dt * dt;

            x_next = x;
            x_next(1) = x(1) + x(3) * dt + dt2 * ax_w;
            x_next(2) = x(2) + x(4) * dt + dt2 * ay_w;
            x_next(3) = x(3) + dt * ax_w;
            x_next(4) = x(4) + dt * ay_w;
            x_next(5) = wrap_angle_m(yaw + wz_u * dt);

            F = eye(8);
            F(1,3) = dt; F(2,4) = dt;
            F(1,5) = -dt2 * ay_w; F(2,5) = dt2 * ax_w;
            F(1,6) = -dt2 * c;    F(1,7) = dt2 * s;
            F(2,6) = -dt2 * s;    F(2,7) = -dt2 * c;
            F(3,5) = -dt * ay_w;  F(4,5) = dt * ax_w;
            F(3,6) = -dt * c;     F(3,7) = dt * s;
            F(4,6) = -dt * s;     F(4,7) = -dt * c;
            F(5,8) = -dt;

            G = zeros(8, 6);
            G(1,1) = dt2 * c; G(1,2) = -dt2 * s;
            G(2,1) = dt2 * s; G(2,2) = dt2 * c;
            G(3,1) = dt * c;  G(3,2) = -dt * s;
            G(4,1) = dt * s;  G(4,2) = dt * c;
            G(5,3) = dt;
            G(6,4) = 1.0; G(7,5) = 1.0; G(8,6) = 1.0;

            Qw = diag([ ...
                cfg.accel_noise_std_mps2^2, cfg.accel_noise_std_mps2^2, ...
                cfg.gyro_noise_std_radps^2, ...
                cfg.accel_bias_rw_std^2 * dt, cfg.accel_bias_rw_std^2 * dt, ...
                cfg.gyro_bias_rw_std^2 * dt]);
            Q_d = 0.5 * (G * Qw * G' + (G * Qw * G')');

            x = x_next;
            P = F * P * F' + Q_d;
            P = ensure_psd_m(P, cfg.min_eig_eps);
        end

        if has_g
            y_inn = z - H * x;
            S = H * P * H' + R_gnss;
            K = P * H' / S;
            x = x + K * y_inn;
            x(5) = wrap_angle_m(x(5));
            IKH = I8 - K * H;
            P = IKH * P * IKH' + K * R_gnss * K';
            P = ensure_psd_m(P, cfg.min_eig_eps);
        end

        mat_trace(i, :) = [in_tbl(i,1), x', trace(P)];
        e_vec = abs(x' - ref_tbl(i, 2:9));
        % 处理 +/- pi 周期边界
        e_vec(5) = abs(wrap_angle_m(x(5) - ref_tbl(i, 6)));
        state_err_hist(i) = max(e_vec);
        cov_tr_err_hist(i) = abs(trace(P) - ref_tbl(i, 10));
        if state_err_hist(i) > 1e-9 && first_diff_idx < 0
            first_diff_idx = i - 1;
        end
    end
    elapsed_ms = toc(t_start) * 1000.0;

    max_state_err = max(state_err_hist);
    max_cov_tr_err = max(cov_tr_err_hist);

    writematrix(mat_trace, fullfile(e08_dir, 'matlab_ekf_trace.csv'));

    %% 4. 保存报告
    report = struct();
    report.matlab_version = version;
    report.ekf_steps = n_steps;
    report.ekf_runtime_ms = elapsed_ms;
    report.ekf_mean_step_ms = elapsed_ms / n_steps;
    report.ekf_max_state_abs_err = max_state_err;
    report.ekf_max_cov_trace_abs_err = max_cov_tr_err;
    report.ekf_first_diff_gt_1e9_idx = first_diff_idx;
    report.lqr_K_max_abs_err = lqr_K_err;
    report.lqr_v_abs_err = lqr_v_err;
    report.lqr_w_abs_err = lqr_w_err;
    report.pid_v_abs_err = pid_v_err;
    report.pid_w_abs_err = pid_w_err;
    passed = (max_state_err < 1e-9) && (max_cov_tr_err < 1e-10) && ...
             (lqr_K_err < 1e-9) && (lqr_v_err < 1e-9) && (lqr_w_err < 1e-9) && ...
             (pid_v_err < 1e-9) && (pid_w_err < 1e-9);
    if passed
        report.status = 'PASS';
    else
        report.status = 'FAIL';
    end

    fid = fopen(fullfile(e08_dir, 'matlab_consistency_report.json'), 'w');
    fwrite(fid, jsonencode(report, 'PrettyPrint', true), 'char');
    fclose(fid);

    fprintf('=== MATLAB %s 跨语言数值一致性核对 ===\n', version);
    fprintf('LQR  |K| err=%.3e, |dv|=%.3e, |dw|=%.3e\n', lqr_K_err, lqr_v_err, lqr_w_err);
    fprintf('PID  |dv|=%.3e, |dw|=%.3e\n', pid_v_err, pid_w_err);
    fprintf('EKF  steps=%d, max|dx|=%.3e, max|dtr(P)|=%.3e, first_diff_idx=%d, runtime=%.2f ms\n', ...
        n_steps, max_state_err, max_cov_tr_err, first_diff_idx, elapsed_ms);
    fprintf('STATUS: %s\n', report.status);

    % 绘图（无头保存）
    f = figure('Visible', 'off', 'Position', [100 100 960 380]);
    subplot(1,2,1);
    semilogy(in_tbl(:,1), max(state_err_hist, 1e-16), 'LineWidth', 1.2);
    yline(1e-9, 'r--', 'Tol 1e-9');
    grid on; xlabel('Time [s]'); ylabel('Max |x_{MATLAB} - x_{Python}|');
    title('E08 EKF State Consistency (MATLAB vs Python)');
    subplot(1,2,2);
    semilogy(in_tbl(:,1), max(cov_tr_err_hist, 1e-16), 'Color', [0.85 0.33 0.10], 'LineWidth', 1.2);
    yline(1e-10, 'r--', 'Tol 1e-10');
    grid on; xlabel('Time [s]'); ylabel('|tr(P_{MATLAB}) - tr(P_{Python})|');
    title('E08 EKF Covariance Trace Consistency');
    saveas(f, fullfile(fig_dir, 'e08_matlab_ekf_consistency.png'));
    close(f);
end

function w = wrap_angle_m(angle)
    w = mod(angle + pi, 2*pi) - pi;
end

function P = ensure_psd_m(P, min_eig_eps)
    P = 0.5 * (P + P');
    [V, D] = eig(P);
    d = diag(D);
    if min(d) < min_eig_eps
        d = max(d, min_eig_eps);
        P = V * diag(d) * V';
        P = 0.5 * (P + P');
    end
end
