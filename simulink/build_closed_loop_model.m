% E08: Simulink 闭环单轮车离散跟踪模型自动搭建脚本 (MATLAB R2021b)
% 运行前提：已安装 MATLAB R2021b + Simulink

modelName = 'unicycle_closed_loop';
if bdIsLoaded(modelName)
    close_system(modelName, 0);
end
new_system(modelName);
open_system(modelName);

add_block('simulink/Sources/Constant', [modelName '/Ref_State'], 'Value', '[1.5; 0; 0]', 'Position', [50 100 120 130]);
add_block('simulink/Math Operations/Sum', [modelName '/Error_Sum'], 'Inputs', '+-', 'Position', [180 100 210 130]);
add_block('simulink/Math Operations/Gain', [modelName '/LQR_Gain'], 'Gain', 'K', 'Multiplication', 'Matrix(K*u)', 'Position', [260 95 330 135]);
add_block('simulink/Discontinuities/Saturation', [modelName '/Actuator_Sat'], 'UpperLimit', '3.0', 'LowerLimit', '0.0', 'Position', [390 95 430 135]);
add_block('simulink/Discrete/Discrete-Time Integrator', [modelName '/Plant_Int'], 'SampleTime', '0.01', 'Position', [500 95 540 135]);
add_block('simulink/Sinks/Scope', [modelName '/State_Scope'], 'Position', [620 95 660 135]);

add_line(modelName, 'Ref_State/1', 'Error_Sum/1');
add_line(modelName, 'Error_Sum/1', 'LQR_Gain/1');
add_line(modelName, 'LQR_Gain/1', 'Actuator_Sat/1');
add_line(modelName, 'Actuator_Sat/1', 'Plant_Int/1');
add_line(modelName, 'Plant_Int/1', 'State_Scope/1');
add_line(modelName, 'Plant_Int/1', 'Error_Sum/2', 'autorouting', 'on');

set_param(modelName, 'StopTime', '20.0', 'FixedStep', '0.01', 'Solver', 'FixedStepDiscrete');
save_system(modelName, fullfile(fileparts(mfilename('fullpath')), [modelName '.slx']));
disp('Simulink model generated successfully.');
