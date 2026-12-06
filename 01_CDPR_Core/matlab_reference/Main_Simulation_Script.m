% --- Main Simulation Script: 6-DOF Animation & Plotting ---
clear all; close all; clc;

% Check for gains
if isfile('LQR_Gains.mat')
    load('LQR_Gains.mat'); 
else
    error('Run LQR_Design first to generate gains.'); 
end

% 1. Simulation Setup
t_span = [0 50]; % 50s to run the full rotational stress test trajectory
x0 = zeros(12, 1); 
x0(3) = -0.2; % MUST MATCH TRAJECTORY START: Start at the FLOOR

disp('Running 6-DOF Simulation...');
options = odeset('RelTol', 1e-6, 'AbsTol', 1e-9);

% 2. Run Integrator
[t_out, x_out] = ode15s(@(t,x) Core_Dynamics_Function(t, x, params), t_span, x0, options);

% Re-calculate Target Path for visualization and plotting (XYZ + Roll/Pitch/Yaw)
steps = length(t_out);
target_traj = zeros(steps, 6); % Store expected position AND orientation
for i = 1:steps
    s = get_6DOF_trajectory(t_out(i)); 
    target_traj(i,:) = s(1:6)';
end

% =========================================================================
%                        ANIMATION
% =========================================================================
f_anim = figure('Name', '6-DOF CDPR Animation', 'Color', 'w', 'Position', [100 100 800 600]);
axis equal; grid on; hold on;
view(3); % 3D View
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title('CDPR Real-Time Animation');

% Fixed Axis Limits (Rig Size + Margin)
xlim([-0.3 0.3]); ylim([-0.3 0.3]); zlim([-0.3 0.3]);

% --- 1. Draw Static Rig Frame ---
corners = params.A; 
top = [1 2 3 4 1]; bot = [5 6 7 8 5];
plot3(corners(top,1), corners(top,2), corners(top,3), 'k-', 'LineWidth', 2);
plot3(corners(bot,1), corners(bot,2), corners(bot,3), 'k-', 'LineWidth', 2);
for k=1:4 
    plot3([corners(k,1) corners(k+4,1)], ...
          [corners(k,2) corners(k+4,2)], ...
          [corners(k,3) corners(k+4,3)], 'k-', 'LineWidth', 1.5); 
end

% --- 2. Initialize Animation Objects ---
% Define faces of the cube (100mm)
faces = [1 2 3 4; 5 6 7 8; 1 2 6 5; 2 3 7 6; 3 4 8 7; 4 1 5 8];

% Draw initial Robot Patch
robot_patch = patch('Vertices', params.E_local, 'Faces', faces, ...
    'FaceColor', 'b', 'FaceAlpha', 0.5, 'EdgeColor', 'b');

% Draw Cables (8 Lines)
cable_lines = gobjects(8,1);
for k=1:8
    cable_lines(k) = plot3([0 0], [0 0], [0 0], 'Color', [0.6 0.6 0.6], 'LineWidth', 1);
end

% --- 3. Animation Loop ---
disp('Starting Real-Time Animation...');
skip_frame = 5; % Skip frames for smoother rendering speed

for i = 1:skip_frame:steps
    if ~isvalid(f_anim), break; end % Stop if user closes figure
    
    % Current State
    P = x_out(i, 1:3)';       
    theta = x_out(i, 4:6)';   
    
    % Rotation Matrix
    R = Euler_to_Rotation_Matrix(theta);
    
    % --- UPDATE CUBE VERTICES ---
    current_vertices = (R * params.E_local' + repmat(P, 1, 8))'; 
    set(robot_patch, 'Vertices', current_vertices);
    
    % --- UPDATE CABLES ---
    for k = 1:8
        A_k = params.A(k,:);
        E_k = current_vertices(k,:);
        set(cable_lines(k), 'XData', [A_k(1) E_k(1)], ...
                            'YData', [A_k(2) E_k(2)], ...
                            'ZData', [A_k(3) E_k(3)]);
    end
    
    drawnow;
    
    % Real-time sync pause
    if i > skip_frame
        dt = t_out(i) - t_out(i-skip_frame);
        pause(max(0.001, dt));
    end
end
disp('Animation Complete.');

% =========================================================================
%                        PLOT EXPECTED VS ACTUAL
% =========================================================================
disp('Generating Performance Plots...');
figure('Name', 'Expected vs Actual Trajectory', 'Color', 'w', 'Position', [150 150 900 600]);

% Translation Plots (Left Column)
trans_labels = {'X (m)', 'Y (m)', 'Z (m)'};
for j = 1:3
    subplot(3, 2, 2*j - 1);
    plot(t_out, target_traj(:, j), 'g--', 'LineWidth', 2); hold on;
    plot(t_out, x_out(:, j), 'b-', 'LineWidth', 1.2);
    ylabel(trans_labels{j});
    grid on;
    if j == 1
        title('Translation (Position)');
        legend('Expected', 'Actual', 'Location', 'best');
    end
    if j == 3
        xlabel('Time (s)');
    end
end

% Rotation Plots (Right Column)
rot_labels = {'Roll (rad)', 'Pitch (rad)', 'Yaw (rad)'};
for j = 1:3
    subplot(3, 2, 2*j);
    plot(t_out, target_traj(:, j+3), 'g--', 'LineWidth', 2); hold on;
    plot(t_out, x_out(:, j+3), 'r-', 'LineWidth', 1.2);
    ylabel(rot_labels{j});
    grid on;
    if j == 1
        title('Rotation (Attitude)');
        legend('Expected', 'Actual', 'Location', 'best');
    end
    if j == 3
        xlabel('Time (s)');
    end
end

% -------------------------------------------------------------------------
% Helper Function
% -------------------------------------------------------------------------
function R = Euler_to_Rotation_Matrix(theta)
    phi = theta(1); th = theta(2); psi = theta(3);
    c_phi = cos(phi); s_phi = sin(phi);
    c_th = cos(th); s_th = sin(th);
    c_psi = cos(psi); s_psi = sin(psi);
    
    Rx = [1 0 0; 0 c_phi -s_phi; 0 s_phi c_phi];
    Ry = [c_th 0 s_th; 0 1 0; -s_th 0 c_th];
    Rz = [c_psi -s_psi 0; s_psi c_psi 0; 0 0 1];
    
    R = Rz * Ry * Rx;
end

