%{
% --- LQR Design Script (Tensegrity-Stabilized, Singularity-Free) ---
clear all; close all; clc;

% 1. Parameters
params = struct();
params.m = 0.5;   % Mass = 500 grams
params.g = 9.81;

I_val = (params.m * (0.1^2)) / 6; 
params.I = diag([I_val, I_val, I_val]); 
params.I_inv = inv(params.I);

% 2. Geometry 
% FIX: Breaking the perfect cube symmetry to prevent the Center-of-Mass Singularity.
% Making the outer rig slightly rectangular ensures cables generate torque.
Hx = 0.35; 
Hy = 0.25; 
Hz = 0.30; 

params.A = [
     Hx,  Hy,  Hz;   Hx, -Hy,  Hz;  -Hx, -Hy,  Hz;  -Hx,  Hy,  Hz; 
     Hx,  Hy, -Hz;   Hx, -Hy, -Hz;  -Hx, -Hy, -Hz;  -Hx,  Hy, -Hz  
];

% End-Effector (100mm Cube remains a perfect cube)
s = 0.05; 
params.E_local = [
    s, s, s; s, -s, s; -s, -s, s; -s, s, s; 
    s, s, -s; s, -s, -s; -s, -s, -s; -s, s, -s 
];

% 3. Linearization Point & Tensegrity Prestress
P_eq = [0; 0; 0];
R_eq = eye(3);
params.F_g = [0; 0; -params.m*params.g];
W_eq = calculate_W_matrix(P_eq, R_eq, params.A, params.E_local);
F_wrench_static = [-params.F_g; 0; 0; 0];

% Enforce Strict Positive Prestress with Error Handling
options = optimoptions('lsqlin', 'Display', 'off');
[T_eq_test, ~, ~, exitflag] = lsqlin(eye(8), zeros(8,1), [], [], W_eq, F_wrench_static, 5*ones(8,1), 50*ones(8,1), [], options);

if exitflag <= 0 || isempty(T_eq_test)
    error('Prestress Failed: Cables cannot mathematically balance gravity at >= 5N. Check geometry!');
end
params.T_eq = T_eq_test;

% 4. State Space Matrices (A and B)
A = zeros(12, 12);
A(1:3, 7:9) = eye(3);   % d(Position)/dt = Velocity
A(4:6, 10:12) = eye(3); % d(Euler)/dt = Euler Rates

B = zeros(12, 8);
B(7:9, :) = (1/params.m) * W_eq(1:3, :);
B(10:12, :) = params.I_inv * W_eq(4:6, :);

% 5. LQR Tuning
%Q = eye(12);
%Q(1:3,1:3) = Q(1:3,1:3) * 1000;   % Translation
%Q(4:6,4:6) = Q(4:6,4:6) * 500;    % Rotation 
%Q(7:12,7:12) = Q(7:12,7:12) * 10; % Damping

%R = eye(8) * 0.1; 

% 5. LQR Tuning (Optimized for aggressive tracking)
Q = eye(12);
Q(1:3,1:3) = Q(1:3,1:3) * 5000;   % Translation (Increased to fight cross-coupling)
Q(4:6,4:6) = Q(4:6,4:6) * 8000;   % Rotation (Massively increased to fix the lazy tracking)
Q(7:12,7:12) = Q(7:12,7:12) * 50; % Damping (Increased slightly to prevent overshoot)

% Reduce penalty on control effort (Let the motors work harder!)
R = eye(8) * 0.005;

[K, S, e] = lqr(A, B, Q, R);
params.K = K;
params.k_cable = 800.0; 

save('LQR_Gains.mat', 'params');
disp('Tensegrity-Stabilized Gains Saved.');
disp(['Min Prestress: ' num2str(min(params.T_eq)) ' N']);

%}

% --- LQR Design Script (Pure Rectangular Prism Tensegrity) ---
clear all; close all; clc;

% 1. Parameters
params = struct();
params.m = 0.5;   % Mass = 500 grams
params.g = 9.81;

I_val = (params.m * (0.1^2)) / 6; 
params.I = diag([I_val, I_val, I_val]); 
params.I_inv = inv(params.I);

% 2. Rigid Body Geometry (The Clean Rectangular Prism Fix)
% A pristine, non-twisted box. By making X, Y, and Z slightly different, 
% the cross product never cancels out, breaking the singularity 
% naturally while plotting perfectly.
sx = 0.09; % 180mm Width
sy = 0.04; % 80mm Depth
sz = 0.039; % 78mm Height

params.E_local = [
     sx, -sy,  sz;   sx,  sy,  sz; 
    -sx,  sy,  sz;  -sx, -sy,  sz; 
     sx, -sy, -sz;   sx,  sy, -sz; 
    -sx,  sy, -sz;  -sx, -sy, -sz 
    ];

% 3. Standard Cubic Outer Rig (Restored to perfect chronological order)
H = 0.25; 
params.A = [
    H,  H,  H;   H, -H,  H;  -H, -H,  H;  -H,  H,  H; 
    H,  H, -H;   H, -H, -H;  -H, -H, -H;  -H,  H, -H  
    ];

% 4. Linearization Point & Tensegrity Prestress
P_eq = [0; 0; 0];
R_eq = eye(3);
params.F_g = [0; 0; -params.m*params.g];
W_eq = calculate_W_matrix(P_eq, R_eq, params.A, params.E_local);
F_wrench_static = [-params.F_g; 0; 0; 0];

% Enforce Strict Positive Prestress
options = optimoptions('lsqlin', 'Display', 'off');
[T_eq_test, ~, ~, exitflag] = lsqlin(eye(8), zeros(8,1), [], [], W_eq, F_wrench_static, 5*ones(8,1), 50*ones(8,1), [], options);

if exitflag <= 0 || isempty(T_eq_test)
    error('Prestress Failed: Cables cannot mathematically balance gravity at >= 5N.');
end
params.T_eq = T_eq_test;

% 5. State Space Matrices & LQR Tuning
A = zeros(12, 12);
A(1:3, 7:9) = eye(3);   
A(4:6, 10:12) = eye(3); 

B = zeros(12, 8);
B(7:9, :) = (1/params.m) * W_eq(1:3, :);
B(10:12, :) = params.I_inv * W_eq(4:6, :);

Q = eye(12);
Q(1:3,1:3) = Q(1:3,1:3) * 5000;   
Q(4:6,4:6) = Q(4:6,4:6) * 8000;   
Q(7:12,7:12) = Q(7:12,7:12) * 50; 

R = eye(8) * 0.005; 

[K, S, e] = lqr(A, B, Q, R);
params.K = K;
params.k_cable = 800.0; 

save('LQR_Gains.mat', 'params');
disp('Rectangular Prism Gains Saved Successfully.');
disp(['Min Prestress: ' num2str(min(params.T_eq)) ' N']);