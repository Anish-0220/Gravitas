function T_eq = Equilibrium_Tension_Solver(params, P_des, R_des)
% Calculates the equilibrium tensions (T_eq) required to hover
% at a specific desired position (P_des) and rotation (R_des).

% 1. Get geometry at the DESIRED point (not just 0,0,0)
W_eq = calculate_W_matrix(P_des, R_des, params.A, params.E_local);

% 2. Define the static wrench to counteract gravity
% Force must be upward (+mg), Torque must be zero.
F_wrench_static = [-params.F_g; 0; 0; 0];

% 3. Solve the static equation: W_eq * T_eq = F_wrench_static
% We use lsqnonneg to ensure tensions are positive (cables can't push).
options = optimset('Display','off'); % Suppress output
[T_eq, resnorm] = lsqnonneg(W_eq, F_wrench_static, options);

% Check if the solution is valid
if resnorm > 1e-4
    warning('High residual in tension calculation. The target might be unreachable.');
end

end