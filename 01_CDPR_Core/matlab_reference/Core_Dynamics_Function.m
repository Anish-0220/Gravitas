function x_dot = Core_Dynamics_Function(t, x, params)
    % Simplified Physics Engine + Controller for 6-DOF CDPR
    
    % 1. Extract States
    P = x(1:3); 
    theta = x(4:6); 
    v = x(7:9); 
    omega = x(10:12); % Body frame angular velocity
    
    % 2. Calculate State Error (with mathematical consistency)
    x_ref = get_6DOF_trajectory(t);
    x_err = x - x_ref;
    
    % Wrap Euler angles to [-pi, pi] to prevent 360-degree flip commands
    x_err(4:6) = mod(x_err(4:6) + pi, 2*pi) - pi;
    
    % CRITICAL FIX: The LQR K-matrix was designed assuming states 10:12 are 
    % Euler Rates, but the physics engine tracks Body Rates (omega). 
    % We must convert omega to Euler Rates for the error vector so the math aligns.
    euler_rates = Euler_Rate_Converter(theta) * omega;
    x_err(10:12) = euler_rates - x_ref(10:12);
    
    % 3. LQR Control Law
    delta_T = -params.K * x_err;
    
    % Constrain tensions: Cables can only pull (min 0.01N) and motors have limits (max 50N)
    T_actual = max(0.01, min(100, params.T_eq + delta_T));
    
    % 4. Forward Kinematics & Wrench
    R = Euler_to_Rotation_Matrix(theta);
    W = calculate_W_matrix(P, R, params.A, params.E_local);
    
    % Wrench applied to the center of mass
    F_wrench = W * T_actual;
    
    % 5. Rigid Body Dynamics
    % Translation
    a_lin = (F_wrench(1:3) + params.F_g) / params.m;
    
    % Rotation (Euler's equations of motion)
    tau_body = R' * F_wrench(4:6); % Convert global torque to body frame torque
    gyro = cross(omega, params.I * omega);
    a_ang = params.I_inv * (tau_body - gyro);
    
    % Output state derivative
    x_dot = [v; euler_rates; a_lin; a_ang];
end