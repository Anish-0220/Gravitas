function W_rot = Euler_Rate_Converter(theta)
    % Converts body-frame angular velocity to Euler angle rates
    
    phi = theta(1); % Roll
    th  = theta(2); % Pitch
    
    % --- THE SHIELD: SOFT CLAMP ---
    % We mathematically limit pitch to 89 degrees strictly for the trig 
    % calculation. This ensures c_th never hits 0, preventing Gimbal Lock 
    % crashes without altering the ODE solver's actual state vector.
    limit = deg2rad(89); 
    th_safe = max(-limit, min(limit, th));
    
    c_phi = cos(phi);
    s_phi = sin(phi);
    c_th = cos(th_safe);
    t_th = tan(th_safe);
    
    % Standard ZYX Euler rate transformation matrix
    W_rot = [1,   s_phi * t_th,   c_phi * t_th;
             0,   c_phi,         -s_phi;
             0,   s_phi / c_th,   c_phi / c_th];
end