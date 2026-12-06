function x_traj = get_6DOF_trajectory(t)
    % Generates an Attitude Validation Trajectory for CDPR.
    % Focuses exclusively on Roll, Pitch, and Yaw workspace limits.
    
    x_traj = zeros(12,1); % State: [X,Y,Z, Roll,Pitch,Yaw, dX,dY,dZ, dRoll,dPitch,dYaw]
    
    % --- PHASE 1: LIFT OFF (0 to 5s) ---
    % Must lift safely to the center first to avoid snapping cables
    if t < 5
        progress = t / 5;
        alpha = 0.5 * (1 - cos(progress * pi));
        x_traj(3) = (1 - alpha)*(-0.2) + alpha*(0);
        
    % --- PHASE 2: PURE ROLL (5 to 15s) ---
    % Tilting side-to-side (X-axis rotation)
    elseif t >= 5 && t < 15
        t_loc = t - 5;
        progress = t_loc / 10;
        envelope = 0.5 * (1 - cos(progress * 2 * pi)); 
        
        x_traj(4) = deg2rad(20) * envelope * sin(2 * pi * progress); 
        
    % --- PHASE 3: PURE PITCH (15 to 25s) ---
    % Tilting front-to-back (Y-axis rotation)
    elseif t >= 15 && t < 25
        t_loc = t - 15;
        progress = t_loc / 10;
        envelope = 0.5 * (1 - cos(progress * 2 * pi));
        
        x_traj(5) = deg2rad(20) * envelope * sin(2 * pi * progress); 
        
    % --- PHASE 4: PURE YAW (25 to 35s) ---
    % Twisting around the vertical axis (Z-axis rotation)
    % Uses a larger angle to aggressively test the new crossed-cable geometry
    elseif t >= 25 && t < 35
        t_loc = t - 25;
        progress = t_loc / 10;
        envelope = 0.5 * (1 - cos(progress * 2 * pi));
        
        x_traj(6) = deg2rad(30) * envelope * sin(2 * pi * progress); 
        
    % --- PHASE 5: COUPLED ROTATION (ALL THREE) (35 to 45s) ---
    % Complex wobble combining all three axes simultaneously
    elseif t >= 35 && t < 45
        t_loc = t - 35;
        progress = t_loc / 10;
        envelope = 0.5 * (1 - cos(progress * 2 * pi));
        
        x_traj(4) = deg2rad(15) * envelope * sin(2 * pi * progress); % Roll
        x_traj(5) = deg2rad(15) * envelope * cos(2 * pi * progress); % Pitch
        x_traj(6) = deg2rad(25) * envelope * sin(4 * pi * progress); % Yaw
        
    % --- PHASE 6: STEADY HOLD (45s onwards) ---
    % Return to completely flat and level
    else
        x_traj(1:12) = 0; % Zero position and zero orientation
    end
end