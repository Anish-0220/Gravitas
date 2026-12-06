function W = calculate_W_matrix(P, R, A, E_local)
    % Calculates the 6x8 Structure Matrix (W)
    W = zeros(6, 8);
    for i = 1:8
        A_i = A(i, :)';
        E_local_i = E_local(i, :)';
        
        % 1. Attachment Point in Global Frame
        E_global_i = R * E_local_i + P;
        
        % 2. Cable Vector (Anchor - Robot) -> PULLING FORCE
        L_i = A_i - E_global_i; 
        
        % 3. Unit Vector
        l_norm = norm(L_i);
        if l_norm < 1e-9, u_i = zeros(3,1); else, u_i = L_i / l_norm; end
        
        % 4. Torque Lever Arm (Robot Center to Attachment)
        r_i = E_global_i - P; 
        
        % 5. Torque Vector
        tau_i = cross(r_i, u_i);
        
        W(1:3, i) = u_i;
        W(4:6, i) = tau_i;
    end
end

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

function W_rot = Euler_Rate_Converter(theta)
    phi = theta(1); th = theta(2);
    c_phi = cos(phi); s_phi = sin(phi);
    c_th = cos(th); t_th = tan(th);
    if abs(c_th) < 1e-9, W_rot = eye(3); else
        W_rot = [1, s_phi*t_th, c_phi*t_th; 0, c_phi, -s_phi; 0, s_phi/c_th, c_phi/c_th];
    end
end