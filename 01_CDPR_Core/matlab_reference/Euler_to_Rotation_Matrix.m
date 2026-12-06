function R = Euler_to_Rotation_Matrix(theta)
% Converts ZYX Euler angles (phi, theta, psi) into a 3x3
% rotation matrix R.
% R = Rz(psi) * Ry(theta) * Rx(phi)

phi = theta(1);   % Roll (around x)
th  = theta(2);   % Pitch (around y)
psi = theta(3);   % Yaw (around z)

% Pre-calculate sines and cosines
c_phi = cos(phi);
s_phi = sin(phi);
c_th = cos(th);
s_th = sin(th);
c_psi = cos(psi);
s_psi = sin(psi);

% Rotation matrix for X-axis (Roll)
Rx = [1,   0,     0;
      0, c_phi, -s_phi;
      0, s_phi,  c_phi];

% Rotation matrix for Y-axis (Pitch)
Ry = [c_th,  0, s_th;
         0,  1,    0;
      -s_th, 0, c_th];

% Rotation matrix for Z-axis (Yaw)
Rz = [c_psi, -s_psi, 0;
      s_psi,  c_psi, 0;
          0,      0, 1];

% Full rotation matrix
R = Rz * Ry * Rx;

end