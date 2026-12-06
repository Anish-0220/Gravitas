function x_traj = get_6DOF_trajectory(t)
% PURE TRANSLATION VALIDATION TRAJECTORY
% Center → Right → Center → Back → Center → Up → Down → Center

x_traj = zeros(12,1);

amp = 0.12;        % Translation amplitude (meters)
Tseg = 3;          % Duration of each segment (seconds)

% -------- SEGMENT TIMING --------
% 0–3   : Center → +X
% 3–6   : +X → Center
% 6–9   : Center → +Y
% 9–12  : +Y → Center
% 12–15 : Center → +Z
% 15–18 : +Z → -Z
% 18–21 : -Z → Center

if t < 3
    % Center → +X
    s = t / Tseg;
    x_traj(1) = amp * s;

elseif t < 6
    % +X → Center
    s = (t-3)/Tseg;
    x_traj(1) = amp * (1 - s);

elseif t < 9
    % Center → +Y
    s = (t-6)/Tseg;
    x_traj(2) = amp * s;

elseif t < 12
    % +Y → Center
    s = (t-9)/Tseg;
    x_traj(2) = amp * (1 - s);

elseif t < 15
    % Center → +Z
    s = (t-12)/Tseg;
    x_traj(3) = amp * s;

elseif t < 18
    % +Z → -Z
    s = (t-15)/Tseg;
    x_traj(3) = amp * (1 - 2*s);

elseif t < 21
    % -Z → Center
    s = (t-18)/Tseg;
    x_traj(3) = -amp * (1 - s);

else
    % Hold at center
    x_traj(1:3) = 0;
end

% --------- LOCK ROTATION ----------
x_traj(4:12) = 0;

% --------- VELOCITIES (for LQR smoothness) ----------
v = zeros(3,1);

if t < 3
    v(1) = amp / Tseg;
elseif t < 6
    v(1) = -amp / Tseg;
elseif t < 9
    v(2) = amp / Tseg;
elseif t < 12
    v(2) = -amp / Tseg;
elseif t < 15
    v(3) = amp / Tseg;
elseif t < 18
    v(3) = -2*amp / Tseg;
elseif t < 21
    v(3) = amp / Tseg;
end

x_traj(7:9) = v;

end
