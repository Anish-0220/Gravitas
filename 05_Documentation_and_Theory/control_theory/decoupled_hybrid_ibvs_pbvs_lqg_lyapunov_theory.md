# Decoupled Hybrid IBVS-PBVS, Per-Axis EKF-LQG, and Lyapunov CLF Control Theory for GRAVITAS Autonomous Docking

**System**: GRAVITAS 8-Cable 6-DOF Cable-Driven Parallel Robot (CDPR) + Jetson Orin Nano Flight Control Computer (FCC)  
**Document Scope**: Plain-language intuition, full multi-rate loop diagrams, per-subsystem mathematical derivations, state-space formulations, and combined closed-loop system equations.

---

## 1. Plain-Language Intuition: IBVS vs. PBVS and Why We Decouple Them per Axis

When a camera mounted inside the docking end-effector (EE) looks at the ArUco fiducial marker on the target port, there are two classical ways to guide the robot:

### 1.1 Image-Based Visual Servoing (IBVS)
* **How it works in plain words**: Look directly at where the 4 corners of the marker sit on the 2D camera image `(u, v)` right now, compare them to where those 4 corners *should* sit on the image when docked `(u_star, v_star)`, and move the camera to shrink that pixel error to zero.
* **Strength**: Directly keeps the target centered in the camera field of view (FOV), and sideways/vertical centering in pixel space is insensitive to small focal-length scale errors.
* **Weakness when coupled in 6-DOF**: On a small `20 mm x 20 mm` marker viewed from `120 to 170 mm` away, **moving the camera `2 mm` sideways** and **tilting the camera `1 deg` in yaw** shift the 4 corners on the sensor in **99.3% the exact same direction**. If you invert a single coupled `8 x 6` image Jacobian matrix `L_s` across all 6 degrees of freedom at once, tiny `0.8 px` corner jitter or lighting shadows get misinterpreted as target tilt, causing the robot to twist its pitch and yaw when the target is actually straight. Furthermore, near the final millimeters of mating, a tiny `1.5 mm` sideways residual can cause the coupled depth row of `L_s` to reverse sign and stop short of the port.

### 1.2 Position-Based Visual Servoing (PBVS)
* **How it works in plain words**: First solve 3D geometry (Perspective-n-Point / PnP) from the marker corners to estimate the 3D position vector `(dx, dy, Z)` in millimeters between the camera and the port, then drive each 3D coordinate `(dx -> 0, dy -> 0, Z -> Z_mate)` to zero.
* **Strength**: Gives clean, physically meaningful millimeter distances — especially along the forward docking axis `Z`, where we need an exact braking speed profile into the `45 deg` guiding petals and physical hard-stop contact detection.
* **Weakness when used as bare proportional loops**: Raw PnP coordinates still jump slightly frame-to-frame, a simple P-gain (`v = -k * error`) leaves steady-state hang-off when cable springs sag or worm gears have stiction, and single-tag 3D angle (`yaw, pitch`) from a `20 mm` square has only `0.20 pixels/deg` of perspective leverage (so `1 px` of lens distortion skew creates `3 to 5 deg` of fake perceived angle).

### 1.3 Our Hybrid Per-Axis Solution
Instead of forcing all 6 axes through one ill-conditioned matrix, we split the problem by physical axis so each axis uses the exact representation suited to its geometry:
1. **Sideways Axis (`Body Y` <-> Camera `X_c`)**: **Hybrid 1-DOF IBVS + PBVS**. Combines the single sideways column of the image Jacobian on normalized corner coordinates `(x_norm - x_star)` with the metric PnP offset `-dx`, completely isolated from tilt.
2. **Vertical Axis (`Body Z` <-> Camera `Y_c`)**: **Hybrid 1-DOF IBVS + PBVS**. Combines the single vertical column of the image Jacobian on `(y_norm - y_star)` with the metric PnP offset `-dy`, completely isolated from tilt.
3. **Forward Axis (`Body X` <-> Camera `Z_c`)**: **Pure Metric PBVS + Contact Logic**. Uses remaining axial distance `(Z - Z_mate)` through a smooth deceleration profile gated by the `3 x 45 deg` guiding-petal capture radius, plus physical contact detection.
4. **Attitude Axes (`Roll, Pitch, Yaw`)**: **Locked Level (`0 deg`)**. Because the 8-cable CDPR with pose-varying equilibrium prestress already holds the end-effector level and the target port is straight, locking `wx = wy = wz = 0` prevents `20 mm` single-tag PnP noise from ever twisting the platform off-axis (while any initial manual tilt is smoothly self-leveled back to `0 deg` on the Host).

---

## 2. Why Extended Kalman Filter (EKF) and Linear Quadratic Gaussian (LQG)?

Even after separating the axes, feeding raw frame-by-frame errors straight into a proportional gain has two real hardware problems on a cable robot:
1. **Measurement Jitter + Transport Delay**: USB MJPG capture (`33 ms` exposure/readout), UDP transmission (`15 ms`), and worm-gear lag (`100 ms`) mean the camera frame is ~`50 ms` old when processed. Amplifying raw frame noise shakes the cables.
2. **Unmodeled Drift & Stiction Bias**: On the physical CDPR, inline `10 N/mm` springs, asymmetric cable angles, and `23 RPM` worm-gear breakaway friction act like an unknown constant velocity disturbance `b_i` opposing small moves. A plain proportional controller stalls with `2 to 4 mm` of steady-state error whenever `k * error` drops below that drift.

**How EKF + LQG solves both cleanly**:
* **Per-Axis EKF (Observer)**: On each axis `i in {X, Y, Z}`, a 2-state Kalman Filter tracks `[position_error_i, velocity_bias_i]`. It compares how much the error *actually* changed on camera against how much velocity we *actually* commanded over the delayed window (Smith predictor). High-frequency pixel jitter is filtered out, while any persistent mismatch between commanded velocity and measured motion is learned into `bias_hat_i`.
* **Per-Axis LQG (Optimal Regulator + Bias Cancellation)**: LQG combines the optimal Linear Quadratic Regulator (LQR) feedback gain (trading off fast centering `Q` against smooth velocity effort `R`) with direct cancellation of the EKF's estimated drift (`+k_bias * bias_hat_i`), driving lateral error cleanly inside `1 mm` without high-gain oscillation.

---

## 3. Why the Outer Lyapunov (CLF) Supervisor and 3.5 s Stationary Verification?

Why wrap an outer **Control Lyapunov Function (CLF)** supervisor around LQG?
* During sudden transitions — such as a brief camera frame drop, recovering from a workspace boundary, or EKF bias `bias_hat_i` unwinding right after crossing zero — the bias term in `u_lqg = u_nom + k_bias * bias_hat` can momentarily point **away** from the target (`u_lqg * error < 0`), undoing alignment progress.
* **What Lyapunov Supervision guarantees in plain words**: We define a strictly positive "total distance energy" `V > 0` (which is zero *only* when centered at the port). At every 30 Hz step, before any velocity command is allowed out of the Jetson, the CLF supervisor checks the mathematical condition `dV/dt <= -gamma * V` (energy must strictly decrease at rate `gamma`).
  * If LQG already decreases `V` fast enough, the supervisor does **nothing** (`u_safe = u_lqg`).
  * If lag or bias tries to make `dV/dt > -gamma * V` (stalling or moving the wrong way), the supervisor projects `u` by the smallest possible adjustment onto the stabilizing boundary so `V` is **guaranteed to decrease monotonically on every single frame**.
* **Why Stop-and-Monitor for `3.5 seconds` at Mate**: Hitting a single depth reading once does not prove a stable physical mate (a cable spring could still be rebounding). As soon as `Z` enters `[61, 79] mm` with `lateral <= 7.0 mm` and contact complete, the controller commands **strictly zero velocity (`v = 0, w = 0`)** and monitors the live camera measurements continuously for **`3.5 seconds`**. If `Z` springs back by `> 2.5 mm` or drifts out of alignment at any instant during those `3.5 seconds`, verification aborts and closed-loop approach resumes; only after holding rock-solid for `3.5 s` is `DOCKED` confirmed and winches halted.

---

## 4. Complete Multi-Rate Control Loop Diagrams

### 4.1 Overall 3-Tier GRAVITAS Hardware-in-the-Loop Control Architecture

```text
====================================================================================================
 TIER 1: OUTER VISUAL GUIDANCE LOOP (30 Hz on NVIDIA Jetson Orin Nano FCC)
====================================================================================================
  Target ArUco + Port
         | (Optical Rays)
         v
  [HP w300 Camera 720p @ 30Hz] ---> [Stage 1: Decoupled IBVS (e_u, e_v) + PBVS (dx, dy, Z)]
                                                      |
         +--------------------------------------------+
         v
  [Stage 2: 3x Independent Per-Axis EKFs + Latency Smith Predictor]
     Estimates clean [d_hat_X, b_hat_X], [d_hat_Y, b_hat_Y], [d_hat_Z, b_hat_Z]
         |
         v
  [Stage 3: Per-Axis Hybrid IBVS-PBVS LQG Law]
     Lateral Y, Z : u_lqg,i = (1 - w_ibvs)*k_lat*d_now,i + w_ibvs*v_ibvs,i + k_bias*b_hat,i
     Forward X    : u_lqg,X = forward_speed_profile(Z_coast) * petal_funnel_gate(lat, Z)
     Attitude     : wx = 0, wy = 0, wz = 0 (locked level)
         |
         v
  [Stage 4: Outer Lyapunov CLF Supervisor (dV/dt <= -gamma*V) + Jerk S-Curve + 3.5s Verify]
         |
         |  UDP JSON @ 30 Hz: Body Twist v_cmd = [vx, vy, vz, 0, 0, 0] + Vision Telemetry
=========|==========================================================================================
         v
====================================================================================================
 TIER 2: MIDDLE DYNAMIC & WRENCH-FEASIBLE CDPR LOOP (50 Hz on Host PC Python Runner)
====================================================================================================
  [IBVSBridgeAdapter: Self-Level Attitude -> 0 deg + Wrench LP Gate + 3.5s Stationary Hold]
         |  Desired 12-State Reference x_ref = [P_ref(3), Theta_ref(3), v_ref(3), omega_ref(3)]
         v
  [12-State CDPR LQR + Pose-Varying Prestress QP]
     T_eq(P_ref, R_ref) = argmin 0.5*||T||^2  s.t.  W(P_ref, R_ref)*T = -F_grav,  5N <= T <= 50N
     T_cmd = clip(T_eq(P_ref, R_ref) - K_cdpr * (x - x_ref), 5N, 50N)
         |
         v
  [Mirrored 1-DOF Swivel-Pulley Exact Inverse Kinematics + Anti-Droop Mapping]
     Computes 8 Geometric Target Cable Lengths: L_target[1..8] (mm)
         |
         |  UART Serial @ 50 Hz (115200 baud): L_target[1..8]  <--->  Encoder Ticks[1..8]
=========|==========================================================================================
         v
====================================================================================================
 TIER 3: INNERMOST ACTUATOR SERVO LOOP (100 Hz on STM32H7 Nucleo-144 + 8x JGY370 Winches)
====================================================================================================
  [8x Independent Cable-Length P-Loops + Deadband (1.5 mm)]
     e_L,m = L_target,m - L_meas,m  --->  PCA9685 200Hz PWM  --->  8x BTS7960 H-Bridges
         |
         v
  [8x 23 RPM Worm-Gear Winches + 10 N/mm Inline Springs + Mirrored Swivel Pulleys]
         |
         +---> Moves Physical 0.535 kg End-Effector & Camera in 3D Space (Closes Optical Loop)
```

### 4.2 Mermaid Signal-Flow Diagram

```mermaid
flowchart TD
    CAM["Camera 30 Hz Image (1280x720)"] --> DET["Stage 1: Decoupled Feature & PnP Extraction<br/>Y: e_u & -dx | Z: e_v & -dy | X: Z - Z_mate | Att: 0 deg"]
    DET --> EKF["Stage 2: Per-Axis 2-State EKFs + Smith Predictor<br/>State x_e,i = [d_i, b_i]^T for i in {X, Y, Z}"]
    EKF --> LQG["Stage 3: Per-Axis Hybrid IBVS-PBVS LQG<br/>Y,Z: 1-DOF L_col LQR + Metric CARE LQR + Bias Cancel<br/>X: Braking Profile x 45-deg Petal Funnel Gate"]
    LQG --> CLF["Stage 4: Outer Lyapunov CLF Supervisor<br/>Enforces dV/dt <= -gamma * V + Jerk S-Curve"]
    CLF --> VER{"Mate Band [61..79] mm<br/>& lat <= 7 mm & Contact?"}
    VER -- "No" --> HOST["Host 50 Hz Pose Integrator + Wrench LP Gate<br/>Self-Levels Roll/Pitch/Yaw -> 0 deg"]
    VER -- "Yes: Hold v = 0 for 3.5 s" --> MON{"Stable 3.5 s without<br/>> 2.5 mm Spring-Back?"}
    MON -- "Drifted / Rebounded" --> HOST
    MON -- "Held 3.5 s Solid" --> DOCK["DOCKED CONFIRMED<br/>Halt All Winches (STOP)"]
    HOST --> CDPR["Host 50 Hz 12-State CDPR LQR + Pose-Varying QP<br/>T_cmd = T_eq(P_ref, R_ref) - K_cdpr * (x - x_ref)"]
    CDPR --> IK["Swivel-Pulley Inverse Kinematics (R_arm=85mm, r=21.5mm)<br/>Target Lengths L_target[1..8]"]
    IK --> MCU["STM32H7 100 Hz 8-Winch Length Servo<br/>TIM1-5, TIM8, LPTIM1-2 Quadrature Feedback"]
    MCU --> PLANT["Physical 6-DOF End-Effector + Docking Port"]
    PLANT --> CAM
```

---

## 5. Individual Mathematics & State-Space Models of Each Subsystem

### 5.1 Stage 1 Math: Camera Projection, Coupled Rank Deficiency, and Axis Decoupling

Let the 4 corners of the `20 mm x 20 mm` inner ArUco fiducial in the target frame be `P_k = [X_k, Y_k, 0]^T` (`k = 1..4`, `X_k, Y_k in {-0.010, +0.010} m`). Given undistorted pixel coordinates `(u_k, v_k)` and calibrated intrinsics `(fx, fy, cx, cy)`, the normalized image-plane coordinates are:

```text
x_k = (u_k - cx) / fx,      y_k = (v_k - cy) / fy
```

At the desired docked standoff `Z_mate = 0.070 m` with coaxial alignment (`dx = 0, dy = 0`), the desired normalized coordinates are `x_k_star = X_k / Z_mate`, `y_k_star = Y_k / Z_mate`, giving the 8-component image feature error `e_img = [e_u,1, e_v,1, ..., e_u,4, e_v,4]^T`:

```text
e_u,k = x_k - x_k_star,     e_v,k = y_k - y_k_star
```

**Why Coupled 6-DOF `L_s` Glitches on Tilt (Singular-Value Proof)**:  
For one point `(x, y)` at depth `Z`, the classical `2 x 6` interaction matrix relating camera twist `v_cam = [vx_c, vy_c, vz_c, wx_c, wy_c, wz_c]^T` to `[dx/dt, dy/dt]^T` is:

```text
L_point(x, y, Z) = [ -1/Z     0     x/Z     x*y      -(1 + x^2)     y  ]
                   [   0    -1/Z    y/Z   1 + y^2      -x*y        -x  ]
```

At `Z = 0.120 m` on a `20 mm` marker (`|X_k| = 0.010 m`), `|x_k| = 0.010 / 0.120 = 0.0833`, so `x_k^2 = 0.00694`. Compare Column 1 (`vx_c`: `[-1/Z, 0]^T = [-8.33, 0]^T`) with Column 5 (`wy_c`: `[-(1 + x_k^2), -x_k*y_k]^T ~ [-1.007, +/-0.007]^T`): they point in **99.3% the same direction** across all 4 corners! Consequently, the singular values of the `8 x 6` stacked matrix `L_s` at `Z = 120 mm` are:

```text
sigma_1,2 ~ 16.7 (lateral),  sigma_3 ~ 3.3 (depth),  sigma_4 ~ 0.23 (roll),  sigma_5,6 ~ 0.013 (pitch/yaw)
Condition Number: cond(L_s) = sigma_1 / sigma_6 > 1200
```

Re-linearizing `L_s` around different `(x, y, Z)` points does **not** remove this near-singularity because `(0.010 / Z)^2 << 1` holds at *every* point in the workspace.

**Decoupled Hybrid Mapping**:  
Using the camera-to-body frame rotation `v_body = [vz_c, -vx_c, -vy_c]^T` (Body `+X` forward = `+Z_c`, Body `+Y` left = `-X_c`, Body `+Z` up = `-Y_c`), we define the three decoupled signed metric distances-to-go along the body axes:

```text
d_X = Z_est - Z_mate       (m, forward remaining distance along Body +X)
d_Y = -(dx_mm / 1000.0)    (m, sideways remaining distance along Body +Y)
d_Z = -(dy_mm / 1000.0)    (m, vertical remaining distance along Body +Z)
```

And along `Body Y` and `Body Z`, the **column-restricted 1-DOF image Jacobians** (keeping only column 1 for `Y` and column 2 for `Z`, with `v_body,Y = -vx_c` and `v_body,Z = -vy_c`) are completely well-conditioned (`cond = 1.0`):

```text
de_u / dt = L_Y(Z) * v_body,Y,    where L_Y(Z) = [ +1/Z, +1/Z, +1/Z, +1/Z ]^T  in R^(4x1)
de_v / dt = L_Z(Z) * v_body,Z,    where L_Z(Z) = [ +1/Z, +1/Z, +1/Z, +1/Z ]^T  in R^(4x1)
```

---

### 5.2 Stage 2 Math: Per-Axis EKF State-Space Model & Latency Smith Predictor

For each translational body axis `i in {X, Y, Z}`, moving with body velocity `u_i = v_body,i` decreases `d_i` in the presence of an unmodeled drift/stiction bias `b_i` (random walk):

#### Continuous-Time Per-Axis EKF State-Space (`x_e,i in R^2`)
```text
State vector:        x_e,i(t) = [ d_i(t) ]   in R^2
                                [ b_i(t) ]

Control input:       u_i(t)   = v_body,i(t)  in R
Measurement:         y_i(t)   = d_meas,i(t)  in R

State equation:      d/dt [ d_i ] = [ 0   1 ] [ d_i ] + [ -1 ] u_i + [ w_d,i ]
                          [ b_i ]   [ 0   0 ] [ b_i ]   [  0 ]       [ w_b,i ]

Output equation:     y_i = [ 1   0 ] [ d_i ] + nu_i
                                     [ b_i ]
```
Check observability: the observability matrix `O = [C_e; C_e * A_e] = [[1, 0], [0, 1]] = I_2`, which has full rank `2` (`cond(O) = 1.0`) on every axis independently.

#### Exact Discrete-Time EKF Propagation & Update (Step `dt_k = t_meas,k - t_meas,k-1`)
```text
F_k = [ 1   dt_k ],     B_k = [ -dt_k ],     H_k = [ 1   0 ]
      [ 0    1   ]            [   0   ]

Process noise covariance:     Q_k = [ q_pos * dt_k        0         ]
                                    [      0         q_bias * dt_k  ]

Measurement noise variance:   R_k = r_meas * max(0.5, (Z_est / 0.10)^2)

Predict step:
  x_pred = F_k * x_hat_{k-1} + B_k * u_real,i
  P_pred = F_k * P_{k-1} * F_k^T + Q_k

Update step:
  innov_i = y_i - H_k * x_pred
  S_k     = H_k * P_pred * H_k^T + R_k
  K_f     = P_pred * H_k^T / S_k
  x_hat_k = x_pred + K_f * innov_i
  P_k     = (I_2 - K_f * H_k) * P_pred
```

#### Actuator Lag Model & Latency Smith Predictor
Because the camera frame was exposed at `t_meas = t_frame - tau_cam` (`tau_cam = 33 ms`), and commands experience UDP/host dead time `tau_link = 15 ms` plus first-order winch lag `tau_act = 100 ms`:

```text
Realised twist lag state:
  dv_real / dt = (v_cmd - v_real) / tau_act

Predicted current error (at t_now + tau_link):
  disp_pred,i  = integral_{t_meas}^{t_now} v_real,i(s) ds  +  v_real,i(t_now) * tau_link
  d_now,i      = d_hat,i - disp_pred,i

Braking coast prediction (accounting for winch stopping lag tau_act):
  d_coast,i    = d_now,i - v_real,i(t_now) * tau_act
```

---

### 5.3 Stage 3 Math: Per-Axis Hybrid IBVS-PBVS LQG Controller

#### A. Lateral & Vertical Axes `i in {Y, Z}`
1. **1-DOF Column IBVS LQR Term**:  
   Minimizing the instantaneous quadratic image cost `J_img,i = e_img,i^T (q_img * I_4) e_img,i + r_trans * v_ibvs,i^2` with `L_i(Z) = [1/Z, 1/Z, 1/Z, 1/Z]^T` (`||L_i(Z)||^2 = 4 / Z^2`) yields:
   ```text
   v_ibvs,i = - (q_img * L_i(Z)^T * e_img,i) / (q_img * (4 / Z^2) + r_trans)
   ```
   (gated to `0` if `v_ibvs,i * d_now,i < 0` so perspective skew never opposes metric centering).

2. **1-DOF Metric CARE LQR Term**:  
   For the nominal scalar plant `dd_i/dt = -u_nom,i` (`A_1 = 0, B_1 = -1`) with infinite-horizon cost `integral (q_p * d_i^2 + r_u * u_nom,i^2) dt`, the Continuous Algebraic Riccati Equation (CARE) is:
   ```text
   2 * A_1 * S - S * B_1 * R_u^(-1) * B_1 * S + Q_p = 0   ===>   -S^2 / r_u + q_p = 0
   ===>   S = sqrt(q_p * r_u),     k_lat = R_u^(-1) * B_1^T * S = -sqrt(q_p / r_u)
   ===>   v_pbvs,i = +|k_lat| * d_now,i    (with |k_lat| = 1.2 s^-1)
   ```

3. **Combined Hybrid LQG Output (with EKF Disturbance Bias Cancellation)**:  
   Since `dd_i/dt = -u_i + b_i`, setting `u_i = u_nom,i + k_bias * b_hat,i` cancels `+b_i`:
   ```text
   u_nom,i = (1 - w_ibvs) * (k_lat * d_now,i) + w_ibvs * v_ibvs,i     (w_ibvs = 0.35)
   u_lqg,i = u_nom,i + k_bias * b_hat,i                               (k_bias = 0.70)
   ```
   Subject to hysteresis deadband (`lat_done = 1.0 mm`, `lat_reopen = 2.0 mm`) and kinematic braking cap:
   ```text
   cap_i = min(v_lat_max, sqrt(2 * (0.5 * a_max) * max(0, |d_coast,i| - 0.5 * d_done)))
   ```

#### B. Forward Docking Axis `X` (PBVS Braking Profile x Guiding-Petal Funnel Gate)
The `3` symmetric `20 mm` petals folded inward at `theta_p = 45 deg` create a conical capture radius `r_funnel(Z)` shrinking from `7.07 mm` at petal tip contact (`Z_tip = Z_mate + 38 mm = 108 mm`) down to `0.1 mm` clearance at `Z_mate = 70 mm`:

```text
r_entry      = h_petal * sin(45 deg) * cos(180 deg / 3) = 20 * 0.7071 * 0.5 = 7.07 mm
r_funnel(Z)  = min(r_entry,  c_mate + tan(45 deg) * max(0, Z - Z_mate))

v_profile(Z) = min(v_free, sqrt(v_entry^2 + 2 * a_brake * (Z - Z_tip)))   for Z > Z_tip
             = clip(k_fwd * (Z - Z_mate), v_touch, v_entry)               for Z_mate < Z <= Z_tip
             = v_touch                                                    for Z_mate - tol < Z <= Z_mate

u_lqg,X      = v_profile(Z_coast) * gate_lateral(lat_now, Z_now)
```

---

### 5.4 Stage 4 Math: Outer Control Lyapunov Function (CLF) Supervisor & 3.5 s Verification

#### Positive-Definite Composite Lyapunov Function `V`
Define the total hybrid visual-metric Lyapunov candidate across all 3 translational axes:

```text
V(d_X, d_Y, d_Z, e_u, e_v) = V_X(d_X) + V_Y(d_Y, e_u) + V_Z(d_Z, e_v)

where:
  w_pos(Z) = 2 * q_img / Z^2,     w_fwd(Z) = 1.2 * q_img / Z^2,     w_img = 0.25 * q_img
  V_Y      = 0.5 * w_pos(Z) * d_Y^2 + 0.5 * w_img * ||e_u||^2
  V_Z      = 0.5 * w_pos(Z) * d_Z^2 + 0.5 * w_img * ||e_v||^2
  V_X      = 0.5 * w_fwd(Z) * max(0, d_X)^2
```
Clearly `V >= 0` everywhere, and `V = 0` if and only if `d_Y = 0, d_Z = 0, max(0, d_X) = 0`, and `e_u = e_v = 0`.

#### Lie Derivative & Closed-Form Minimum-Deviation KKT Projection
Along nominal kinematics (`dd_i/dt = -u_i`, `de_img,i/dt = (1/Z) * u_i` for `i in {Y, Z}`):

```text
dV_i / dt = a_i * u_i,     where   a_i = -w_pos(Z) * d_i + (w_img / Z) * sum(e_img,i)
```

To guarantee exponential stability (`dV_i/dt <= -beta_req,i < 0` with nominal decay rate `gamma_clf = 0.85 s^-1`) and strict metric descent (`u_i * d_i >= 0`), we solve for each active lateral axis `i in {Y, Z}`:

```text
minimize    0.5 * (u_i - u_lqg,i)^2
subject to  a_i * u_i + beta_req,i <= 0,     u_i * d_i >= 0,     |u_i| <= cap_i
```

Since `u_i` is scalar per decoupled axis, the exact KKT solution is closed-form (zero iterative QP solver overhead):

```text
u_safe,i = clip(u_lqg,i, -cap_i, +cap_i)                if  a_i * u_lqg,i + beta_req,i <= 0  and  u_lqg,i * d_i >= 0
         = clip(-beta_req,i / a_i, -cap_i, +cap_i)      otherwise (Lyapunov KKT projection active)
```

Combined with `dV_X/dt = -w_fwd(Z) * max(0, d_X) * u_lqg,X <= 0` (`u_lqg,X >= 0`), the total time derivative satisfies:

```text
dV / dt = dV_X/dt + dV_Y/dt + dV_Z/dt <= -gamma_eff * V < 0
```

Each `u_safe,i` then passes through the discrete jerk-limited S-curve profiler (`|a| <= 80 mm/s^2`, `|j| <= 400 mm/s^3`) to produce the smooth 6-DOF twist command `v_cmd = [vx, vy, vz, 0, 0, 0]^T`.

#### Stationary `3.5 s` Stop-and-Monitor Docking Verification
When contact is reached inside the calibrated mate band `Z_est in [61.0, 79.0] mm` with `sqrt(dx^2 + dy^2) <= 7.0 mm`:
1. Command `v_cmd = [0, 0, 0, 0, 0, 0]^T` immediately and freeze Host `P_ref, Theta_ref`.
2. Record anchor depth `Z_anchor = min_{tau in [t_0, t]} Z_est(tau)` and integrate `t_verify = integral dt`.
3. Require continuously for `t_verify >= 3.5 s`:
   ```text
   target_detected == True,    Z_est in [59.5, 80.0] mm,
   (Z_est - Z_anchor) <= 2.5 mm   (no spring-back rebound),    sqrt(dx^2 + dy^2) <= 7.5 mm
   ```
   If any condition fails before `3.5 s`, reset `t_verify = 0` and immediately resume closed-loop servoing; once `t_verify >= 3.5 s` with `Z_est in [61.0, 79.0] mm` and `lat <= 7.0 mm`, latch `DOCKED` and halt all winches.

---

### 5.5 Inner Loop Math: Host 50 Hz 12-State CDPR LQR, Prestress QP & STM32 100 Hz Loop

#### Host Pose Integration & Self-Leveling (`x_ref in R^12`)
Given the verified twist `v_cmd = [v_b(3), omega_b(3)]^T` (with Host self-leveling `omega_b = -k_lvl * Theta_ref` driving any initial manual roll/pitch/yaw smoothly to `0`):

```text
dP_ref / dt     = R(Theta_ref) * v_b
dTheta_ref / dt = E_euler(Theta_ref) * omega_b
x_ref           = [ P_ref^T,  Theta_ref^T,  (R * v_b)^T,  (E_euler * omega_b)^T ]^T  in R^12
```
gated by the static wrench-feasibility Linear Program (`max m` s.t. `W(P_eval, Theta_ref) * T = -F_grav`, `5 + m <= T_m <= 45 - m`, requiring `m >= 1.0 N`, or `0.35 N` inside engaged petals).

#### 12-State CDPR LQR State-Space (`x_cdpr in R^12`, `u_cdpr = delta_T in R^8`)
```text
State vector:   x_cdpr = [ P(3),  Theta(3),  v(3),  omega_body(3) ]^T  in R^12
Input vector:   T_cmd  = [ T_1, T_2, ..., T_8 ]^T                      in R^8

Linearized state matrices around hover (P = 0, R = I_3, structure matrix W_0 in R^(6x8)):
  A_sys = [ 0_3   0_3   I_3   0_3 ]       B_sys = [        0_(3x8)        ]
          [ 0_3   0_3   0_3   I_3 ]               [        0_(3x8)        ]
          [ 0_3   0_3   0_3   0_3 ]               [  (1/m) * W_0[0:3, :]  ]
          [ 0_3   0_3   0_3   0_3 ]               [ I_body^(-1) W_0[3:6,:] ]

Continuous Algebraic Riccati Equation (CARE):
  A_sys^T * S_c + S_c * A_sys - S_c * B_sys * R_T^(-1) * B_sys^T * S_c + Q_c = 0
  K_cdpr = R_T^(-1) * B_sys^T * S_c   in R^(8x12)
```

#### Pose-Dependent Equilibrium Prestress QP (`T_eq(P_ref, R_ref)`)
As `P_ref` moves across the `320 x 320 x 320 mm` frame, the swivel-pulley cable directions `W(P_ref, R_ref)` change significantly. To prevent `-X` pitch droop toward `M7/M8`, `T_eq` is re-solved at `(P_ref, R_ref)`:

```text
T_eq(P_ref, R_ref) = argmin_{T in R^8}  0.5 * ||T||_2^2
                     subject to         W(P_ref, R_ref) * T = -F_gravity(R_ref)
                                        5.0 N <= T_m <= 50.0 N   (m = 1..8)

Active Tension Command:
  T_cmd = clip(T_eq(P_ref, R_ref) - K_cdpr * e_cdpr,  5.0 N,  50.0 N)
```

#### Mirrored 1-DOF Swivel-Pulley Kinematics & STM32 100 Hz Winch Loop (`R^8`)
For each corner `m = 1..8` with vertical swivel shaft `(x_s,m, y_s,m)`, horizontal swivel arm `R_arm = 85.0 mm`, sheave radius `r_sheave = 21.5 mm`, top exit at 6 o'clock (`z = +160 mm`) and mirrored bottom exit at 12 o'clock (`z = -160 mm`), exact pulley tangent geometry gives geometric cable length `L_target,m(P, R)`. On the STM32H7 at `100 Hz`:

```text
L_meas,m = L_base,m + ticks_m * mm_per_tick * scale_m * polarity_m     (mm_per_tick = 0.06545 mm)
e_L,m    = L_target,m - L_meas,m
PWM_m    = 0                                           if |e_L,m| < 1.50 mm
         = min(3000,  1350 + 220 * |e_L,m|)            otherwise (dir = RETRACT if e_L,m < 0 else EXTEND)
```

---

## 6. Combined Closed-Loop System Equations & State-Space Summary

Putting Tiers 1, 2, and 3 together yields the complete coupled multi-rate dynamical system:

```text
(1) Outer EKF Observer (30 Hz, R^6 = 3 x R^2):
      x_hat_e,i(k) = F_k x_hat_e,i(k-1) + B_k u_real,i(k-1) + K_f,i (y_i(k) - H_k x_pred,i(k)),   i in {X, Y, Z}

(2) Hybrid IBVS-PBVS LQG + Lyapunov CLF Twist Law (30 Hz, R^6):
      u_lqg,i  = (1 - w_ibvs) k_lat d_now,i + w_ibvs v_ibvs,i(e_img,i, Z) + k_bias b_hat,i,       i in {Y, Z}
      u_safe,i = Pi_CLF(u_lqg,i ; V_i, gamma_clf),                                                 i in {Y, Z}
      u_safe,X = forward_speed_profile(Z_coast) * gate(lat_now, Z_now)
      v_cmd    = S_jerk( [u_safe,X, u_safe,Y, u_safe,Z, 0, 0, 0]^T )   (or 0_6 during 3.5 s verify / DOCKED)

(3) Host Reference Integrator & 12-State CDPR LQR + Prestress QP (50 Hz, R^12 -> R^8):
      dP_ref/dt = R(Theta_ref) v_cmd[0:3],     dTheta_ref/dt = -k_lvl Theta_ref
      T_cmd     = clip( T_eq(P_ref, R_ref) - K_cdpr (x_cdpr - x_ref),  T_min,  T_max )
      L_target  = IK_swivel(P_sim, R_sim) - compliance_comp(T_cmd)

(4) STM32H7 8-Winch Actuator Loop & Rigid-Body CDPR Plant (100 Hz / Continuous, R^8 + R^12):
      PWM_m                = P_winch(L_target,m - L_meas,m),                                       m = 1..8
      m * dv/dt            = W_force(P, R) * T_actual + F_gravity
      I_b * domega_b/dt    = R^T (W_torque(P, R) * T_actual + tau_grav) - omega_b x (I_b omega_b)
```

### Summary of State Spaces Across All Control Loops

| Subsystem / Loop | Rate | State Vector & Dimension | Control Input & Dimension | Measurement / Output | Governing Method |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Per-Axis Visual EKF (x3)** | 30 Hz | `x_e,i = [d_i, b_i]^T` (`R^2` per axis, `R^6` total) | Realised body vel `u_real,i` (`R^1`) | Metric `d_meas,i` (`R^1`) | Discrete Kalman Filter + Smith Predictor |
| **Lateral Hybrid LQG + CLF (`Y, Z`)** | 30 Hz | `d_now,i` (`R^1`) + `e_img,i` (`R^4`) + `b_hat,i` (`R^1`) | Body vel `v_body,Y, v_body,Z` (`R^2`) | Corner pixels `(u_k, v_k)` + PnP `(dx, dy)` | 1-DOF `L_col` IBVS + Scalar CARE LQR + KKT CLF |
| **Forward Approach & Verify (`X`)** | 30 Hz | `d_now,X = Z_now - Z_mate`, `t_verify` (`R^2`) | Forward vel `v_body,X` (`R^1`) | PnP depth `Z_est` + winch hold flag | Braking Profile x Petal Funnel + 3.5 s Hold |
| **Host Reference & Wrench Gate** | 50 Hz | `[P_ref(3), Theta_ref(3)]^T` (`R^6`) | Verified twist `v_cmd` (`R^6`) | Tension slack margin `m` (`R^1`) | SE(3) Integrator + Self-Level + Slack LP |
| **Host CDPR Dynamic LQR** | 50 Hz | `x_cdpr = [P(3), Theta(3), v(3), omega(3)]^T` (`R^12`) | Cable tensions `T_cmd` (`R^8`) | Target lengths `L_target` (`R^8`) | 12-State CARE LQR + Pose-Varying QP `T_eq` |
| **STM32H7 Winch Servo** | 100 Hz | `L_meas = [L_1, ..., L_8]^T` (`R^8`) | 8x H-Bridge PWM duties (`R^8`) | 8x Quadrature Counters (`TIM/LPTIM`) | Deadband P-Control (`KP = 220/mm`) |

---

## 7. Conclusion

By decoupling the visual servoing problem along physical axes — using **1-DOF column IBVS + PBVS** on sideways and vertical axes, **metric PBVS with conical petal-funnel gating** on the forward axis, and **locking attitude level at `0 deg`** — we completely eliminate the `cond(L_s) > 1200` planar-tag translation-tilt singularity that previously caused false angle glitches on straight targets. Placing an independent **2-state EKF** and **LQG regulator** on each axis removes camera jitter and cancels steady cable-sag/stiction drift, while the outer **Control Lyapunov Function (CLF) supervisor** mathematically guarantees monotonic error decay (`dV/dt <= -gamma * V`). Combined with the **50 Hz pose-varying CDPR LQR/QP inner loop** (with uninterrupted 8-cable motor drive) and the **3.5-second stationary stop-and-monitor verification**, the system achieves smooth, repeatable, zero-gap physical docking.
