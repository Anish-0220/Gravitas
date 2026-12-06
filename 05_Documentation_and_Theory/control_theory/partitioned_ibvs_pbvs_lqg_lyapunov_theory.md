# Partitioned IBVS (XYZ) + PBVS (Attitude) with Unified 6-DOF LQG and Outer Lyapunov CLF Control

## 1. Plain-Language Overview

In autonomous 6-DOF docking on the GRAVITAS 8-cable Cable-Driven Parallel Robot (CDPR), visual servoing must control **six degrees of freedom** simultaneously at each discrete control timestamp `t`:
- **Three translations** (`X` forward depth, `Y` sideways horizontal, `Z` vertical elevation)
- **Three rotations** (`Roll`, `Pitch`, `Yaw`)

Attempting to solve all 6 DOFs with pure Image-Based Visual Servoing (IBVS) fails on small planar fiducials because sideways camera motion (`vy`) produces nearly the exact same 2D corner shift as camera pan (`wz`), and vertical motion (`vz`) looks nearly identical to camera pitch (`wy`). Mathematically, the `8 x 6` interaction matrix `L_s` becomes severely ill-conditioned (`cond(L_s) ~ 704` at `73 mm`, degrading past `2500` at `250 mm`). Conversely, solving all 6 DOFs with pure Position-Based Visual Servoing (PBVS) makes lateral centering vulnerable to focal-length or principal-point calibration errors.

Furthermore, passing the 6 output velocities through **independent per-axis S-curve rate/jerk limiters** or sequential axis handovers breaks simultaneous control: smaller velocity components finish ramping in `40 ms` while larger components take `250 ms`, rotating the velocity vector away from the optimal direction at timestamp `t` and injecting `100 - 150 ms` of phase lag inside the feedback loop.

### The Partitioned Simultaneous Solution
To keep the mathematics simple, nonsingular, and strictly synchronized at timestamp `t`, the controller splits perception cleanly by physical observability and wraps all 6 axes in a single unified estimation, optimal control, and Lyapunov stability pipeline:

1. **Partitioned IBVS for Translation (`X, Y, Z`) + PBVS for Attitude (`Roll, Pitch, Yaw`)**:
   - **Translation (`X, Y, Z`) via 2D IBVS**: Uses only the `8 x 3` translational submatrix `L_v` on the 4 fiducial corners (after subtracting perspective flow induced by rotation). Removing the 3 rotational columns drops the condition number from `~704` down to `~4.96`! Lateral errors (`Y, Z`) come from the 2D corner centroid shift, while forward depth (`X`) comes from the symmetric radial corner expansion relative to the desired `Z* = 73.0 mm` mate template.
   - **Attitude (`Roll, Pitch, Yaw`) via 3D PBVS**: Uses the 3D target model and PnP / kinematic orientation to compute 3D relative attitude errors directly, while locking Roll (`wx = 0`) to respect the `0.9 mm` roll moment-arm singularity of the `80 x 78 mm` CDPR frame.
2. **Unified 6-DOF EKF + LQR (LQG) at Timestamp `t`**:
   - Filters all active translational and rotational errors simultaneously, estimates unmodeled cable-spring droop and winch stiction bias `b_hat`, propagates the state across camera + link latency (`48 ms`) to current timestamp `t`, and computes the optimal 6-DOF twist `u_lqg(t) = [vx, vy, vz, wx, wy, wz]^T`.
3. **Single Outer Lyapunov Control Lyapunov Function (CLF) Loop at Timestamp `t`**:
   - One unified positive-definite energy function `V(e_hat)` monitors all active axes together and enforces exponential decay `dV/dt <= -gamma * V(e_hat)` via minimum-norm KKT vector projection in `R^6`, combined with a smooth geometric petal-funnel scalar `beta_funnel(e_lat, Z) in [0, 1]` on forward advance and a `3.5 s` stationary verification hold at `[68.0, 78.0] mm` (`73.0 +/- 5.0 mm`).
   - **No per-axis S-curve splitting**: All 6 components of `u_cmd(t)` execute synchronously at timestamp `t` (with a single scalar startup envelope `alpha_sync(t) in (0, 1]` applied equally to the entire vector during the first `0.20 s` so cable tensions ramp smoothly with zero vector direction skew).

---

## 2. Complete Closed-Loop Control Diagram

```mermaid
flowchart TD
    CAM["Camera Image + Known 3D Port Model (30 Hz, timestamp t_meas)"] --> SPLIT{"Axis-Wise Modality Split"}

    SPLIT -->|"2D Normalized Corners s(t) (8x1)"| IBVS["IBVS Translation Solver (X, Y, Z)\ne_s_trans = (s - s*) - L_w * theta_rel\ne_trans = -(L_v^T L_v)^-1 L_v^T e_s_trans\nCondition Number ~ 4.96"]
    SPLIT -->|"3D PnP Rotation R_pnp + 3D Pose"| PBVS["PBVS Attitude Extractor (Roll, Pitch, Yaw)\ne_rot = [0, e_pitch, e_yaw]^T\n(wx = 0 for CDPR Roll Singularity)"]

    IBVS --> Y6["Combined 6-DOF Error Measurement Vector y(t_meas) in R^6\ny = [e_X, e_Y, e_Z, 0, e_Pitch, e_Yaw]^T"]
    PBVS --> Y6

    Y6 --> EKF["Unified 6-DOF Extended Kalman Filter + Smith Latency Predictor\nState x_hat in R^12 = [e_hat (6x1); b_hat (6x1)]\nPropagates t_meas -> current timestamp t"]

    EKF --> LQR["6-DOF LQR Optimal Feedback + Bias Cancellation (LQG)\nu_lqg(t) = K_lqr * e_hat(t) + K_bias * b_hat(t)\nForward channel shaped by smooth funnel scalar beta_funnel(e_lat, Z)"]

    LQR --> CLF["Single Outer Lyapunov CLF Supervisor (at timestamp t)\nV(e_hat) = 0.5 * e_hat^T * P_clf * e_hat\nEnforces grad_V^T * u_clf <= -gamma * V via R^6 KKT Projection\nu_cmd(t) = alpha_sync(t) * u_clf(t)  (Zero Inter-Axis Skew)"]

    CLF --> HOLD{"Mate Band [68, 78] mm\n& lat <= 7 mm?"}
    HOLD -->|"No: Active Simultaneous 6-DOF"| HOST["Host CDPR 200 Hz Pose Integrator + Wrench LP + 8 Winches"]
    HOLD -->|"Yes: Stop u_cmd = 0"| VER["3.5 s Stationary Verification Hold (VERIFYING_DOCK)\nMonitors live Z in [68, 78] mm & spring-back <= 2.5 mm"]
    VER -->|"Stable >= 3.5 s"| DOCK["DOCKED_HOLD Confirmed"]
    VER -->|"Rebound / Drift"| HOST
    HOST --> CAM
```

---

## 3. Why Partitioned IBVS (XYZ) + PBVS (Attitude)?

### 3.1 Resolving the `8 x 6` IBVS Singularity
For four coplanar ArUco corners `(x_k, y_k)` (`k = 1..4`) in normalized camera coordinates `x_k = (u_k - c_x) / f_x`, `y_k = (v_k - c_y) / f_y`, the full `2 x 6` optical flow Jacobian for corner `k` is:

```text
[ dx_k/dt ]   [ -1/Z    0     x_k/Z    x_k*y_k     -(1 + x_k^2)    y_k ] [ vx_c ]
[ dy_k/dt ] = [   0   -1/Z    y_k/Z   (1 + y_k^2)   -x_k*y_k      -x_k ] [ vy_c ]
                                                                         [ vz_c ]
                                                                         [ wx_c ]
                                                                         [ wy_c ]
                                                                         [ wz_c ]
```

Stacking `k = 1..4` gives `ds/dt = L_v(s, Z) * v_c + L_w(s) * w_c`, where `L_v` is `8 x 3` and `L_w` is `8 x 3`.
- In full `8 x 6` IBVS, column 1 (`-1/Z`) and column 5 (`-(1 + x_k^2) ~ -1`) are nearly parallel for a `20 mm` tag (`|x_k| <= 0.14`), causing `sigma_min(L_s) = 0.0407` and `cond(L_s) = 704`.
- By **partitioning**:
  1. Rotation `w_c` is assigned to **3D PBVS** (using the 3D fiducial model).
  2. Translation `v_c` is assigned to **2D IBVS** using **only `L_v` (`8 x 3`)**.

### 3.2 Exact Orthogonality of Desired-Feature Translational IBVS (`L_v*`)
Let `s* = [x_1*, y_1*, ..., x_4*, y_4*]^T` denote the normalized corner coordinates of the `20.0 mm` inner tag at the calibrated hard-mate standoff `Z* = 0.073 m` (`73.0 mm`):

```text
a = (inner_size / 2) / Z* = 0.010 / 0.073 = 0.13699
(x_1*, y_1*) = (-a, -a),  (x_2*, y_2*) = (+a, -a),
(x_3*, y_3*) = (+a, +a),  (x_4*, y_4*) = (-a, +a)
```

Mapping camera velocities to CDPR body velocities (`v_body = [vx, vy, vz]^T = [vz_c, -vx_c, -vy_c]^T`), the `8 x 3` body-frame translational interaction matrix evaluated on the symmetric template `s*` at depth `Z` is:

```text
L_v_body(Z) = (1 / Z) * [ x_1*   1   0 ]
                        [ y_1*   0   1 ]
                        [ x_2*   1   0 ]
                        [ y_2*   0   1 ]
                        [ x_3*   1   0 ]
                        [ y_3*   0   1 ]
                        [ x_4*   1   0 ]
                        [ y_4*   0   1 ]
```

Computing the `3 x 3` Gram matrix `G(Z) = L_v_body(Z)^T * L_v_body(Z)`:
- Since `sum(x_k*) = 0` and `sum(y_k*) = 0`, **every off-diagonal entry is identically zero**:

```text
G(Z) = L_v_body(Z)^T * L_v_body(Z) = (1 / Z^2) * [ 8 * a^2    0    0 ]
                                                 [    0       4    0 ]
                                                 [    0       0    4 ]
```

- Singular values at `Z = 0.073 m`: `sigma_1 = sigma_2 = 2 / Z = 27.40`, `sigma_3 = sqrt(8) * a / Z = 5.31`.
- **Condition number**: `cond(L_v_body) = 2 / (sqrt(8) * a) = 1 / (sqrt(2) * a) = 5.16` at **every depth `Z`!**
- Furthermore, for any true camera offset `(dx, dy, Z)`, `s_xk = x_k* * (Z* / Z) + dx / Z`. Projecting `(s - s*)` onto column 0 (`x_k*, y_k*`) cancels `dx / Z` and `dy / Z` identically (`sum(x_k* * dx / Z) = 0`), **eliminating the classical IBVS depth sign-reversal near hard mate**.

After subtracting perspective shift from trusted relative rotation `theta_c = [pitch_rel, yaw_rel, roll_rel]^T`:

```text
e_s_trans = (s - s*) - L_w(s*) * theta_c
e_trans_ibvs = -G(Z)^-1 * (L_v_body(Z)^T * e_s_trans) = [ e_X_ibvs, e_Y_ibvs, e_Z_ibvs ]^T
```

where `e_X_ibvs` (m) is remaining forward distance to the `73.0 mm` mate plane, `e_Y_ibvs` (m) is sideways error in Body `+Y`, and `e_Z_ibvs` (m) is vertical error in Body `+Z`.

### 3.3 PBVS Attitude Extraction (`Roll, Pitch, Yaw`)
From the 3D PnP rotation matrix `R_pnp` (using the multi-tag board `R_mat_board` or outer collar `R_mat_out` when available, and the inner tag otherwise) plus the 3D kinematic orientation `ori_body = [roll_ee, pitch_ee, yaw_ee]^T`:
- Target normal in camera frame: `n = R_pnp[:, 2]` (enforcing `n_z > 0`):

```text
yaw_rel   = atan2(n_x, n_z) - yaw_offset
pitch_rel = atan2(-n_y, n_z) - pitch_offset
roll_rel  = atan2(R_pnp[1, 0], R_pnp[0, 0])
```

- **Roll Singularity Rule**: On the `180 x 80 x 78 mm` EE (`sy = 40 mm`, `sz = 39 mm`), cable lines pass within `0.9 mm` of the Body `X` axis (`cond(W) = 756`), so Roll is uncontrollable by differential cable tension: `e_Roll = 0`, `wx = 0`.
- **Pitch & Yaw PBVS Error**:
  - When wide-baseline 3D attitude alignment is enabled and trusted (`sigma_pnp <= 1.5 deg` outside the petal shadow zone), `e_Pitch = -pitch_rel`, `e_Yaw = -yaw_rel` (with deadzone `att_tol_deg` to reject planar PnP jitter).
  - When targeting a level station (`enable_att_align = False`, default), PBVS regulates the 3D EE orientation directly to level (`e_Pitch = -pitch_ee`, `e_Yaw = -yaw_ee`), actively damping out any initial manual tilt (`+/- 12 deg`) synchronously with `X, Y, Z` translation while remaining 100% immune to `20 mm`-tag spotlight/shadow PnP bias.

---

## 4. Why Unified 6-DOF EKF + LQR (LQG) Without Per-Axis S-Curves?

### 4.1 Why Remove Per-Axis S-Curve Splitting?
In visual servoing, the control law computes an optimal synchronized twist vector at timestamp `t`:

```text
u*(t) = [ vx(t), vy(t), vz(t), wx(t), wy(t), wz(t) ]^T
```

If each component `u_i*(t)` is passed through an independent scalar S-curve limiter (`a_max`, `j_max`):
1. **Vector Direction Skew**: Suppose `vy* = 16 mm/s` and `vz* = 4 mm/s` (`ratio = 4 : 1`). Under identical scalar jerk/accel limits, `vz` reaches `4 mm/s` in `~60 ms` while `vy` takes `~220 ms`. Between `0` and `220 ms`, `vy(t) / vz(t) != 4`, curving the trajectory away from the true gradient.
2. **Closed-Loop Phase Lag**: A jerk-limited filter adds `100 - 150 ms` of effective transport lag inside the feedback loop, fighting the EKF Smith predictor and causing overshoot near `0 mm`.

Because the **EKF state `e_hat(t)` is already continuous and noise-filtered** and the **Host CDPR integrates `target_pos += R * v_body * dt` at `200 Hz`**, `u_lqg(t)` is inherently smooth during tracking. Only at `t = 0` (initial engagement) could a nonzero initial error create a velocity step; multiplying the **entire 6-DOF vector** by one common scalar envelope:

```text
alpha_sync(t) = min(1.0, (t - t_engage) / T_ramp),    T_ramp = 0.20 s
u_cmd(t)      = alpha_sync(t) * u_clf(t)
```

eliminates cable tug at `t = 0` while keeping **all 6 components 100% synchronized in phase and direction at every timestamp `t`**.

### 4.2 Unified 12-State (6-Axis) EKF State-Space Model
Each axis `i in {X, Y, Z, Roll, Pitch, Yaw}` obeys double-integrator error-plus-disturbance kinematics:

```text
State per axis i:   x_i = [ e_i, b_i ]^T    (Full state x in R^12 = [ e (6x1); b (6x1) ])

Continuous-time state-space:
  de/dt = -u + b + w_e,     E[w_e * w_e^T] = Q_e
  db/dt = w_b,              E[w_b * w_b^T] = Q_b
  y     = e + nu,           E[nu * nu^T]   = R_meas(Z)
```

In block matrix form (`x in R^12`, `u in R^6`, `y in R^6`):

```text
A_12x12 = [ 0_6x6   I_6x6 ]      B_12x6 = [ -I_6x6 ]      C_6x12 = [ I_6x6   0_6x6 ]
          [ 0_6x6   0_6x6 ]               [  0_6x6 ]
```

Discretized over measurement interval `dt_k = t_meas,k - t_meas,k-1`:

```text
F_k = [ I_6   dt_k * I_6 ]      G_k = [ -dt_k * I_6 ]
      [ 0_6      I_6     ]            [     0_6     ]

Predict:
  x_hat_{k|k-1} = F_k * x_hat_{k-1|k-1} + G_k * u_avg,k
  P_{k|k-1}     = F_k * P_{k-1|k-1} * F_k^T + Q_k

Update:
  innov_k       = y_k - C * x_hat_{k|k-1}
  S_k           = C * P_{k|k-1} * C^T + R_k(Z)
  K_ekf,k       = P_{k|k-1} * C^T * S_k^-1
  x_hat_{k|k}   = x_hat_{k|k-1} + K_ekf,k * innov_k
  P_{k|k}       = (I_12 - K_ekf,k * C) * P_{k|k-1}
```

**Smith Latency Predictor (`t_meas -> t`)**: Given camera exposure latency `tau_cam = 33 ms` and UDP link latency `tau_link = 15 ms`, the EKF estimate at `t_meas` is propagated forward to current timestamp `t` using the realized actuator velocity history `u_real(s)`:

```text
e_hat(t) = e_hat(t_meas) - integral_{t_meas}^{t} u_real(s) ds - u_real(t) * tau_link
```

### 4.3 6-DOF LQR + Bias Cancellation Law (LQG)
For the controllable error subsystem `de/dt = -u` (`A_c = 0_6x6`, `B_c = -I_6x6`) with quadratic infinite-horizon cost:

```text
J = integral_0^inf ( e^T * Q_lqr * e + u^T * R_lqr * u ) dt
Q_lqr = diag(q_X, q_Y, q_Z, 0, q_Pitch, q_Yaw),   R_lqr = diag(r_X, r_Y, r_Z, 1, r_Pitch, r_Yaw)
```

The Continuous-Time Algebraic Riccati Equation (`CARE`):

```text
A_c^T * P + P * A_c - P * B_c * R_lqr^-1 * B_c^T * P + Q_lqr = 0
=>  -P * R_lqr^-1 * P + Q_lqr = 0
=>  P_lqr = sqrt(Q_lqr * R_lqr),    K_lqr = -R_lqr^-1 * B_c^T * P_lqr = sqrt(Q_lqr * R_lqr^-1)
```

Combining the optimal LQR feedback `K_lqr * e_hat(t)` with disturbance-bias cancellation `K_bias * b_hat(t)` and the smooth geometric petal-funnel clearance multiplier `beta_funnel(e_lat, Z) in [0, 1]` on forward velocity (`u_X`):

```text
u_nom(t) = W_funnel(e_lat, Z) * K_lqr * e_hat(t)
u_lqg(t) = u_nom(t) + K_bias * b_hat(t)
```

where `W_funnel = diag(beta_funnel(e_lat, Z), 1, 1, 0, 1, 1)`, and `beta_funnel(e_lat, Z)` smoothly transitions from `0` (when lateral error `e_lat = sqrt(e_Y^2 + e_Z^2)` is outside the petal capture cone at depth `Z`) to `1` (inside the funnel), preventing collar-rim collisions without discrete phase switching. Forward speed `u_X` is additionally bounded by `forward_speed_profile(Z)` (`25 mm/s` free-flight -> `12 mm/s` at `111 mm` petal tips -> `3 mm/s` terminal seating -> `0` at `73.0 mm`).

---

## 5. Single Outer Loop: Unified 6-DOF Lyapunov CLF Supervisor

### 5.1 Unified Control Lyapunov Function
Define a single positive-definite quadratic Lyapunov candidate over the 6-DOF predicted error vector `e_hat(t) = [e_X_eff, e_Y, e_Z, 0, e_Pitch, e_Yaw]^T` (with `e_X_eff = beta_funnel * max(0, e_X)` so forward energy is weighted strictly inside the collision-free funnel):

```text
V(e_hat) = 0.5 * e_hat^T * P_clf(Z) * e_hat > 0    for all e_hat != 0,   V(0) = 0
P_clf(Z) = diag( p_X(Z), p_Y(Z), p_Z(Z), 0, p_Pitch, p_Yaw )
```

Taking the time derivative along the closed-loop error dynamics `de_hat/dt = -u + b_hat`:

```text
dV/dt = e_hat^T * P_clf * (-u + b_hat) = grad_u_V^T * u + e_hat^T * P_clf * b_hat
where   grad_u_V = -P_clf * e_hat   (in R^6)
```

### 5.2 Closed-Form R^6 KKT Projection at Timestamp `t`
To guarantee exponential convergence `V(t) <= V(0) * exp(-gamma * t)` with rate `gamma > 0` (`clf_gamma = 0.85 1/s`), we require:

```text
grad_u_V^T * u <= -beta_req,    where   beta_req = min( beta_max, gamma * V(e_hat) )
```

We solve the convex Quadratic Program in `R^6` at timestamp `t`:

```text
minimize_{u in R^6}   0.5 * || u - u_lqg(t) ||_2^2
subject to            grad_u_V^T * u + beta_req <= 0
```

By the Karush-Kuhn-Tucker (KKT) optimality conditions:
1. Compute residual `phi = grad_u_V^T * u_lqg(t) + beta_req`.
2. If `phi <= 0`, `u_lqg(t)` already satisfies exponential Lyapunov decay: `u_clf(t) = u_lqg(t)`.
3. If `phi > 0`, project the **entire 6-DOF vector** orthogonally onto the stabilizing half-space boundary:

```text
u_clf(t) = u_lqg(t) - ( phi / || grad_u_V ||_2^2 ) * grad_u_V
```

Finally, enforce per-axis passivity (`u_i * e_hat_i >= 0` on active channels so transport delay never drives an axis away from zero), apply norm-preserving velocity bounds (`||v_body|| <= v_max`, `||w_body|| <= w_max`), and multiply by the single synchronized startup scalar `alpha_sync(t)`:

```text
u_cmd(t) = alpha_sync(t) * u_clf(t)
```

---

## 6. Combined Closed-Loop Equation

Combining all four stages at timestamp `t` into a single compact mathematical expression:

```text
1. Partitioned Error Extraction:
     e_meas(t_meas) = [ -G(Z)^-1 * L_v_body(Z)^T * ((s - s*) - L_w(s*) * theta_c) ]   (IBVS: X, Y, Z)
                      [                [ 0, e_Pitch_pbvs, e_Yaw_pbvs ]^T          ]   (PBVS: Roll, Pitch, Yaw)

2. 6-DOF EKF + Latency Prediction (x_hat = [e_hat; b_hat] in R^12):
     x_hat_{k|k} = (I - K_ekf * C) * (F * x_hat_{k-1|k-1} + G * u_avg) + K_ekf * e_meas(t_meas)
     e_hat(t)    = e_hat_{k|k} - integral_{t_meas}^{t} u_real(s) ds - u_real(t) * tau_link

3. 6-DOF LQG Nominal Twist:
     u_lqg(t)    = W_funnel(e_lat, Z) * sqrt(Q_lqr * R_lqr^-1) * e_hat(t) + K_bias * b_hat_{k|k}

4. Single Outer Lyapunov CLF Projection & Synchronized Output:
     u_cmd(t)    = alpha_sync(t) * [ u_lqg(t) - ( max(0, -e_hat(t)^T P_clf u_lqg(t) + beta_req) / ||P_clf e_hat(t)||^2 ) * (-P_clf e_hat(t)) ]
```

At contact inside the calibrated hard-mate window `[68.0, 78.0] mm` (`73.0 +/- 5.0 mm`) with `e_lat <= 7.0 mm`, `u_cmd(t)` drops immediately to `0_6x1` and enters **`VERIFYING_DOCK`**, monitoring live camera depth and lateral alignment stationary for **`3.5 s`** (aborting and re-engaging if `Z` rebounds `> 2.5 mm` or exits `[68.0, 78.0] mm`) before latching `DOCKED_HOLD`.

---

## 7. Conclusion

1. **Mathematical Simplicity & Nonsingularity**: Splitting translation (`X, Y, Z`) to `8 x 3` IBVS (`cond ~ 5.16`, diagonal Gram matrix `G(Z)`) and rotation (`Roll, Pitch, Yaw`) to 3D PBVS completely eliminates the `cond ~ 704` planar translation-tilt singularity without discarding image-space precision.
2. **True Timestamp Synchronization**: Removing independent per-axis S-curves eliminates trajectory direction skew and `100 - 150 ms` of internal phase lag; all 6 velocity channels act simultaneously at timestamp `t`.
3. **Guaranteed Stability & Hardware Safety**: The 12-state EKF + CARE LQR (`LQG`) rejects camera noise and cable-spring droop, the single outer `R^6` Lyapunov CLF guarantees exponential error decay `dV/dt <= -gamma * V`, and the `3.5 s` stationary verification hold inside `73.0 +/- 5.0 mm` prevents false docking declarations.
