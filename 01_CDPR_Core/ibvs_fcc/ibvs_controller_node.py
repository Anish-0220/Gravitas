"""
IBVS Guidance and Control Node with FOV-Constrained Blending & HCW Feedforward.

Implements flight-grade Image-Based Visual Servoing for autonomous proximity operations
and docking:
1. Normalized feature coordinates x_i = (u_i - c_x)/f_x, y_i = (v_i - c_y)/f_y.
2. Exact 8x6 analytical Interaction Matrix (Image Jacobian) L_s.
3. Continuous sigmoidal scale blending across [Z_min, Z_max] = [220 mm, 340 mm] with
   FOV boundary constraint truncation failover.
4. Hill-Clohessy-Wiltshire (HCW) relative orbital dynamics (computed for telemetry; the
   observer absorbs it as part of the lumped disturbance).
5. Observer-based control law (replaces the former PID / sliding-mode law):
     Feature error model:   e_dot = L_s * v_c + d(t)
     d(t) lumps every unmodelled effect: depth / L_s errors, CDPR tracking lag,
     cable elasticity, target motion, HCW drift.
     A discrete Extended State Observer (ESO) per feature set estimates [e_hat, d_hat]
     and the control law cancels the estimated disturbance:
         v_c = L_s^+ ( -lambda(|e|) * e_hat - k_dob * d_hat )
     No numerical differentiation and no integrator -> no derivative noise, no windup.
     The observer is driven with the ACTUALLY APPLIED (clamped / slew-limited) twist so
     saturation never corrupts the disturbance estimate (built-in anti-windup).
6. Rigorous physical clamping compliant with GRAVITAS 8-cable CDPR testbed safety envelope.
7. Latency compensation: estimates are taken at the frame exposure instant and forward-
   propagated across measurement age + link dead time with the realised-twist history
   (Smith predictor); phase decisions use the lag "coast" prediction.
8. Sequential 1-DOF guidance with per-axis hysteresis, column-restricted 1-DOF IBVS,
   PnP-measured relative yaw, jerk-limited S-curve handover between axes, and the
   103 / 85 / 70 mm terminal approach profile (forward_speed_profile).
"""

import math
import numpy as np
from typing import Dict, Any, Optional, Tuple


class FeatureESO:
    """
    Discrete-time linear Extended State Observer for an image-feature error vector.

    Per-component model (sampled with variable dt):
        e[k+1] = e[k] + dt * (L_s v[k] + d[k])
        d[k+1] = d[k]                       (slowly varying lumped disturbance)

    Predictor / corrector ("current estimator") form with gains placed so that BOTH
    observer poles sit at z = p = exp(-w_o * dt) for any dt:
        l1 = 1 - p^2
        l2 = (1 - p)^2 / dt
    """

    def __init__(self, dim: int, bandwidth: float, d_max: float, innov_reset: float):
        self.dim = int(dim)
        self.w_o = float(bandwidth)
        self.d_max = float(d_max)
        self.innov_reset = float(innov_reset)
        self.initialized = False
        self.e_hat = np.zeros(self.dim)
        self.d_hat = np.zeros(self.dim)
        self.L_prev: Optional[np.ndarray] = None
        self.last_time: Optional[float] = None
        self.last_innovation = 0.0
        self.resets = 0

    def reset(self):
        self.initialized = False
        self.e_hat = np.zeros(self.dim)
        self.d_hat = np.zeros(self.dim)
        self.L_prev = None
        self.last_time = None
        self.last_innovation = 0.0

    def update(self, e_meas: np.ndarray, L_s: np.ndarray, v_cam_applied: np.ndarray,
               t_now: float, stale_timeout: float) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with the applied camera twist, then correct with the new measurement."""
        e_meas = np.asarray(e_meas, dtype=np.float64).reshape(-1)
        if not (np.all(np.isfinite(e_meas)) and np.all(np.isfinite(L_s)) and np.all(np.isfinite(v_cam_applied))):
            return self.e_hat.copy(), self.d_hat.copy()
        if e_meas.shape[0] != self.dim:
            self.dim = e_meas.shape[0]
            self.reset()

        dt = None if self.last_time is None else (t_now - self.last_time)
        if (not self.initialized) or dt is None or dt <= 0.0 or dt > stale_timeout:
            # (Re)initialise from the measurement, disturbance unknown -> 0
            self.e_hat = e_meas.copy()
            self.d_hat = np.zeros(self.dim)
            self.initialized = True
            self.L_prev = L_s.copy()
            self.last_time = t_now
            self.last_innovation = 0.0
            return self.e_hat, self.d_hat

        dt = max(1e-3, min(0.1, dt))

        # 1. Prediction with the model and the twist that was actually commanded
        L_use = self.L_prev if self.L_prev is not None else L_s
        e_pred = self.e_hat + dt * (L_use @ v_cam_applied + self.d_hat)

        # 2. Innovation + outlier gate (feature re-ordering / false detection)
        r = e_meas - e_pred
        r_inf = float(np.max(np.abs(r))) if r.size else 0.0
        self.last_innovation = r_inf
        if r_inf > self.innov_reset:
            self.resets += 1
            self.e_hat = e_meas.copy()
            self.d_hat = np.zeros(self.dim)
        else:
            # 3. Correction with dt-consistent pole placement
            p = float(np.exp(-self.w_o * dt))
            l1 = 1.0 - p * p
            l2 = (1.0 - p) ** 2 / dt
            self.e_hat = e_pred + l1 * r
            self.d_hat = np.clip(self.d_hat + l2 * r, -self.d_max, self.d_max)

        self.L_prev = L_s.copy()
        self.last_time = t_now
        return self.e_hat, self.d_hat


class ExtendedKalmanFilterIBVS:
    """
    Discrete-time Extended Kalman Filter for 6-DOF Image-Based Visual Servoing.
    Jointly estimates normalized feature error e (8-dim) and physical spatial velocity
    disturbance bias b_v (6-dim) in camera frame:
        State vector x = [ e ; b_v ] in R^14
    Continuous kinematics:
        dot(e) = L_s(s, Z) * (v_c + b_v) + w_e
        dot(b_v) = w_b
    Discrete state transition (dt):
        e[k+1] = e[k] + dt * L_s * (v_applied[k] + b_v[k])
        b_v[k+1] = b_v[k]
    Jacobian:
        F_k = [ I + dt * A_ee,   dt * L_s ]
              [ 0,               I        ]
    where A_ee = d(dot(e))/de captures nonlinear image Jacobian variations.
    Measurement:
        y[k] = e_meas[k] = s_meas[k] - s*
        H = [ I_8,  0_8x6 ]
    Covariance update:
        Joseph-form: P = (I - K H) P (I - K H)^T + K R K^T (guarantees positive semi-definiteness)
    """
    def __init__(self,
                 dim_e: int = 8,
                 q_e: float = 1e-4,
                 q_b_trans: float = 1e-3,
                 q_b_rot: float = 1e-3,
                 r_pixel: float = 1.0,
                 focal_length: float = 600.0,
                 innovation_reset: float = 0.25):
        self.dim_e = int(dim_e)
        self.dim_b = 6
        self.dim_x = self.dim_e + self.dim_b
        self.focal = max(1.0, float(focal_length))
        self.innov_reset = float(innovation_reset)
        self.b_leak_rate = 0.35
        self.b_trans_max = 0.015
        self.b_rot_max = float(np.radians(3.0))

        self.x = np.zeros(self.dim_x)
        self.P = self._init_cov()

        # Process noise covariance base (suppress out-of-plane tilt bias wx, wy which are
        # collinear with translation vx, vy in L_s with sigma_5,6 = 0.003..0.04)
        q_diag = np.zeros(self.dim_x)
        q_diag[:self.dim_e] = max(1e-12, float(q_e))
        q_diag[self.dim_e:self.dim_e+3] = max(1e-12, float(q_b_trans))
        q_diag[self.dim_e+3:self.dim_e+5] = max(1e-12, 0.05 * float(q_b_rot))
        q_diag[self.dim_e+5] = max(1e-12, float(q_b_rot))
        self.Q_base = np.diag(q_diag)

        # Measurement noise covariance R (in normalized image plane units)
        sigma_norm = max(1e-4, float(r_pixel)) / self.focal
        self.R = np.eye(self.dim_e) * (sigma_norm ** 2)

        self.H = np.zeros((self.dim_e, self.dim_x))
        self.H[:, :self.dim_e] = np.eye(self.dim_e)

        self.initialized = False
        self.last_time: Optional[float] = None
        self.last_innovation: float = 0.0
        self.resets = 0

    def _init_cov(self) -> np.ndarray:
        p_diag = np.zeros(self.dim_x, dtype=np.float64)
        p_diag[:self.dim_e] = 0.02
        p_diag[self.dim_e:self.dim_e+3] = 1e-3
        p_diag[self.dim_e+3:self.dim_e+5] = 5e-5
        p_diag[self.dim_e+5] = 2e-4
        return np.diag(p_diag)

    def reset(self, e_meas: Optional[np.ndarray] = None):
        self.x = np.zeros(self.dim_x)
        if e_meas is not None:
            e_arr = np.asarray(e_meas, dtype=np.float64).flatten()
            if e_arr.shape[0] == self.dim_e and np.all(np.isfinite(e_arr)):
                self.x[:self.dim_e] = e_arr
                self.initialized = True
            else:
                self.initialized = False
        else:
            self.initialized = False
        self.P = self._init_cov()
        self.last_time = None
        self.last_innovation = 0.0

    def step(self,
             e_meas: np.ndarray,
             L_s: np.ndarray,
             v_applied: np.ndarray,
             t_now: float,
             stale_timeout: float = 0.30,
             pts_norm: Optional[np.ndarray] = None,
             depth: float = 0.070) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full EKF predict and update step with stale watchdog and outlier reset.
        Returns:
            e_hat: np.ndarray of shape (dim_e,)
            b_hat: np.ndarray of shape (6,)
        """
        e_meas = np.asarray(e_meas, dtype=np.float64).flatten()
        if (e_meas.shape[0] != self.dim_e
                or not np.all(np.isfinite(e_meas))
                or not np.all(np.isfinite(L_s))
                or not np.all(np.isfinite(v_applied))):
            return self.x[:self.dim_e].copy(), self.x[self.dim_e:].copy()

        dt = None if self.last_time is None else (t_now - self.last_time)
        if (not self.initialized) or dt is None or dt <= 0.0 or dt > stale_timeout:
            self.reset(e_meas)
            self.last_time = t_now
            return self.x[:self.dim_e], self.x[self.dim_e:]

        dt = max(1e-3, min(0.1, dt))

        # 1. State Prediction with leaky sigma-modification on velocity bias to prevent
        #    unbounded drift along the weakly observable tilt singular vectors of L_s.
        e_est = self.x[:self.dim_e]
        b_est = self.x[self.dim_e:]
        b_decay = 1.0 - min(0.5, self.b_leak_rate * dt)
        v_tot = v_applied + b_est

        e_pred = e_est + dt * (L_s @ v_tot)
        b_pred = b_decay * b_est

        # Compute Jacobian F_k
        A_ee = np.zeros((self.dim_e, self.dim_e))
        if pts_norm is not None and np.all(np.isfinite(pts_norm)) and np.isfinite(depth) and depth > 1e-3:
            vx, vy, vz, wx, wy, wz = v_tot
            Z = max(0.01, float(depth))
            for i in range(min(4, len(pts_norm))):
                x_p = float(pts_norm[i, 0])
                y_p = float(pts_norm[i, 1])
                A_ee[2*i, 2*i]     = vz / Z + y_p * wx - 2.0 * x_p * wy
                A_ee[2*i, 2*i+1]   = x_p * wx + wz
                A_ee[2*i+1, 2*i]   = -y_p * wy - wz
                A_ee[2*i+1, 2*i+1] = vz / Z + 2.0 * y_p * wx - x_p * wy

        F = np.eye(self.dim_x)
        F[:self.dim_e, :self.dim_e] += dt * A_ee
        F[:self.dim_e, self.dim_e:] = dt * L_s
        F[self.dim_e:, self.dim_e:] *= b_decay

        Q = self.Q_base * dt
        P_pred = F @ self.P @ F.T + Q

        # 2. Measurement Update
        innov = e_meas - e_pred
        innov_norm = float(np.max(np.abs(innov)))
        self.last_innovation = innov_norm

        if innov_norm > self.innov_reset:
            # Outlier / feature re-ordering jump: reset state without corrupting bias
            self.resets += 1
            self.x[:self.dim_e] = e_meas
            self.P = self._init_cov()
        else:
            S = self.H @ P_pred @ self.H.T + self.R
            S_reg = 0.5 * (S + S.T) + 1e-12 * np.eye(self.dim_e)
            K = np.linalg.solve(S_reg, (P_pred @ self.H.T).T).T

            self.x = np.concatenate([e_pred, b_pred]) + K @ innov
            self.x[self.dim_e:self.dim_e+3] = np.clip(
                self.x[self.dim_e:self.dim_e+3], -self.b_trans_max, self.b_trans_max
            )
            self.x[self.dim_e+3:] = np.clip(
                self.x[self.dim_e+3:], -self.b_rot_max, self.b_rot_max
            )

            # Joseph-form covariance update: P = (I - K H) P_pred (I - K H)^T + K R K^T
            I_KH = np.eye(self.dim_x) - K @ self.H
            P_new = I_KH @ P_pred @ I_KH.T + K @ self.R @ K.T
            P_new = 0.5 * (P_new + P_new.T)
            diag_idx = np.arange(self.dim_x)
            P_new[diag_idx, diag_idx] = np.clip(np.diag(P_new), 1e-9, 1.0)
            self.P = P_new

        self.last_time = t_now
        return self.x[:self.dim_e], self.x[self.dim_e:]

    def predict_ahead(self, L_s: np.ndarray, displacement_cam: np.ndarray) -> np.ndarray:
        """
        Forward-propagate the filtered feature error across the transport delay without
        mutating the filter state (Smith-predictor output path):
            e(t_now + T_d) = e_hat(t_meas) + L_s * integral(v_realised + b_v) dt
        displacement_cam is the realised camera-frame displacement [m, m, m, rad, rad, rad]
        accumulated from the frame exposure time to the instant the command takes effect.
        """
        e_est = self.x[:self.dim_e]
        if not self.initialized:
            return e_est.copy()
        return e_est + L_s @ np.asarray(displacement_cam, dtype=np.float64).reshape(6)


class JerkLimitedProfiler:
    """
    Object-oriented jerk-limited (S-curve) velocity profiler.
    Provides both a stateless discrete-time braking step and a stateful multi-axis
    tracker that guarantees zero velocity and acceleration overshoot.
    """

    def __init__(self, num_axes: int = 6):
        self.num_axes = int(num_axes)
        self.velocity = np.zeros(self.num_axes, dtype=np.float64)
        self.acceleration = np.zeros(self.num_axes, dtype=np.float64)

    def reset(self) -> None:
        """Reset all axes to rest."""
        self.velocity[:] = 0.0
        self.acceleration[:] = 0.0

    @staticmethod
    def step(v: float, a: float, v_target: float,
             a_max: float, j_max: float, dt: float) -> Tuple[float, float]:
        """
        One step of a jerk-limited (S-curve) velocity tracker.
        The acceleration set-point is the largest value that can still be bled back to zero in
        steps of j_max * dt before the velocity reaches its target (discrete form of
        a = sqrt(2 * j_max * |dv|)): n steps of decreasing acceleration cover
        j_max * dt^2 * n (n + 1) / 2 of velocity, so a = n * j_max * dt with
        n = (sqrt(1 + 8 |dv| / (j_max dt^2)) - 1) / 2. Neither velocity nor acceleration
        overshoots. Returns the new (velocity, acceleration). An axis at rest with a zero
        target stays at exactly 0.0.
        """
        dv = v_target - v
        if abs(dv) < 1e-12 and abs(a) < 1e-12:
            return float(v_target), 0.0
        safe_dt = max(1e-6, float(dt))
        safe_a_max = max(1e-9, float(a_max))
        safe_j_max = max(1e-9, float(j_max))
        jdt = safe_j_max * safe_dt
        denom = max(1e-18, jdt * safe_dt)
        n_steps = 0.5 * (float(np.sqrt(1.0 + 8.0 * abs(dv) / denom)) - 1.0)
        a_des = float(np.sign(dv)) * min(safe_a_max, n_steps * jdt)
        da = float(np.clip(a_des - a, -jdt, jdt))
        a_new = a + da
        v_new = v + a_new * safe_dt
        if (v_target - v_new) * dv <= 0.0:
            return float(v_target), 0.0
        return float(v_new), float(a_new)

    def update(self, v_targets: np.ndarray, a_limits: np.ndarray,
               j_limits: np.ndarray, dt: float) -> np.ndarray:
        """Advance all axes one jerk-limited S-curve step and return updated velocity vector."""
        for i in range(self.num_axes):
            v_i, a_i = self.step(
                float(self.velocity[i]),
                float(self.acceleration[i]),
                float(v_targets[i]),
                float(a_limits[i]),
                float(j_limits[i]),
                dt,
            )
            self.velocity[i] = v_i
            self.acceleration[i] = a_i
        return self.velocity.copy()


# Backward-compatible module-level alias
jerk_limited_step = JerkLimitedProfiler.step


class IBVSControllerNode:
    """
    Flight Control Computer IBVS Guidance Node.
    Computes 6-DOF spatial control wrench F_u from normalized hierarchical image feature errors.
    """
    def __init__(self,
                  camera_matrix: np.ndarray,
                  target_type: str = "circular",     # "circular" (ISS) or "square"
                  outer_size_m: float = 0.100,       # 100 mm outer collar / ring
                  inner_size_m: float = 0.020,       # 20 mm inner micro-target
                  marker_size_m: Optional[float] = None,  # Compatibility alias
                  standoff_depth_m: float = 0.073,   # Final docking standoff (73.0 mm: 72.03 mm outer cam body + recessed lens)
                  standoff_tolerance_m: float = 0.005,  # Configurable standoff tolerance (+/- 5.0 mm = 68..78 mm)
                  docking_err_threshold_px: float = 350.0, # RMS feature tracking error threshold for docking (350 px capture envelope)
                  lateral_tol_mm: float = 7.0,       # Centre-to-centre (camera axis vs ArUco centre) offset to CONFIRM dock (+2 mm widened)
                  lateral_hold_mm: float = 10.0,     # Hysteresis: stay docked while lateral offset <= this (+2 mm widened)
                  lateral_abort_mm: float = 15.0,    # Inside petal zone, back off if lateral offset exceeds this
                  lateral_assist_gain: float = 0.8,  # Metric lateral centering gain (1/s) on tvec X/Y
                  lateral_assist_max_mps: float = 0.015, # Clamp for lateral assist velocity (15 mm/s)
                  sequential_1dof: bool = False,      # Default False: execute full coupled 6-DOF twist [vx, vy, vz, wx, wy, wz] simultaneously at time t
                  z_min_m: float = 0.200,            # 200 mm transition threshold
                  z_max_m: float = 0.300,            # 300 mm transition threshold
                  beta_steepness: float = 80.0,      # Sigmoidal transition steepness
                  control_law: str = "LQG",           # "LQG" (optimal EKF state+bias + LQR), "LQR" (optimal), "PID", or "ESO"
                  # Optimal LQR visual servoing weights
                  q_img: float = 100.0,               # LQR feature tracking state penalty (pixel weight)
                  r_trans: float = 1.0,               # LQR penalty on lateral translation (vx, vy)
                  r_depth: float = 1.5,               # LQR penalty on forward approach (vz)
                  r_tilt: float = 80.0,               # LQR penalty on tilt rotations (wx, wy) - suppresses ill-conditioned modes
                  r_yaw: float = 5.0,                 # LQR penalty on in-plane yaw (wz)
                  # LQG / EKF state and disturbance bias estimation parameters
                  q_ekf_e: float = 1e-4,              # EKF process noise on normalized feature error
                  q_ekf_b_trans: float = 1e-3,        # EKF process noise on translation velocity bias (m/s)^2/s
                  q_ekf_b_rot: float = 1e-3,          # EKF process noise on angular velocity bias (rad/s)^2/s
                  r_ekf_pixel: float = 1.0,           # EKF feature measurement noise in pixels (1.0 px)
                  k_bias: float = 0.8,                # LQG bias cancellation gain [0..1]
                  ekf_innovation_reset: float = 0.25, # EKF innovation outlier gate
                  # PID gains on feature error
                  kp_img: float = 1.0,                # Proportional gain
                  ki_img: float = 0.05,               # Integral gain
                  kd_img: float = 0.02,               # Derivative gain
                  # Damping and observer gains
                  damping_factor: float = 0.05,
                  # Legacy compatibility gains
                  k_r: float = 8.0,
                  l_d: float = 15.0,
                  eta: float = 0.05,
                  k_epsilon: float = 0.5,
                  epsilon: float = 0.01,
                  lambda_gain: float = 0.6,
                  # Observer-based control parameters
                  lambda_0: float = 1.2,              # Gain near zero error (1/s)
                  lambda_inf: float = 0.5,            # Gain at large error (1/s)
                  lambda_slope: float = 15.0,         # d(lambda)/d|e| at |e| = 0
                  observer_bandwidth: float = 6.0,    # ESO bandwidth w_o (rad/s)
                  dob_gain: float = 0.0,              # Disturbance compensation gain k_dob [0..1] (default 0.0 = pure proportional IBVS, >0 = ESO disturbance rejection)
                  disturbance_max: float = 0.30,      # |d_hat| clamp (normalized units / s)
                  innovation_reset: float = 0.15,     # Innovation gate (normalized units)
                  observer_timeout_s: float = 0.30,   # Re-init observer after this dropout
                  actuator_tau_s: float = 0.10,       # CDPR first-order response lag model (s)
                  max_lin_accel_mps2: float = 0.08,   # Command slew limit 80 mm/s^2
                  max_ang_accel_degps2: float = 40.0, # Command slew limit 40 deg/s^2
                  # Orbital dynamics parameters (LEO default)
                  orbit_mu: float = 3.986004418e14,  # Earth gravitational parameter (m^3/s^2)
                  orbit_radius_m: float = 6.778e6,   # LEO orbital radius ~400km alt (m)
                  spacecraft_inertia: Optional[np.ndarray] = None, # 3x3 inertia tensor in camera frame
                  # Safety limits
                  max_linear_vel_mps: float = 0.035,   # 35.0 mm/s
                  max_angular_vel_degps: float = 15.0, # 15.0 deg/s
                  max_yaw_deg: float = 10.0,           # Attitude clamp on yaw (host wrench LP is the binding limit)
                  max_tilt_deg: float = 10.0,          # Attitude clamp on roll / pitch (host wrench LP is the binding limit)
                  # Latency compensation (Smith-predictor style forward propagation)
                  camera_latency_s: float = 0.033,     # Exposure + readout before the frame timestamp (s)
                  link_latency_s: float = 0.015,       # UDP transport + host 50 Hz loop dead time (s)
                  # Sequential 1-DOF refinements & As-Built 80/90 mm 45-deg Petal Rig Model
                  align_done_mm: float = 2.2,          # Per-axis deadband (+/- 2.2 mm) to commit straight to slide-in
                  align_reopen_mm: Optional[float] = None,  # Re-open an aligned axis above this (default lateral_tol / sqrt(2))
                  yaw_tol_deg: float = 1.5,            # Relative yaw / pitch that triggers ALIGN_YAW / ALIGN_PITCH
                  yaw_done_deg: float = 0.8,           # ALIGN_YAW / ALIGN_PITCH completes below this
                  yaw_hold_deg: float = 2.2,           # Forward approach is frozen above this relative yaw / pitch
                  align_pitch: bool = True,            # Align relative pitch (target tilted up / down) from PnP
                  align_roll: bool = False,            # Align relative roll from PnP. Off by default: the cable
                                                       # structure matrix W has a ~0.9 mm roll-moment arm
                                                       # (sigma_6 = 0.0025), so only +/-0.25 deg of roll is
                                                       # wrench-feasible at the mate pose.
                  roll_tol_deg: float = 3.0,           # Relative roll that triggers ALIGN_ROLL
                  roll_done_deg: float = 1.5,          # ALIGN_ROLL completes below this
                  roll_offset_deg: float = 0.0,        # Marker roll reading when the ports are clocked correctly
                  yaw_offset_deg: float = 0.0,         # PnP yaw reading at a verified flush mate (camera mount offset)
                  pitch_offset_deg: float = 0.0,       # PnP pitch reading at a verified flush mate (camera mount offset)
                  att_dock_tol_deg: Optional[float] = None,  # Max relative yaw / pitch to CONFIRM a dock (default att_tol_deg).
                                                       # Below att_tol_deg the terminal re-align is bounded by the budget.
                  att_tol_deg: float = 3.0,            # Attitude tolerance: yaw / pitch within +/- this is NOT aligned;
                                                       # translation (X, Y, Z) and docking proceed. Raises yaw_tol_deg.
                  att_done_deg: Optional[float] = None,  # Attitude phase completes below this (default att_tol / 2)
                  att_max_time_s: float = 6.0,         # Per-attempt rotation budget; then the axis is accepted as-is
                  att_max_attempts: int = 2,           # Openings per attitude axis per engagement; then accepted as-is
                  att_decision_tau_s: float = 1.0,     # Slow low-pass on yaw / pitch for open / exit / flush decisions
                  yaw_gain: float = 1.0,               # P-gain on measured relative yaw (1/s)
                  max_yaw_rate_degps: float = 3.0,     # Yaw-rate ceiling during ALIGN_YAW
                  yaw_trust_sigma_deg: float = 1.5,    # Use PnP yaw only when its predicted 1-sigma noise is below this
                  yaw_filter_tau_s: float = 0.25,      # Low-pass time constant on measured relative yaw
                  max_lin_jerk_mps3: float = 0.40,     # S-curve jerk limit 400 mm/s^3
                  max_ang_jerk_degps3: float = 200.0,  # S-curve jerk limit 200 deg/s^3
                  port_offset_mm: Tuple[float, float] = (-2.6, -1.0),  # Camera-axis to port-axis offset (camera X, Y) measured at hard mate
                  ring_outer_diam_mm: float = 90.0,    # As-built docking collar OD (90 mm)
                  ring_inner_diam_mm: float = 80.0,    # As-built docking collar ID (80 mm, 5 mm wall)
                  petal_height_mm: float = 20.0,       # Guiding petal height (20 mm out of 40 mm port extrusion)
                  petal_angle_deg: float = 45.0,       # Inward petal fold angle (45 deg conical capture funnel)
                  petal_count: int = 3,                # 3 symmetric intermeshing petals per port (120 deg spacing)
                  mate_clearance_mm: float = 0.1,      # Coaxial ring-to-petal seating clearance at hard mate (0.1 mm)
                  lyapunov_clf: bool = True,           # Direct Lyapunov CLF stability supervisor over LQG
                  clf_gamma: float = 0.8,              # Nominal CLF decay factor over LQR dissipation metric
                  dock_verify_time_s: float = 3.5):    # Stationary stop-and-monitor hold (s) before confirming DOCKED
        """
        Initialize the upgraded IBVS Guidance Controller.
        """
        self.camera_matrix = np.ascontiguousarray(camera_matrix, dtype=np.float64)
        self.fx = float(camera_matrix[0, 0])
        self.fy = float(camera_matrix[1, 1])
        self.cx = float(camera_matrix[0, 2])
        self.cy = float(camera_matrix[1, 2])
        self.target_type = str(target_type).lower()

        if marker_size_m is not None and marker_size_m > 0.05:
            self.outer_size = marker_size_m
        else:
            self.outer_size = outer_size_m
        self.inner_size = inner_size_m

        self.standoff_depth = standoff_depth_m
        self.standoff_depth_m = standoff_depth_m
        self.standoff_tolerance_m = float(standoff_tolerance_m)
        self.dock_verify_time_s = max(0.0, float(dock_verify_time_s))
        self._dock_verifying = False
        self._dock_verify_elapsed_s = 0.0
        self._dock_verify_anchor_z: Optional[float] = None
        self._dock_verify_last_t: Optional[float] = None
        self._dock_verify_stale_s = 0.0
        self.docking_err_threshold_px = float(docking_err_threshold_px)
        self.lateral_tol_mm = float(lateral_tol_mm)
        self.lateral_hold_mm = float(max(lateral_hold_mm, lateral_tol_mm))
        self.lateral_abort_mm = float(max(lateral_abort_mm, self.lateral_hold_mm))
        self.lateral_assist_gain = float(lateral_assist_gain)
        self.lateral_assist_max_mps = float(lateral_assist_max_mps)
        self.sequential_1dof = bool(sequential_1dof)
        self._in_forward_approach = False
        self._guidance_phase = "INIT"
        self.z_min = z_min_m
        self.z_max = z_max_m
        self.beta = beta_steepness

        # Control law selection: "LQG", "LQR", "PID", or "ESO"
        self.control_law = str(control_law).upper()
        self.q_img = float(q_img)
        self.r_trans = float(r_trans)
        self.r_depth = float(r_depth)
        self.r_tilt = float(r_tilt)
        self.r_yaw = float(r_yaw)
        self.q_ekf_e = float(q_ekf_e)
        self.q_ekf_b_trans = float(q_ekf_b_trans)
        self.q_ekf_b_rot = float(q_ekf_b_rot)
        self.r_ekf_pixel = float(r_ekf_pixel)
        self.k_bias = float(np.clip(k_bias, 0.0, 1.0))
        self.ekf_innovation_reset = float(ekf_innovation_reset)
        self.kp_img = float(kp_img)
        self.ki_img = float(ki_img)
        self.kd_img = float(kd_img)
        self._integral_e = np.zeros(8, dtype=np.float64)
        self._prev_e: Optional[np.ndarray] = None

        # Verified control gains
        self.k_r = k_r
        self.l_d = l_d
        self.eta = eta
        self.k_epsilon = k_epsilon
        self.epsilon = epsilon
        self.damping_factor = damping_factor
        self.lambda_gain = lambda_gain

        # Observer-based control parameters
        self.lambda_0 = float(lambda_0)
        self.lambda_inf = float(min(lambda_inf, lambda_0))
        self.lambda_slope = float(lambda_slope)
        self.observer_bandwidth = float(observer_bandwidth)
        self.dob_gain = float(np.clip(dob_gain, 0.0, 1.0))
        self.disturbance_max = float(disturbance_max)
        self.innovation_reset = float(innovation_reset)
        self.observer_timeout_s = float(observer_timeout_s)
        self.actuator_tau_s = max(0.0, float(actuator_tau_s))
        self.max_lin_accel = float(max_lin_accel_mps2)
        self.max_ang_accel = float(np.radians(max_ang_accel_degps2))
        self.max_lin_jerk = float(max_lin_jerk_mps3)
        self.max_ang_jerk = float(np.radians(max_ang_jerk_degps3))

        # Latency model: measurement age (camera) + dead time (link) + first-order lag (actuator)
        self.camera_latency_s = max(0.0, float(camera_latency_s))
        self.link_latency_s = max(0.0, float(link_latency_s))
        self._v_hist: list = []            # [(t, realised camera twist (6,))] for delay integration
        self._last_meas_time: Optional[float] = None

        # Sequential 1-DOF hysteresis thresholds. The re-open threshold defaults to
        # lateral_tol / sqrt(2) so that two axes that are each "aligned" can never sum to a
        # lateral offset above the docking tolerance (removes the 5-8 mm dead zone).
        self.align_done_mm = float(align_done_mm)
        if align_reopen_mm is None:
            align_reopen_mm = 0.98 * float(lateral_tol_mm) / np.sqrt(2.0)
        self.align_reopen_mm = float(max(align_reopen_mm, self.align_done_mm + 0.5))
        # Attitude tolerance. PnP yaw / pitch carries noise and a fixed bias (camera mount,
        # placeholder calibration); with a 1.5 deg trigger and 0.8 deg completion the rig chased it
        # for 50 s at 142 mm (21:32 run: 25+ YAW / PITCH openings, 31 mm / 26 mm offsets never
        # corrected). Inside att_tol_deg the attitude is accepted and X, Y, Z carry on.
        self.att_tol_deg = float(att_tol_deg)
        self.yaw_tol_deg = float(max(yaw_tol_deg, att_tol_deg))
        if att_done_deg is None:
            att_done_deg = max(yaw_done_deg, 0.5 * self.yaw_tol_deg)
        self.yaw_done_deg = float(min(att_done_deg, self.yaw_tol_deg))
        self.yaw_hold_deg = float(max(yaw_hold_deg, 1.5 * self.yaw_tol_deg))
        self.att_max_time_s = float(att_max_time_s)
        self.att_max_attempts = int(max(1, att_max_attempts))
        self.att_decision_tau_s = float(att_decision_tau_s)
        self._att_settled: set = set()             # Attitude axes accepted as-is for this engagement
        self._att_attempts: Dict[str, int] = {}
        self._att_phase_t = 0.0                    # Time in the current attitude attempt (s)
        self._att_phase_t_ax: Dict[str, float] = {}  # Per-axis attempt time (s), kept across short flickers
        self._att_err0_ax: Dict[str, float] = {}     # Per-axis error at the start of the attempt (deg)
        self._att_left_t: Dict[str, float] = {}      # Time each attitude axis last stopped being active
        self.att_resume_grace_s = 1.5              # Re-opening within this resumes the same attempt
        self.att_min_progress_deg = 1.5            # Required reduction in 3 s (or 30 % of a small error)
        self._in_petal_latch = False
        self._front_att_checked = False            # True once front-zone (Z <= 105 mm) attitude check has run
        self._backoff_latch = False                # Hysteretic petal-protection back-off latch (103 -> 108 mm)
        self._att_phase_err0 = 0.0                 # Error at the start of the attempt (deg)
        # Direct Lyapunov CLF supervisory layer over LQG
        self.lyapunov_clf = bool(lyapunov_clf)
        self.clf_gamma = float(max(0.05, clf_gamma))
        self.last_lyap_v = 0.0
        self.last_lyap_vdot = 0.0
        self.last_lyap_projected = False
        self._yaw_slow: Optional[float] = None     # Slow-filtered relative yaw / pitch (rad)
        self._pitch_slow: Optional[float] = None
        self.yaw_gain = float(yaw_gain)
        self.max_yaw_rate = float(np.radians(max_yaw_rate_degps))
        self.yaw_trust_sigma_deg = float(yaw_trust_sigma_deg)
        self.yaw_filter_tau_s = float(yaw_filter_tau_s)
        self._yaw_rel_f: Optional[float] = None    # Filtered relative yaw (rad)
        self._pitch_rel_f: Optional[float] = None  # Filtered relative pitch (rad)
        self._roll_rel_f: Optional[float] = None   # Filtered relative roll (rad)
        self.align_pitch = bool(align_pitch)
        self.align_roll = bool(align_roll)
        self.roll_tol_deg = float(roll_tol_deg)
        self.roll_done_deg = float(min(roll_done_deg, roll_tol_deg))
        self.roll_offset_deg = float(roll_offset_deg)
        self.yaw_offset_deg = float(yaw_offset_deg)
        self.pitch_offset_deg = float(pitch_offset_deg)
        self.att_dock_tol_deg = float(self.yaw_tol_deg if att_dock_tol_deg is None else att_dock_tol_deg)
        # Attitude axes the host could not execute (wrench-infeasible): skipped until re-armed
        self._att_blocked: set = set()
        self._att_block_timer: float = 0.0
        self.port_offset_mm = (float(port_offset_mm[0]), float(port_offset_mm[1]))
        self._align_latch = ""                     # Axis currently being aligned
        self._terminal_att = False                 # Re-aligning attitude after a terminal "not flush" exit
        self._lat_np_ref = None                    # Lateral no-progress detector: reference offset (mm)
        self._lat_np_t = 0.0                       # ... time without progress (s)
        self._backoff_until_z = None               # Un-jam back-off target standoff (m)
        self._acc_body = np.zeros(6)                # S-curve acceleration state [lin(3), ang(3)]
        # Hard-stop (mated) detection: forward commanded but no forward progress
        self._z_f: Optional[float] = None           # Low-pass standoff for progress detection (m)
        self._fwd_hist: list = []                   # Legacy compatibility list
        self._fwd_anchor_z: Optional[float] = None  # Closest filtered Z achieved during forward push (m)
        self._fwd_stalled_push_m: float = 0.0       # Cumulative forward push without >=0.5 mm Z progress (m)
        self._fwd_stall_time_s: float = 0.0         # Active forward push duration without Z progress (s)
        self._hard_stop = False
        self._hard_stop_z = 0.0
        self.host_workspace_limited = False         # Set by the runner from host telemetry
        self.host_cable_hold = False                # Host blocks forward advance: a winch is stalled
        self.host_guidance_phase = ""               # Host active guidance phase string

        # As-Built 3D Docking Collar & Guiding Petal Funnel Geometry (CAD specification):
        #   90 mm OD, 80 mm ID (5 mm wall), 40 mm total extrusion = 20 mm base + 20 mm petals,
        #   3 symmetric intermeshing petals folded inwards at 45 deg, 0.1 mm coaxial fit.
        self.ring_outer_diam_mm = float(ring_outer_diam_mm)
        self.ring_inner_diam_mm = float(ring_inner_diam_mm)
        self.petal_height_mm = float(petal_height_mm)
        self.petal_angle_deg = float(petal_angle_deg)
        self.petal_count = max(3, int(petal_count))
        self.mate_clearance_mm = float(mate_clearance_mm)

        # Terminal approach profile (task: 103 -> 85 -> 65 mm)
        self.petal_contact_m = 0.103
        self.v_free_mps = 0.025
        self.v_petal_entry_mps = 0.015
        self.v_petal_exit_mps = 0.008
        self.v_touch_mps = 0.003
        self.v_creep_mps = 0.0015

        # Orbital mechanics parameters
        self.orbit_mu = orbit_mu
        self.orbit_radius = orbit_radius_m
        self.mean_motion = np.sqrt(self.orbit_mu / (self.orbit_radius ** 3)) # n ~ 0.00113 rad/s

        # Spacecraft inertia tensor in camera frame (0.5 kg testbed satellite platform)
        if spacecraft_inertia is not None:
            self.J_c = np.ascontiguousarray(spacecraft_inertia, dtype=np.float64)
        else:
            self.J_c = np.diag([0.000683, 0.000867, 0.001017])  # [I_xx, I_yy, I_zz] in kg*m^2
        self.J_c_inv = np.linalg.pinv(self.J_c)

        # Safety Clamping Boundaries
        self.max_v = max_linear_vel_mps
        self.max_w = np.radians(max_angular_vel_degps)
        self.max_yaw_deg = max_yaw_deg
        self.max_tilt_deg = float(max_tilt_deg)

        # State Machine: 'STANDBY', 'START_HOMING', 'IBVS_ACTIVE', 'HOLD_POSE', 'RETURN_TO_FLOOR', 'ESTOP'
        self.current_mode = "STANDBY"

        # Precompute desired feature coordinates in normalized and pixel space
        self.desired_features_norm_out: Optional[np.ndarray] = None
        self.desired_features_norm_in: Optional[np.ndarray] = None
        self.desired_features: Optional[np.ndarray] = None  # Pixel-space desired features for HUD drawing
        self.compute_ideal_docking_features()

        # Dynamic state storage
        self.prev_error: Optional[np.ndarray] = None   # Legacy (unused by ESO law)
        self.integral_h: Optional[np.ndarray] = None   # Legacy (unused by ESO law)
        self.prev_time: Optional[float] = None
        self.prev_docked: bool = False
        self.is_docked: bool = False
        self._docking_confirmed_frames: int = 0

        # Extended State Observers (one per feature scale, both kept warm)
        self.eso_out = FeatureESO(8, self.observer_bandwidth, self.disturbance_max, self.innovation_reset)
        self.eso_in = FeatureESO(8, self.observer_bandwidth, self.disturbance_max, self.innovation_reset)

        # Extended Kalman Filters (one per feature scale, both kept warm)
        self.ekf_out = ExtendedKalmanFilterIBVS(
            dim_e=8, q_e=self.q_ekf_e, q_b_trans=self.q_ekf_b_trans, q_b_rot=self.q_ekf_b_rot,
            r_pixel=self.r_ekf_pixel, focal_length=self.fx, innovation_reset=self.ekf_innovation_reset
        )
        self.ekf_in = ExtendedKalmanFilterIBVS(
            dim_e=8, q_e=self.q_ekf_e, q_b_trans=self.q_ekf_b_trans, q_b_rot=self.q_ekf_b_rot,
            r_pixel=self.r_ekf_pixel, focal_length=self.fx, innovation_reset=self.ekf_innovation_reset
        )
        self.last_bias = np.zeros(6)
        self.last_bias_trans_norm = 0.0
        self.last_bias_rot_norm = 0.0
        self.last_ekf_innovation = 0.0

        # Applied command memory (camera frame, rad/s for angular) for observer prediction
        self._v_cam_cmd = np.zeros(6)     # Last commanded (post clamp / slew) camera twist
        self._v_cam_est = np.zeros(6)     # Lag-filtered estimate of the twist actually realised
        self._prev_v_body = np.zeros(3)   # Slew-limiter memory (body frame, m/s)
        self._prev_w_body = np.zeros(3)   # Slew-limiter memory (body frame, rad/s)
        self.last_lambda = 0.0
        self.last_disturbance_norm = 0.0
        self.last_innovation = 0.0

        # Telemetry storage
        self.last_wrench = np.zeros(6)
        self.last_twist = np.zeros(6)
        self.last_w_hcw = np.zeros(6)
        self.integrated_pose = np.zeros(6) # [x, y, z, roll, pitch, yaw]

    def compute_ideal_docking_features(self):
        """
        Precompute ideal docking features s* on the normalized image plane
        when the camera is directly aligned with the target at standoff_depth.
        """
        # Outer target: 180 mm target points (Circular ISS or Square)
        half_out = self.outer_size / 2.0
        if getattr(self, "target_type", "circular") in ["circular", "iss", "idss"]:
            # Cardinal points on circular ring: Zenith (Top), Starboard (Right), Nadir (Bottom), Port (Left)
            pts_obj_out = np.array([
                [0.0, -half_out],
                [half_out, 0.0],
                [0.0, half_out],
                [-half_out, 0.0]
            ], dtype=np.float64)
        else:
            pts_obj_out = np.array([
                [-half_out, -half_out],
                [ half_out, -half_out],
                [ half_out,  half_out],
                [-half_out,  half_out]
            ], dtype=np.float64)
        # Normalized coordinates: x* = (X + off_x)/Z*, y* = (Y + off_y)/Z*
        off_xy_m = np.array([self.port_offset_mm[0] / 1000.0, self.port_offset_mm[1] / 1000.0], dtype=np.float64)
        self.desired_features_norm_out = (pts_obj_out + off_xy_m) / self.standoff_depth

        # Inner micro-target: 30 mm square corners
        half_in = self.inner_size / 2.0
        pts_obj_in = np.array([
            [-half_in, -half_in],
            [ half_in, -half_in],
            [ half_in,  half_in],
            [-half_in,  half_in]
        ], dtype=np.float64)
        self.desired_features_norm_in = (pts_obj_in + off_xy_m) / self.standoff_depth

        # Compute corresponding pixel coordinates for HUD visualization
        s_star_out_px = np.zeros((4, 2))
        for i in range(4):
            x_norm, y_norm = self.desired_features_norm_out[i]
            s_star_out_px[i, 0] = self.fx * x_norm + self.cx
            s_star_out_px[i, 1] = self.fy * y_norm + self.cy
        self.desired_features_out_px = s_star_out_px

        s_star_in_px = np.zeros((4, 2))
        for i in range(4):
            x_norm, y_norm = self.desired_features_norm_in[i]
            s_star_in_px[i, 0] = self.fx * x_norm + self.cx
            s_star_in_px[i, 1] = self.fy * y_norm + self.cy
        self.desired_features_in_px = s_star_in_px

        # Default desired_features matches terminal docking scale (inner micro-target)
        self.desired_features = s_star_in_px

    def compute_interaction_matrix(self,
                                   features_norm: np.ndarray,
                                   depths: np.ndarray) -> np.ndarray:
        """
        Compute the 8x6 analytical Interaction Matrix (Image Jacobian) L_s
        for 4 normalized feature points:
            x_i = (u_i - c_x) / f_x
            y_i = (v_i - c_y) / f_y

            L_s_i = [ -1/Z   0    x_i/Z   x_i*y_i   -(1 + x_i^2)   y_i  ]
                    [   0  -1/Z   y_i/Z  1 + y_i^2   -x_i*y_i    -x_i  ]

        Args:
            features_norm: Array of shape (4, 2) [x_i, y_i]
            depths: Array of shape (4,) or scalar depth Z in meters

        Returns:
            L_s: np.ndarray of shape (8, 6)
        """
        L_stack = np.zeros((8, 6), dtype=np.float64)
        if features_norm is None:
            return L_stack
        pts = np.asarray(features_norm, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] < 2 or not np.all(np.isfinite(pts[:4, :2])):
            return L_stack
        depth_arr = np.atleast_1d(np.asarray(depths, dtype=np.float64))
        if depth_arr.size == 0 or not np.all(np.isfinite(depth_arr)):
            depth_arr = np.array([self.standoff_depth], dtype=np.float64)

        for i in range(4):
            x = float(pts[i, 0])
            y = float(pts[i, 1])
            z_raw = float(depth_arr[i] if i < len(depth_arr) else depth_arr[0])
            z = max(0.01, z_raw if np.isfinite(z_raw) else self.standoff_depth)

            row = i * 2
            # Row 1: x_dot dynamics
            L_stack[row, 0] = -1.0 / z
            L_stack[row, 1] = 0.0
            L_stack[row, 2] = x / z
            L_stack[row, 3] = x * y
            L_stack[row, 4] = -(1.0 + x ** 2)
            L_stack[row, 5] = y

            # Row 2: y_dot dynamics
            L_stack[row + 1, 0] = 0.0
            L_stack[row + 1, 1] = -1.0 / z
            L_stack[row + 1, 2] = y / z
            L_stack[row + 1, 3] = 1.0 + y ** 2
            L_stack[row + 1, 4] = -x * y
            L_stack[row + 1, 5] = -x

        return L_stack

    def compute_blending_weight(self, z: float) -> float:
        """
        Compute smooth sigmoidal blending weight w(Z) in [0, 1] across [Z_min, Z_max]:
            w(Z) = 1 / (1 + exp(-beta * (Z - (Z_max + Z_min) / 2)))

        w -> 1 when Z >> Z_max (outer collar tracking)
        w -> 0 when Z << Z_min (inner micro-target tracking)
        """
        z_mid = (self.z_max + self.z_min) / 2.0
        exp_arg = -self.beta * (z - z_mid)
        # Prevent numerical overflow
        exp_arg = np.clip(exp_arg, -50.0, 50.0)
        return float(1.0 / (1.0 + np.exp(exp_arg)))

    def compute_hcw_feedforward(self,
                                c_rho: np.ndarray,
                                C_Lc: np.ndarray) -> np.ndarray:
        """
        Compute Hill-Clohessy-Wiltshire relative orbital dynamics feedforward vector W = [W_trans^T, W_rot^T]^T:
            W_trans = C_Lc^T * A_1 * C_Lc * ^c rho
            W_rot   = -J_c^(-1) * [C_Lc^T * omega_L]_x * J_c * C_Lc^T * omega_L

        where:
            A_1 = diag(3*n^2, 0, -n^2)
            omega_L = [0, 0, n]^T
            C_Lc: Rotation matrix transforming target LVLH frame to camera frame
            ^c rho: Relative position vector in camera coordinates
        """
        n2 = self.mean_motion ** 2
        A_1 = np.diag([3.0 * n2, 0.0, -n2])
        omega_L = np.array([0.0, 0.0, self.mean_motion])

        # Translational drift acceleration
        # W_trans = C_Lc^T * A_1 * C_Lc * ^c_rho
        rho = np.asarray(c_rho, dtype=np.float64).reshape(3)
        W_trans = C_Lc.T @ (A_1 @ (C_Lc @ rho))

        # Rotational drift acceleration
        # omega_cam = C_Lc^T * omega_L
        omega_cam = C_Lc.T @ omega_L
        # Skew-symmetric cross product matrix [omega_cam]_x
        omega_skew = np.array([
            [0.0, -omega_cam[2], omega_cam[1]],
            [omega_cam[2], 0.0, -omega_cam[0]],
            [-omega_cam[1], omega_cam[0], 0.0]
        ], dtype=np.float64)

        W_rot = -self.J_c_inv @ (omega_skew @ (self.J_c @ omega_cam))

        W_total = np.zeros(6, dtype=np.float64)
        W_total[:3] = W_trans
        W_total[3:] = W_rot
        return W_total

    def petal_funnel_capture_mm(self, z_m: float) -> float:
        """
        Compute the 3D omnidirectional passive radial capture radius (mm) of the
        80 mm ID / 90 mm OD docking collar with N inward-folded guiding petals:
          - Each petal of height L_p (20 mm) folded inwards at theta_p (45 deg) projects
            radially inward by L_p * sin(theta_p) (~14.14 mm), discounted by the worst-case
            N-petal chord factor cos(pi / N) (0.5 for 3 petals -> ~7.07 mm 360-deg capture).
          - From initial petal overlap down to hard mate, the 45 deg inward ramp passively
            funnels lateral residual coaxially down to mate_clearance_mm (0.1 mm).
        """
        r_single_mm = self.petal_height_mm * float(np.sin(np.radians(self.petal_angle_deg)))
        chord_factor = float(np.cos(np.pi / self.petal_count))
        r_entry_max_mm = r_single_mm * chord_factor
        axial_rem_mm = max(0.0, (float(z_m) - self.standoff_depth) * 1000.0)
        slope = float(np.tan(np.radians(self.petal_angle_deg)))
        return float(min(r_entry_max_mm, self.mate_clearance_mm + slope * axial_rem_mm))

    def forward_speed_profile(self, z_m: float) -> float:
        """
        Terminal docking approach speed ceiling (m/s) as a function of standoff Z:
            Z > 103 mm      : free flight, min(25 mm/s, braking curve that arrives at 103 mm at 15 mm/s)
            103 -> 85 mm    : petal entry, linear 15 -> 8 mm/s
            85 -> 75 mm     : terminal touch, smoothstep 8 -> 3 mm/s (zero slope at both ends)
            75 -> 71 mm     : 3 -> 1.5 mm/s
            71 -> 70 mm     : 1.5 mm/s creep, so the hard stop is reached with ~2 N spring transient
            Z <= 70 mm      : 0 (no forward force on the mated hard stop)
        The profile is continuous, and its deceleration never exceeds max_lin_accel / 2.
        """
        z_s = self.standoff_depth
        z_touch = max(z_s + 0.015, min(0.085, self.petal_contact_m - 0.010))
        z_petal = max(self.petal_contact_m, z_touch + 1e-3)
        z_slow = z_s + 0.005
        z_creep = z_s + 0.001
        if z_m <= z_s:
            return 0.0
        if z_m <= z_creep:
            return self.v_creep_mps
        if z_m <= z_slow:
            u = (z_m - z_creep) / (z_slow - z_creep)
            return self.v_creep_mps + u * (self.v_touch_mps - self.v_creep_mps)
        if z_m <= z_touch:
            u = (z_m - z_slow) / max(1e-6, z_touch - z_slow)
            return self.v_touch_mps + (self.v_petal_exit_mps - self.v_touch_mps) * (3.0 * u * u - 2.0 * u ** 3)
        if z_m <= z_petal:
            u = (z_m - z_touch) / max(1e-6, z_petal - z_touch)
            return self.v_petal_exit_mps + u * (self.v_petal_entry_mps - self.v_petal_exit_mps)
        a_b = 0.5 * self.max_lin_accel
        v_brake = float(np.sqrt(self.v_petal_entry_mps ** 2 + 2.0 * a_b * (z_m - z_petal)))
        return min(self.v_free_mps, v_brake)

    def _history_integral(self, t0: float, t1: float) -> np.ndarray:
        """Integral of the realised camera twist (zero-order hold samples) over [t0, t1]."""
        out = np.zeros(6)
        if t1 <= t0 or not self._v_hist:
            return out
        for k, (tk, vk) in enumerate(self._v_hist):
            t_next = self._v_hist[k + 1][0] if k + 1 < len(self._v_hist) else t1
            a = max(t0, tk)
            b = min(t1, t_next)
            if b > a:
                out += vk * (b - a)
        return out

    def _relative_attitude(self, detection: Dict[str, Any], z_m: float) -> Tuple[Optional[float], Optional[float], Optional[float], float]:
        """
        Relative attitude of the target port axis w.r.t. the camera optical axis from PnP.

        With the detector's object-point convention (marker x right, y down), R = I when the
        marker is fronto-parallel, and the port axis is n = R[:, 2]. Then
            yaw   = atan2(n_x, n_z)   (rotation about camera Y = body -Z)
            pitch = atan2(n_y, n_z)   (rotation about camera X = body -Y)
            roll  = atan2(R[1,0], R[0,0])
        The 1-sigma yaw noise is predicted from the perspective lever arm, which scales with
        (size / Z)^2: a 20 mm marker at 70 mm gives ~0.5 px per degree, so the small marker
        alone cannot resolve 1 deg beyond ~110 mm. The larger outer collar is preferred when
        it is fully in view.
        Returns (yaw_rad, pitch_rad, roll_rad, sigma_deg); angles are None if no pose.
        """
        R = None
        size = self.inner_size
        R_out = detection.get('R_mat_out')
        R_board = detection.get('R_mat_board')
        if R_board is not None and not detection.get('pose_stale', False):
            # Attitude board: 52 mm corner spread -> (52/20)^2 = 6.8x the yaw sensitivity of the inner tag
            R, size = np.asarray(R_board, dtype=np.float64), float(detection.get('board_span_m', 0.052))
        elif (R_out is not None and detection.get('outer_detected', False)
                and not detection.get('fov_truncated', False)):
            R, size = np.asarray(R_out, dtype=np.float64), self.outer_size
        elif detection.get('R_mat_in') is not None:
            R = np.asarray(detection['R_mat_in'], dtype=np.float64)
            if not detection.get('pose_stale', False):
                size = max(size, 0.030)
        elif ('R_mat_in' not in detection and detection.get('rvec') is not None
              and detection.get('R_mat') is not None):
            # Legacy detection dict without per-scale attitude
            R = np.asarray(detection['R_mat'], dtype=np.float64)
            if not detection.get('inner_detected', False):
                size = self.outer_size
        if R is None or R.shape != (3, 3) or not np.all(np.isfinite(R)):
            return None, None, None, float('inf')
        n = R[:, 2].copy()
        if float(np.linalg.norm(n)) < 1e-6 or abs(float(n[2])) < 1e-6:
            return None, None, None, float('inf')
        if n[2] < 0.0:
            n = -n
        yaw = float(np.arctan2(n[0], n[2]))
        pitch = float(np.arctan2(-n[1], n[2]))
        roll = float(np.arctan2(R[1, 0], R[0, 0]))
        z_safe = float(z_m) if (np.isfinite(z_m) and z_m > 0.02) else 0.070
        px_per_deg = 0.52 * (size / 0.020) ** 2 * (0.070 / z_safe) ** 2 * (self.fx / 1245.0)
        sigma_deg = 0.3 / max(px_per_deg, 1e-6)
        return yaw, pitch, roll, sigma_deg

    def notify_command_not_applied(self):
        """
        The host is not executing FCC twists (e.g. ACQUIRING / SEARCHING / DOCKED). Clear the
        applied-command memory so the observers do not integrate phantom motion (which they
        would otherwise learn as a velocity bias and wind up) and so the S-curve restarts
        from rest when the host begins TRACKING.
        """
        self._v_cam_cmd = np.zeros(6)
        self._v_cam_est = np.zeros(6)
        self._v_hist.clear()
        self._last_meas_time = None
        self._prev_v_body = np.zeros(3)
        self._prev_w_body = np.zeros(3)
        self._acc_body = np.zeros(6)
        self.last_twist = np.zeros(6)
        self._lat_np_ref = None
        self._lat_np_t = 0.0
        self._backoff_until_z = None
        self._backoff_latch = False
        self.last_lyap_v = 0.0
        self.last_lyap_vdot = 0.0
        self.last_lyap_projected = False
        self._att_phase_t = 0.0
        self._att_phase_t_ax = {ax: 0.0 for ax in self._att_phase_t_ax}
        self._att_block_timer = 0.0
        self._hard_stop = False
        self._fwd_anchor_z = None
        self._fwd_stalled_push_m = 0.0
        self._fwd_stall_time_s = 0.0

    def _lyapunov_supervise_1dof(
        self,
        col: int,
        L_ctrl: np.ndarray,
        e_seq: np.ndarray,
        b_hat: np.ndarray,
        d_err_mm: float,
        z_now_m: float,
        lam: float,
        assist_body_mps: float,
        align_deadband_mm: float,
    ) -> Tuple[float, float, float, bool]:
        """
        1-DOF LQG + Direct Lyapunov CLF filter on translational camera axis col (0=X_c, 1=Y_c).
        LQG computes optimal regularized gain + EKF bias cancellation:
            v_lqr_c = -q_img * (L_j^T e_hat) * lam / (q_img * ||L_j||^2 + r_trans)
            v_lqg_c = v_lqr_c - k_bias * b_hat[col] - assist_body_mps   (in camera frame)
        The Direct Lyapunov CLF then enforces negative-definiteness of the composite Lyapunov
        function V_j = 0.35 * 0.5 * q_img * ||e||^2 + 0.5 * w_lat * d_j^2 along camera axis col
        while ensuring strict metric descent d_j * u_c >= 0 and non-singular gradient a_eff.
        Returns (v_body_mps, V_j, Vdot_j, projected).
        """
        if not (np.all(np.isfinite(L_ctrl)) and np.all(np.isfinite(e_seq)) and np.isfinite(d_err_mm)):
            return 0.0, 0.0, 0.0, False
        Lj = L_ctrl[:, col]
        nrm_q = self.q_img * float(Lj @ Lj)
        denom_lqr = nrm_q + max(1e-6, self.r_trans)
        grad_e_j = float(Lj @ e_seq) * self.q_img
        v_lqr_c = 0.0 if denom_lqr < 1e-12 else float(-(grad_e_j * lam) / denom_lqr)
        d_m = float(d_err_mm) / 1000.0
        # Sign-consistency guard: when perspective tilt causes L_j^T e to oppose metric tvec d_m,
        # drop the opposing image-gradient term so a_eff never cancels to zero or reverses sign.
        if grad_e_j * d_m > 0.0:
            v_lqr_c = 0.0
            g_eff = 0.0
        else:
            g_eff = 0.35 * grad_e_j

        b_comp = (
            -self.k_bias * float(b_hat[col])
            if (self.control_law == "LQG" and b_hat is not None and np.isfinite(b_hat[col]))
            else 0.0
        )
        # Body velocity is -v_cam, so assist in camera frame is -assist_body_mps
        u_lqg_c = v_lqr_c + b_comp - assist_body_mps

        z_safe = float(z_now_m) if (np.isfinite(z_now_m) and z_now_m > 0.04) else 0.04
        w_lat = 2.0 * self.q_img / (z_safe ** 2)
        V_j = 0.35 * 0.5 * self.q_img * float(e_seq @ e_seq) + 0.5 * w_lat * (d_m ** 2)
        a_eff = g_eff - w_lat * d_m

        if not self.lyapunov_clf:
            v_body = float(np.clip(-u_lqg_c, -self.max_v, self.max_v))
            return v_body, V_j, float(a_eff * (-v_body)), False

        u_out_c = u_lqg_c
        projected = False
        if abs(a_eff) > 1e-12:
            beta_box = abs(a_eff) * self.max_v
            desc_nom = max(0.0, float(-a_eff * (v_lqr_c - assist_body_mps)))
            beta_req = min(
                0.75 * beta_box,
                max(0.35 * desc_nom, 0.25 * min(beta_box, self.clf_gamma * abs(a_eff) * min(self.max_v, abs(d_m) * 0.8))),
            )
            phi = float(a_eff * u_out_c) + beta_req
            wrong_way = abs(d_m) > 1e-6 and (u_out_c * d_m < 0.0 or (abs(d_err_mm) > align_deadband_mm and u_out_c * d_m <= 0.0))
            if phi > 0.0 or wrong_way:
                if phi > 0.0 and not wrong_way:
                    u_out_c = float(-beta_req / a_eff)
                else:
                    u_out_c = float(-np.sign(a_eff) * min(self.max_v, max(abs(assist_body_mps), abs(beta_req / a_eff))))
                projected = True

        u_out_c = float(np.clip(u_out_c, -self.max_v, self.max_v))
        return float(-u_out_c), V_j, float(a_eff * u_out_c), projected

    def _lyapunov_supervise_coupled(
        self,
        L_ctrl: np.ndarray,
        e_hat: np.ndarray,
        v_lqr: np.ndarray,
        u_lqg: np.ndarray,
        dx_mm: float,
        dy_mm: float,
        z_now_m: float,
        yaw_now: float,
        pitch_now: float,
        roll_now: float,
        yaw_ok: bool,
        pitch_ok: bool,
        roll_ok: bool,
        v_fwd_lim_mps: float,
    ) -> Tuple[np.ndarray, float, float, bool]:
        """
        Two-subspace Direct Lyapunov CLF-QP supervisor over coupled 6-DOF LQG.
        Preserves LQG intact whenever phi <= 0; applies closed-form minimum-deviation KKT
        projection in the LQR R_twist metric when EKF bias, depth mismatch, or L_s tilt
        near-singularity would otherwise violate V_dot < 0 in either translation or attitude.
        """
        if not (np.all(np.isfinite(L_ctrl)) and np.all(np.isfinite(e_hat)) and np.all(np.isfinite(u_lqg))):
            return np.zeros(6, dtype=np.float64), 0.0, 0.0, False

        dx_m = float(dx_mm) / 1000.0 if np.isfinite(dx_mm) else 0.0
        dy_m = float(dy_mm) / 1000.0 if np.isfinite(dy_mm) else 0.0
        z_safe = float(z_now_m) if (np.isfinite(z_now_m) and z_now_m > 0.04) else self.standoff_depth
        z_err = max(0.0, z_safe - self.standoff_depth)
        w_lat = 2.0 * self.q_img / (max(z_safe, 0.04) ** 2)
        w_z = 0.6 * w_lat
        w_att = 2.0 * self.q_img

        grad_Ve = L_ctrl.T @ (self.q_img * e_hat)
        d_vec = np.array([dx_m, dy_m, z_err], dtype=np.float64)
        w_vec = np.array([w_lat, w_lat, w_z], dtype=np.float64)
        # Componentwise sign-consistency guard prevents image-gradient vs metric cancellation
        # singularities (a_tr -> 0) and L_s depth-column sign reversal near mate.
        g_tr = np.where(grad_Ve[:3] * d_vec > 0.0, 0.0, 0.35 * grad_Ve[:3])
        a_tr = g_tr - w_vec * d_vec

        pitch_act = float(pitch_now) if (pitch_ok and np.isfinite(pitch_now)) else 0.0
        yaw_act = float(yaw_now) if (yaw_ok and np.isfinite(yaw_now)) else 0.0
        roll_act = float(roll_now) if (roll_ok and np.isfinite(roll_now)) else 0.0
        # Strictly mask disabled/untrusted attitude axes (never leak ill-conditioned L_s tilt
        # modes grad_Ve[3:5] or CDPR-singular roll into a_rot when ok is False).
        a_rot = np.array([
            -w_att * pitch_act,
            -w_att * yaw_act,
            -w_att * roll_act,
        ], dtype=np.float64)

        V_tot = (
            0.35 * 0.5 * self.q_img * float(e_hat @ e_hat)
            + 0.5 * w_lat * (dx_m ** 2 + dy_m ** 2)
            + 0.5 * w_z * (z_err ** 2)
            + 0.5 * w_att * (pitch_act ** 2 + yaw_act ** 2 + roll_act ** 2)
        )

        if not self.lyapunov_clf:
            v_dot = float(a_tr @ u_lqg[:3] + a_rot @ u_lqg[3:])
            return u_lqg.copy(), V_tot, v_dot, False

        m_tr = np.array([
            1.0 / max(1e-6, self.r_trans),
            1.0 / max(1e-6, self.r_trans),
            1.0 / max(1e-6, self.r_depth),
        ], dtype=np.float64)
        m_rot = np.array([
            1.0 / max(1e-6, self.r_tilt),
            1.0 / max(1e-6, self.r_tilt),
            1.0 / max(1e-6, self.r_yaw),
        ], dtype=np.float64)
        u_out = u_lqg.copy()
        projected = False

        # 1a. Lateral (X_c, Y_c) Direct Lyapunov CLF over LQG (decoupled from axial Z so
        #     forward progress can never subsidize lateral divergence).
        u_tr = u_out[:3].copy()
        a_lat = a_tr[:2]
        m_lat = m_tr[:2]
        u_lat = u_tr[:2].copy()
        norm_lat = float(np.sum((a_lat ** 2) * m_lat))
        box_lat = float(np.sum(np.abs(a_lat)) * self.max_v)
        lat_err = math.hypot(dx_m, dy_m)
        if norm_lat > 1e-12 and box_lat > 1e-12 and lat_err > 1e-4:
            desc_lqr_lat = max(0.0, float(-(a_lat @ v_lqr[:2])))
            beta_sontag_lat = self.clf_gamma * math.sqrt(norm_lat) * min(self.max_v, 0.8 * lat_err)
            beta_req_lat = min(0.75 * box_lat, max(0.45 * desc_lqr_lat, 0.50 * beta_sontag_lat))
            phi_lat = float(a_lat @ u_lat) + beta_req_lat
            if phi_lat > 0.0:
                u_lat = u_lat - (phi_lat / norm_lat) * (m_lat * a_lat)
                projected = True
            for idx_l, d_val in enumerate((dx_m, dy_m)):
                if abs(d_val) > 1e-4 and u_lat[idx_l] * d_val < 0.0 and abs(a_lat[idx_l]) > 1e-12:
                    u_lat[idx_l] = float(0.50 * self.clf_gamma * d_val)
                    projected = True
        u_tr[:2] = u_lat

        # 1b. Axial (Z_c) Direct Lyapunov CLF over LQG
        a_z = float(a_tr[2])
        if z_safe <= self.standoff_depth:
            u_tr[2] = min(0.0, float(u_tr[2]))
        else:
            if abs(a_z) > 1e-12 and z_err > 1e-4:
                v_z_req = min(v_fwd_lim_mps, max(0.25 * v_fwd_lim_mps, 0.35 * self.clf_gamma * z_err))
                if float(u_tr[2]) < v_z_req:
                    u_tr[2] = v_z_req
                    projected = True
            u_tr[2] = min(float(u_tr[2]), v_fwd_lim_mps)
        lin = float(np.linalg.norm(u_tr))
        if lin > self.max_v:
            u_tr *= self.max_v / lin
        u_out[:3] = u_tr

        # 2. Rotational Direct Lyapunov CLF over LQG (resolves L_s tilt ill-conditioning)
        u_rot = u_out[3:].copy()
        if not pitch_ok:
            u_rot[0] = 0.0
        if not yaw_ok:
            u_rot[1] = 0.0
        if not roll_ok:
            u_rot[2] = 0.0
        norm_rot = float(np.sum((a_rot ** 2) * m_rot))
        box_rot = float(np.sum(np.abs(a_rot)) * self.max_yaw_rate)
        att_mag = math.sqrt(pitch_act ** 2 + yaw_act ** 2 + roll_act ** 2)
        if norm_rot > 1e-12 and box_rot > 1e-12 and att_mag > np.radians(0.4):
            beta_req_rot = min(0.70 * box_rot, 0.55 * w_att * att_mag * min(self.max_yaw_rate, self.yaw_gain * att_mag))
            phi_rot = float(a_rot @ u_rot) + beta_req_rot
            if phi_rot > 0.0:
                u_rot = u_rot - (phi_rot / norm_rot) * (m_rot * a_rot)
                projected = True
            ang = float(np.linalg.norm(u_rot))
            if ang > self.max_yaw_rate:
                u_rot *= self.max_yaw_rate / ang
        u_out[3:] = u_rot

        v_dot = float(a_tr @ u_out[:3] + a_rot @ u_out[3:])
        return u_out, V_tot, v_dot, projected

    def reset_attitude_budget(self):
        """Re-arm attitude alignment budget cleanly without discarding warmed visual filters."""
        self._att_blocked.clear()
        self._att_settled.clear()
        self._att_attempts.clear()
        self._att_phase_t = 0.0
        self._att_phase_err0 = 0.0
        self._att_phase_t_ax.clear()
        self._att_err0_ax.clear()
        self._att_left_t.clear()
        self._att_block_timer = 0.0
        self._terminal_att = False
        self._align_latch = ""
        self._in_forward_approach = False

    def compute_control_step(self,
                             detection: Dict[str, Any],
                             current_time: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Execute one control cycle of the IBVS guidance loop with FOV-constrained
        blending and the Extended-State-Observer based (disturbance-rejecting) IBVS law.

        Returns:
            twist: [vx, vy, vz (m/s), wx, wy, wz (deg/s)]
            debug_info: Dictionary containing tracking status, weights, and errors
        """
        dt = current_time - self.prev_time if self.prev_time is not None else 0.02
        dt = max(0.001, min(0.1, dt))
        self.prev_time = current_time

        # Extract metric distance vector in mm: camera frame [Right (+X), Down (+Y), Forward (+Z)]
        c_rho = detection.get('tvec')
        z_raw_in = float(detection.get('standoff_z', self.standoff_depth))
        z_est = z_raw_in if np.isfinite(z_raw_in) else self.standoff_depth
        if c_rho is not None:
            c_rho_arr = np.asarray(c_rho, dtype=np.float64).reshape(-1)
            dist_x_mm = float(c_rho_arr[0] * 1000.0) if (len(c_rho_arr) > 0 and np.isfinite(c_rho_arr[0])) else 0.0
            dist_y_mm = float(c_rho_arr[1] * 1000.0) if (len(c_rho_arr) > 1 and np.isfinite(c_rho_arr[1])) else 0.0
            dist_z_mm = float(c_rho_arr[2] * 1000.0) if (len(c_rho_arr) > 2 and np.isfinite(c_rho_arr[2])) else float(z_est * 1000.0)
        else:
            dx_in = float(detection.get('dist_x_mm', float(detection.get('delta_x', 0.0)) * 1000.0))
            dy_in = float(detection.get('dist_y_mm', float(detection.get('delta_y', 0.0)) * 1000.0))
            dz_in = float(detection.get('dist_z_mm', float(z_est * 1000.0)))
            dist_x_mm = dx_in if np.isfinite(dx_in) else 0.0
            dist_y_mm = dy_in if np.isfinite(dy_in) else 0.0
            dist_z_mm = dz_in if np.isfinite(dz_in) else float(z_est * 1000.0)
        # Camera optical axis vs EE port axis mounting offset (measured once at hard mate)
        dist_x_mm -= self.port_offset_mm[0]
        dist_y_mm -= self.port_offset_mm[1]
        dist_3d_mm = float(np.sqrt(dist_x_mm ** 2 + dist_y_mm ** 2 + dist_z_mm ** 2))
        dist_vec_mm = np.array([dist_x_mm, dist_y_mm, dist_z_mm], dtype=np.float64)

        standoff_delta_m = z_est - self.standoff_depth
        standoff_in_tol = abs(standoff_delta_m) <= self.standoff_tolerance_m

        # Handle HOLD_POSE after docking: keep vehicle still, retain full docked telemetry
        if self.current_mode == "HOLD_POSE":
            self.last_wrench = np.zeros(6)
            self.last_twist = np.zeros(6)
            self._v_cam_cmd = np.zeros(6)
            self._v_cam_est = np.zeros(6)
            self._prev_v_body = np.zeros(3)
            self._prev_w_body = np.zeros(3)
            self._acc_body = np.zeros(6)
            z_hold = (z_est if detection.get('detected') else self.standoff_depth) * 1000.0
            return self.last_twist, {
                'mode': self.current_mode,
                'track_scale': 'DOCKED_HOLD' if self.is_docked else 'MANUAL_HOLD',
                'guidance_phase': 'DOCKED_HOLD' if self.is_docked else 'HOLD_POSE',
                'docked': self.is_docked,
                'standoff_z_mm': z_hold,
                'standoff_target_mm': self.standoff_depth * 1000.0,
                'standoff_tolerance_mm': self.standoff_tolerance_m * 1000.0,
                'standoff_delta_mm': (z_hold - self.standoff_depth * 1000.0),
                'standoff_in_tolerance': standoff_in_tol,
                'dist_x_mm': dist_x_mm if detection.get('detected') else 0.0,
                'dist_y_mm': dist_y_mm if detection.get('detected') else 0.0,
                'dist_z_mm': dist_z_mm if detection.get('detected') else z_hold,
                'dist_3d_mm': dist_3d_mm if detection.get('detected') else z_hold,
                'dist_vec_mm': dist_vec_mm if detection.get('detected') else np.array([0.0, 0.0, z_hold]),
                'distance_vector_mm': dist_vec_mm if detection.get('detected') else np.array([0.0, 0.0, z_hold]),
                'tracking_error_px': 0.0,
                'target_detected': detection.get('detected', True),
                'w_blend': 0.0,
                'phi_fov': detection.get('phi_fov', 1.0),
                'fov_truncated': detection.get('fov_truncated', False),
                'wrench_Fu': np.zeros(6),
                'integrated_pose': self.integrated_pose.copy(),
            }

        if (self.current_mode != "IBVS_ACTIVE"
                or not detection.get('detected', False)
                or z_est > 0.350
                or z_est < 0.025):
            self.last_wrench = np.zeros(6)
            self.last_twist = np.zeros(6)
            self._v_cam_cmd = np.zeros(6)
            self._prev_v_body = np.zeros(3)
            self._prev_w_body = np.zeros(3)
            if self.current_mode not in ["HOLD_POSE"]:
                self._reset_observers()
                self.is_docked = False
            return self.last_twist, {
                'mode': self.current_mode,
                'guidance_phase': 'TARGET_NOT_IN_FOV' if self.current_mode == "IBVS_ACTIVE" else self.current_mode,
                'tracking_error_px': 0.0,
                'target_detected': detection.get('detected', False),
                'w_blend': 0.0,
                'phi_fov': detection.get('phi_fov', 1.0),
                'docked': self.is_docked,
                'standoff_z_mm': float(z_est * 1000.0) if detection.get('detected') else 0.0,
                'standoff_target_mm': self.standoff_depth * 1000.0,
                'standoff_tolerance_mm': self.standoff_tolerance_m * 1000.0,
                'standoff_delta_mm': standoff_delta_m * 1000.0,
                'standoff_in_tolerance': standoff_in_tol,
                'dist_x_mm': dist_x_mm if detection.get('detected') else 0.0,
                'dist_y_mm': dist_y_mm if detection.get('detected') else 0.0,
                'dist_z_mm': dist_z_mm if detection.get('detected') else 0.0,
                'dist_3d_mm': dist_3d_mm if detection.get('detected') else 0.0,
                'dist_vec_mm': dist_vec_mm if detection.get('detected') else np.zeros(3),
                'distance_vector_mm': dist_vec_mm if detection.get('detected') else np.zeros(3),
                'controller': f"{self.control_law}-IBVS",
                'estimated_bias': np.zeros(6),
                'bias_trans_norm_mmps': 0.0,
                'bias_rot_norm_degps': 0.0,
                'ekf_innovation': 0.0
            }

        # Extract detection state
        has_outer = detection.get('outer_detected', False)
        has_inner = detection.get('inner_detected', False)
        s_norm_out = detection.get('features_norm_out')
        s_norm_in = detection.get('features_norm_in')
        depth_out = detection.get('features_depth_out')
        depth_in = detection.get('features_depth_in')
        z_est = float(detection.get('standoff_z', self.standoff_depth))
        phi_fov = float(detection.get('phi_fov', 1.0))
        fov_truncated = (phi_fov <= 0.0)

        # Fallback to single primary features if hierarchical components not explicitly split
        if s_norm_out is None and s_norm_in is None:
            prim_norm = detection.get('features_norm')
            if prim_norm is None and detection.get('features_2d') is not None:
                prim_norm = np.zeros_like(detection['features_2d'])
                prim_norm[:, 0] = (detection['features_2d'][:, 0] - self.cx) / self.fx
                prim_norm[:, 1] = (detection['features_2d'][:, 1] - self.cy) / self.fy
            s_norm_out = prim_norm
            depth_out = detection.get('features_depth', np.array([z_est] * 4))
            has_outer = True

        # Determine Tracking Mode and Blending Weight w(Z)
        # Rules:
        # 1. If Z > Z_max, compute L_s,out only
        # 2. If Z_min <= Z <= Z_max, track both sets, evaluate w(Z), construct stacked e and L_s
        # 3. If Z < Z_min or outer features breach Phi <= 0, switch fully to s_in
        track_scale = "OUTER_ONLY"
        w_blend = 1.0

        if (z_est < self.z_min or fov_truncated or not has_outer) and has_inner:
            track_scale = "INNER_ONLY"
            w_blend = 0.0
        elif (self.z_min <= z_est <= self.z_max) and has_outer and has_inner and not fov_truncated:
            track_scale = "BLENDED"
            w_blend = self.compute_blending_weight(z_est)
        elif has_outer and not fov_truncated:
            track_scale = "OUTER_ONLY"
            w_blend = 1.0
        elif has_inner:
            track_scale = "INNER_ONLY"
            w_blend = 0.0
        else:
            track_scale = "OUTER_ONLY"
            w_blend = 1.0

        # Construct Composite Error e and Interaction Matrix L_s
        if track_scale == "BLENDED":
            e_out = (s_norm_out - self.desired_features_norm_out).flatten() if s_norm_out is not None else np.zeros(8)
            e_in = (s_norm_in - self.desired_features_norm_in).flatten() if s_norm_in is not None else np.zeros(8)
            e_composite = np.concatenate([w_blend * e_out, (1.0 - w_blend) * e_in])
            L_s_out = self.compute_interaction_matrix(s_norm_out if s_norm_out is not None else np.zeros((4, 2)),
                                                      depth_out if depth_out is not None else z_est)
            L_s_in = self.compute_interaction_matrix(s_norm_in if s_norm_in is not None else np.zeros((4, 2)),
                                                     depth_in if depth_in is not None else z_est)
            L_s = np.vstack([w_blend * L_s_out, (1.0 - w_blend) * L_s_in])
        elif track_scale == "INNER_ONLY":
            if s_norm_in is not None:
                e_in = (s_norm_in - self.desired_features_norm_in).flatten()
                L_s = self.compute_interaction_matrix(s_norm_in, depth_in if depth_in is not None else z_est)
            else:
                e_in = np.zeros(8)
                L_s = np.zeros((8, 6))
            e_composite = e_in
        else:
            if s_norm_out is not None:
                e_out = (s_norm_out - self.desired_features_norm_out).flatten()
                L_s = self.compute_interaction_matrix(s_norm_out, depth_out if depth_out is not None else z_est)
            else:
                e_out = np.zeros(8)
                L_s = np.zeros((8, 6))
            e_composite = e_out

        # ------------------------------------------------------------------
        # OBSERVER-BASED CONTROL LAW (Extended State Observer + DOB-IBVS)
        # ------------------------------------------------------------------
        # 1. Propagate the realised-twist estimate through the CDPR lag model.
        #    When the host reports workspace_limited, it is holding/recovering its own envelope
        #    rather than executing the FCC's twist: zero realised FCC twist so EKF/ESO do not
        #    wind up phantom velocity bias and Smith prediction does not hallucinate coasting.
        if self.host_workspace_limited:
            self._v_cam_est = np.zeros(6)
            v_cam_applied = np.zeros(6)
        elif self.actuator_tau_s > 1e-4:
            alpha = dt / (self.actuator_tau_s + dt)
            v_est_prev = self._v_cam_est.copy()
            self._v_cam_est = self._v_cam_est + alpha * (self._v_cam_cmd - self._v_cam_est)
            v_cam_applied = 0.5 * (v_est_prev + self._v_cam_est)
        else:
            self._v_cam_est = self._v_cam_cmd.copy()
            v_cam_applied = self._v_cam_cmd.copy()

        # 1b. Latency bookkeeping. The measurement describes the scene at the exposure
        #     instant t_meas (frame timestamp minus camera latency), while the command computed
        #     now acts only after the link dead time. Keep a short history of the realised
        #     twist so the motion inside that window can be integrated (Smith predictor).
        self._v_hist.append((current_time, self._v_cam_est.copy()))
        while len(self._v_hist) > 2 and self._v_hist[1][0] < current_time - 1.0:
            self._v_hist.pop(0)
        frame_ts = detection.get('frame_ts')
        t_meas = (float(frame_ts) if frame_ts is not None else current_time) - self.camera_latency_s
        t_meas = min(current_time, max(current_time - 0.5, t_meas))
        if self._last_meas_time is not None and t_meas <= self._last_meas_time:
            # Duplicate frame: nudge forward so the observers do not see dt <= 0 and reset
            t_meas = self._last_meas_time + 1e-3
        if self._last_meas_time is not None and t_meas - self._last_meas_time > 1e-3:
            v_cam_applied = (self._history_integral(self._last_meas_time, t_meas)
                             / (t_meas - self._last_meas_time))
        self._last_meas_time = t_meas
        # Realised displacement since exposure + dead-time look-ahead (camera frame, m / rad)
        disp_pred = (self._history_integral(t_meas, current_time)
                     + self._v_cam_est * self.link_latency_s)
        # Displacement still to come if the command were zeroed now (dead time + lag coast)
        disp_coast = self._v_cam_est * (self.link_latency_s + self.actuator_tau_s)

        # 2. Run both observers (EKF and ESO) whenever their features are measured (keeps them warm
        #    for bump-less scale transitions); reset when their features vanish.
        e_hat_out = d_hat_out = L_out = None
        e_hat_in = d_hat_in = L_in = None
        e_hat_ekf_out = b_hat_ekf_out = None
        e_hat_ekf_in = b_hat_ekf_in = None

        if has_outer and s_norm_out is not None:
            e_meas_out = (np.asarray(s_norm_out) - self.desired_features_norm_out).flatten()
            L_out = self.compute_interaction_matrix(s_norm_out, depth_out if depth_out is not None else z_est)
            e_hat_ekf_out, b_hat_ekf_out = self.ekf_out.step(
                e_meas_out, L_out, v_cam_applied, t_meas, self.observer_timeout_s,
                pts_norm=s_norm_out, depth=z_est
            )
            e_hat_out, d_hat_out = self.eso_out.update(e_meas_out, L_out, v_cam_applied,
                                                       t_meas, self.observer_timeout_s)
        else:
            self.ekf_out.reset()
            self.eso_out.reset()

        if has_inner and s_norm_in is not None:
            e_meas_in = (np.asarray(s_norm_in) - self.desired_features_norm_in).flatten()
            L_in = self.compute_interaction_matrix(s_norm_in, depth_in if depth_in is not None else z_est)
            e_hat_ekf_in, b_hat_ekf_in = self.ekf_in.step(
                e_meas_in, L_in, v_cam_applied, t_meas, self.observer_timeout_s,
                pts_norm=s_norm_in, depth=z_est
            )
            e_hat_in, d_hat_in = self.eso_in.update(e_meas_in, L_in, v_cam_applied,
                                                    t_meas, self.observer_timeout_s)
        else:
            self.ekf_in.reset()
            self.eso_in.reset()

        # 3. Assemble the (blended) estimated error, disturbance and interaction matrix
        #    Every estimate is forward-propagated from the exposure instant to the instant the
        #    new command takes effect: e_pred = e_hat + L_s * disp_pred (Smith predictor path).
        #    Without this the loop acts on a ~50-60 ms old image and keeps commanding motion
        #    that has in fact already happened, which is the main source of overshoot.
        if track_scale == "BLENDED" and e_hat_out is not None and e_hat_in is not None:
            e_hat = np.concatenate([w_blend * (e_hat_out + L_out @ disp_pred),
                                    (1.0 - w_blend) * (e_hat_in + L_in @ disp_pred)])
            d_hat = np.concatenate([w_blend * d_hat_out, (1.0 - w_blend) * d_hat_in])
            e_hat_ekf = np.concatenate([w_blend * self.ekf_out.predict_ahead(L_out, disp_pred),
                                        (1.0 - w_blend) * self.ekf_in.predict_ahead(L_in, disp_pred)])
            b_hat_ekf = w_blend * b_hat_ekf_out + (1.0 - w_blend) * b_hat_ekf_in
            L_ctrl = np.vstack([w_blend * L_out, (1.0 - w_blend) * L_in])
            innov = max(self.eso_out.last_innovation, self.eso_in.last_innovation)
            ekf_innov = max(self.ekf_out.last_innovation, self.ekf_in.last_innovation)
        elif track_scale == "INNER_ONLY" and e_hat_in is not None:
            e_hat, d_hat, L_ctrl = e_hat_in + L_in @ disp_pred, d_hat_in, L_in
            e_hat_ekf, b_hat_ekf = self.ekf_in.predict_ahead(L_in, disp_pred), b_hat_ekf_in
            innov = self.eso_in.last_innovation
            ekf_innov = self.ekf_in.last_innovation
        elif e_hat_out is not None:
            e_hat, d_hat, L_ctrl = e_hat_out + L_out @ disp_pred, d_hat_out, L_out
            e_hat_ekf, b_hat_ekf = self.ekf_out.predict_ahead(L_out, disp_pred), b_hat_ekf_out
            innov = self.eso_out.last_innovation
            ekf_innov = self.ekf_out.last_innovation
        else:
            # Fallback (should not happen): raw measurement, no disturbance estimate
            e_hat, d_hat, L_ctrl = e_composite, np.zeros_like(e_composite), L_s
            e_hat_ekf, b_hat_ekf = e_composite, np.zeros(6)
            innov = 0.0
            ekf_innov = 0.0
        e_composite_pred = e_composite + L_ctrl @ disp_pred

        # 4. Adaptive convergence gain lambda(|e|):
        #    lambda = (l0 - linf) * exp(-slope * |e|_inf / (l0 - linf)) + linf
        #    -> gentle when far (no saturation), firm near the goal (fast final convergence)
        e_inf = float(np.max(np.abs(e_hat))) if e_hat.size else 0.0
        lam_span = self.lambda_0 - self.lambda_inf
        if lam_span > 1e-6:
            lam = lam_span * float(np.exp(-self.lambda_slope * e_inf / lam_span)) + self.lambda_inf
        else:
            lam = self.lambda_0

        # Relative Orbital Dynamics term W (telemetry only - observer absorbs real drift)
        raw_tvec = detection.get('tvec')
        c_rho = (
            np.asarray(raw_tvec, dtype=np.float64).reshape(3)
            if raw_tvec is not None
            else np.array([0.0, 0.0, z_est], dtype=np.float64)
        )
        raw_c_lc = detection.get('C_Lc')
        C_Lc = np.asarray(raw_c_lc, dtype=np.float64) if raw_c_lc is not None else np.eye(3)
        W_hcw = self.compute_hcw_feedforward(c_rho=c_rho, C_Lc=C_Lc)
        self.last_w_hcw = W_hcw.copy()

        # Damped Least-Squares Pseudo-inverse of L_s:
        # L_s^+ = (L_s^T * L_s + mu^2 * I)^(-1) * L_s^T
        mu2 = max(1e-6, self.damping_factor ** 2)
        L_plus = np.linalg.solve(L_ctrl.T @ L_ctrl + mu2 * np.eye(6), L_ctrl.T)

        # 5. Execute Selected Control Law: LQG, LQR, PID, or ESO
        v_lqr_nom = None
        if self.control_law == "LQG":
            # Linear Quadratic Gaussian Visual Servoing:
            # 1. State estimate e_hat from 14-state Extended Kalman Filter
            # 2. Optimal LQR state feedback gain:
            #    H = L_ctrl^T * Q_img * L_ctrl + R_twist
            #    Analytically penalizes ill-conditioned tilt modes wx, wy (80.0)
            #    while maintaining agile lateral translation vx, vy (1.0).
            # 3. Feedforward cancellation of physical 6-DOF spatial velocity bias b_v:
            #    F_u = v_lqr - k_bias * b_v_hat
            dim_e = len(e_composite)
            Q_img = np.eye(dim_e, dtype=np.float64) * max(1e-6, self.q_img)
            R_twist = np.diag([
                max(1e-6, self.r_trans), max(1e-6, self.r_trans), max(1e-6, self.r_depth),
                max(1e-6, self.r_tilt), max(1e-6, self.r_tilt), max(1e-6, self.r_yaw),
            ])
            H_lqr = L_ctrl.T @ Q_img @ L_ctrl + R_twist
            v_lqr = -np.linalg.solve(H_lqr, L_ctrl.T @ Q_img @ (lam * e_hat_ekf))
            v_lqr_nom = v_lqr.copy()
            # Route bias cancellation through H_lqr so R_twist (r_tilt = 80) suppresses the
            # unobservable translation-tilt singular subspace of L_ctrl on b_hat_ekf as well.
            F_u = -np.linalg.solve(H_lqr, L_ctrl.T @ Q_img @ (lam * e_hat_ekf + self.k_bias * (L_ctrl @ b_hat_ekf)))
        elif self.control_law == "LQR":
            # Optimal Linear Quadratic Regulator on Image-Feature Error:
            # Quadratic cost index: J = 0.5 * sum ( e^T * Q_img * e + v_c^T * R_twist * v_c )
            # Analytically resolves ill-conditioning: heavily penalizes tilt modes wx, wy (80.0)
            # while keeping lateral translation vx, vy agile (1.0).
            dim_e = len(e_composite)
            Q_img = np.eye(dim_e, dtype=np.float64) * max(1e-6, self.q_img)
            R_twist = np.diag([
                max(1e-6, self.r_trans), max(1e-6, self.r_trans), max(1e-6, self.r_depth),
                max(1e-6, self.r_tilt), max(1e-6, self.r_tilt), max(1e-6, self.r_yaw),
            ])
            H = L_ctrl.T @ Q_img @ L_ctrl + R_twist
            F_u = -np.linalg.solve(H, L_ctrl.T @ Q_img @ (lam * e_composite_pred))
            v_lqr_nom = F_u.copy()
        elif self.control_law == "PID":
            # Classical Proportional-Integral-Derivative on Image Feature Error
            if self._prev_e is None or len(self._prev_e) != len(e_composite_pred):
                self._prev_e = e_composite_pred.copy()
                self._integral_e = np.zeros_like(e_composite_pred)
            self._integral_e = np.clip(self._integral_e + e_composite_pred * dt, -0.5, 0.5)
            de_dt = (e_composite_pred - self._prev_e) / dt
            self._prev_e = e_composite_pred.copy()
            pid_e = self.kp_img * e_composite_pred + self.ki_img * self._integral_e + self.kd_img * de_dt
            F_u = - L_plus @ (lam * pid_e)
            v_lqr_nom = F_u.copy()
        else: # "ESO" (Observer-based disturbance rejection)
            e_for_control = e_composite_pred if self.dob_gain <= 1e-4 else e_hat
            y_bracket = -lam * e_for_control - self.dob_gain * d_hat
            F_u = L_plus @ y_bracket
            v_lqr_nom = F_u.copy()

        self.last_wrench = F_u.copy()
        self.last_lambda = lam
        self.last_disturbance_norm = float(np.linalg.norm(d_hat))
        self.last_innovation = float(innov)
        self.last_bias = b_hat_ekf.copy()
        self.last_bias_trans_norm = float(np.linalg.norm(b_hat_ekf[:3]))
        self.last_bias_rot_norm = float(np.linalg.norm(b_hat_ekf[3:]))
        self.last_ekf_innovation = float(ekf_innov)

        # Camera Frame {C} to Platform Body Frame {B} Mapping
        # Standard testbed convention:
        # Camera Z (forward optical axis) -> Body +X (forward approach)
        # Camera X (right across image)   -> Body -Y (starboard / right)
        # Camera Y (down across image)    -> Body -Z (down)
        v_cam = F_u[:3]
        w_cam = F_u[3:]

        v_body = np.array([v_cam[2], -v_cam[0], -v_cam[1]])
        w_body = np.array([w_cam[2], -w_cam[0], -w_cam[1]])

        # Standoff tolerance and approach settling:
        # Camera Z (depth) maps to Body +X (forward approach).
        standoff_delta_m = z_est - self.standoff_depth
        standoff_in_tol = abs(standoff_delta_m) <= self.standoff_tolerance_m

        # Lateral centre-to-centre offset (camera optical axis vs ArUco centre).
        # Camera is at the centre of the EE port, ArUco at the centre of the target port,
        # so docking requires dist_x_mm ~ 0 and dist_y_mm ~ 0.
        dist_xy_mm = float(np.sqrt(dist_x_mm ** 2 + dist_y_mm ** 2))

        # Delay-compensated metric state. "now" = measurement propagated to the instant the
        # new command acts; "coast" = where the platform comes to rest if the command were
        # zeroed now (link dead time + first-order lag run-out). A camera translation +d
        # along X moves the marker by -d; a camera rotation +a about Y shifts it by -Z*a.
        z_now = z_est - disp_pred[2]
        z_coast = z_now - disp_coast[2]
        dx_now = dist_x_mm - 1000.0 * (disp_pred[0] + z_est * disp_pred[4])
        dy_now = dist_y_mm - 1000.0 * (disp_pred[1] - z_est * disp_pred[3])
        dx_coast = dx_now - 1000.0 * (disp_coast[0] + z_est * disp_coast[4])
        dy_coast = dy_now - 1000.0 * (disp_coast[1] - z_est * disp_coast[3])
        lat_now_mm = float(np.hypot(dx_now, dy_now))

        # Relative yaw from PnP. The image-feature error cannot resolve it: a 3 deg yaw with
        # the marker centred moves the 20 mm marker corners by < 1.6 px at 70 mm, so the
        # IBVS law commands ~0.01 deg/s and yaw is never corrected by L_s alone.
        yaw_meas, pitch_meas, roll_meas, yaw_sigma_deg = self._relative_attitude(detection, z_est)
        # Camera mount angular offsets: the PnP attitude is camera-axis vs target-port-axis, but the
        # faces are flush when the EE PORT axis is aligned. Subtract the reading taken at a verified
        # flush mate so a camera pitched / yawed in its mount does not leave a wedge gap.
        if yaw_meas is not None:
            yaw_meas -= np.radians(self.yaw_offset_deg)
        if pitch_meas is not None:
            pitch_meas -= np.radians(self.pitch_offset_deg)
        yaw_trusted = yaw_meas is not None and yaw_sigma_deg <= self.yaw_trust_sigma_deg
        if yaw_meas is not None:
            if self._yaw_rel_f is None:
                self._yaw_rel_f = yaw_meas
            else:
                self._yaw_rel_f += (dt / (self.yaw_filter_tau_s + dt)) * (yaw_meas - self._yaw_rel_f)
        yaw_now = (self._yaw_rel_f - disp_pred[4]) if self._yaw_rel_f is not None else 0.0
        yaw_now_deg = float(np.degrees(yaw_now))
        yaw_coast_deg = float(np.degrees(yaw_now - disp_coast[4]))

        # Relative pitch / roll from the same PnP rotation. A target tilted up/down (or the EE
        # drooping nose-up/down under cable tracking error at forward extension) makes one rim
        # touch first and leaves a wedge gap on the opposite side. Image features cannot resolve
        # it (same translation-tilt ambiguity as yaw), so it must come from R.
        #   camera rotation +a about X_c changes the measured pitch by +a,
        #   camera rotation +c about Z_c changes the measured roll by -c.
        a_lp = dt / (self.yaw_filter_tau_s + dt)
        if pitch_meas is not None:
            self._pitch_rel_f = pitch_meas if self._pitch_rel_f is None else self._pitch_rel_f + a_lp * (pitch_meas - self._pitch_rel_f)
        if roll_meas is not None:
            r_err = float(np.arctan2(np.sin(roll_meas - np.radians(self.roll_offset_deg)),
                                     np.cos(roll_meas - np.radians(self.roll_offset_deg))))
            self._roll_rel_f = r_err if self._roll_rel_f is None else self._roll_rel_f + a_lp * (r_err - self._roll_rel_f)
        pitch_now = (self._pitch_rel_f - disp_pred[3]) if self._pitch_rel_f is not None else 0.0
        pitch_now_deg = float(np.degrees(pitch_now))
        pitch_coast_deg = float(np.degrees(pitch_now - disp_coast[3]))
        roll_now = (self._roll_rel_f - disp_pred[5]) if self._roll_rel_f is not None else 0.0
        roll_now_deg = float(np.degrees(roll_now))
        roll_coast_deg = float(np.degrees(roll_now - disp_coast[5]))
        # Decision magnitude for opening / exit / flush: BOTH the fast estimate and a 1 s average must
        # exceed a threshold, so single-frame noise (+/-2 deg on the rig at 142 mm) never opens a phase
        # while a real rotation is still seen without the slow filter's lag.
        a_slow = dt / (self.att_decision_tau_s + dt)
        if yaw_meas is not None:
            self._yaw_slow = yaw_meas if self._yaw_slow is None else self._yaw_slow + a_slow * (yaw_meas - self._yaw_slow)
        if pitch_meas is not None:
            self._pitch_slow = pitch_meas if self._pitch_slow is None else self._pitch_slow + a_slow * (pitch_meas - self._pitch_slow)
        yaw_dec_deg = min(abs(yaw_now_deg), abs(float(np.degrees(self._yaw_slow - disp_pred[4])))) if self._yaw_slow is not None else 0.0
        pitch_dec_deg = min(abs(pitch_now_deg), abs(float(np.degrees(self._pitch_slow - disp_pred[3])))) if self._pitch_slow is not None else 0.0
        # Pitch has the same perspective lever arm as yaw; roll is well observable (corner rotation)
        pitch_trusted = self.align_pitch and pitch_meas is not None and yaw_sigma_deg <= self.yaw_trust_sigma_deg
        roll_trusted = self.align_roll and roll_meas is not None and z_est <= 0.160

        # Metric lateral centering assist (2.5D hybrid term).
        # At close range a small marker makes translation vs rotation nearly ambiguous for
        # pure IBVS, so the pseudo-inverse often 'centres' the image by tilting/yawing
        # instead of translating. Add an explicit translation term from tvec X/Y:
        #   camera X (right) -> body -Y,  camera Y (down) -> body -Z
        assist = np.zeros(2)
        if detection.get('detected', False) and self.lateral_assist_gain > 0.0:
            assist = np.array([
                -self.lateral_assist_gain * (dx_now / 1000.0),
                -self.lateral_assist_gain * (dy_now / 1000.0),
            ])
            a_norm = float(np.linalg.norm(assist))
            if a_norm > self.lateral_assist_max_mps:
                assist *= self.lateral_assist_max_mps / a_norm

        pose_stale = bool(detection.get('pose_stale', False))
        a_brake = 0.5 * self.max_lin_accel
        target = np.zeros(6)          # Body-frame target twist [v (m/s) x3, w (rad/s) x3]
        lateral_gate = 0.0
        v_forward_limit = self.forward_speed_profile(z_coast)

        # Hard-stop detection: inside the confirmation standoff ceiling (<= standoff + tol, e.g.
        # <= 90 mm), >= 0.95 s of active realised forward push that produces < 0.5 mm of camera Z
        # progress means the ports are physically mated (including when focal-length bias makes a
        # 65 mm hard mate read ~83-86 mm). Preserves accumulated stall state across brief
        # ALIGN_YAW / lateral handover pauses so corner jitter cannot reset the stall detector,
        # while requiring >= 0.95 s prevents false triggers during initial lag/filter ramp-up.
        self._z_f = z_est if self._z_f is None else self._z_f + (dt / (0.15 + dt)) * (z_est - self._z_f)
        z_mate_ceil_m = min(self.petal_contact_m, self.standoff_depth + self.standoff_tolerance_m)
        v_fwd_real = float(self._v_cam_est[2])
        # A workspace hold also stalls Z: never read that as a mate. A winch-stall hold INSIDE the
        # mate window is different: at contact the winches stop following because the EE cannot
        # move (19:18 run: 14 s at a reported 86-92 mm, lateral 1.3 mm, never confirmed because the
        # stall hold suppressed mate detection). There, forward is blocked by the host, so use
        # time without Z progress instead of realised push distance.
        cable_mate_window = (self.host_cable_hold and not self.host_workspace_limited
                             and (self._in_forward_approach or not self.sequential_1dof)
                             and self._z_f <= z_mate_ceil_m)
        host_holding = self.host_workspace_limited or (self.host_cable_hold and not cable_mate_window)
        if host_holding or self._prev_v_body[0] < -1e-4 or self._z_f > z_mate_ceil_m + 0.005:
            self._hard_stop = False
            self._fwd_anchor_z = None
            self._fwd_stalled_push_m = 0.0
            self._fwd_stall_time_s = 0.0
        elif self._hard_stop and (self._z_f - self._hard_stop_z > 0.0035):
            self._hard_stop = False
            self._fwd_anchor_z = self._z_f
            self._fwd_stalled_push_m = 0.0
            self._fwd_stall_time_s = 0.0

        if (not pose_stale and not self._hard_stop and self._prev_v_body[0] > 1e-5
                and (v_fwd_real > 1e-4 or cable_mate_window)
                and self._z_f <= z_mate_ceil_m and not host_holding):
            if self._fwd_anchor_z is None:
                self._fwd_anchor_z = self._z_f
                self._fwd_stalled_push_m = 0.0
                self._fwd_stall_time_s = 0.0
            if (self._fwd_anchor_z - self._z_f) >= 0.0005:
                prog_m = float(self._fwd_anchor_z - self._z_f)
                self._fwd_anchor_z = self._z_f
                self._fwd_stalled_push_m = max(0.0, self._fwd_stalled_push_m - prog_m)
                if self._fwd_stalled_push_m < 0.0005:
                    self._fwd_stall_time_s = 0.0
            else:
                self._fwd_stalled_push_m += v_fwd_real * dt
                self._fwd_stall_time_s += dt
                # Every mm of forward reference pushed past a stall loads the 10 N/mm cable springs
                # and pitches the EE about the contact. Require >= 2.8 mm of unmatched forward push
                # over >= 0.40 s (or >= 1.15 s with >= 1.5 mm) inside the tightened <= 80 mm mate
                # band so a brief winch lag at Z ~ 86.5 mm (11 mm physical gap) never falsely triggers
                # DOCKED before the ports actually touch.
                if (self._fwd_stalled_push_m >= 0.0028 and self._fwd_stall_time_s >= 0.40) or (
                        self._fwd_stall_time_s >= 1.15 and self._fwd_stalled_push_m >= 0.0015) or (
                        cable_mate_window and self._fwd_stall_time_s >= 1.15):
                    self._hard_stop = True
                    self._hard_stop_z = self._z_f
        if self._hard_stop:
            v_forward_limit = 0.0

        # Guidance Logic: Sequential 1-DOF Alignment vs Coupled 6-DOF
        ip = self.integrated_pose
        yaw_saturated = abs(float(ip[5])) >= self.max_yaw_deg - 0.08 and float(ip[5]) * (-yaw_now) > 0.0
        pitch_saturated = abs(float(ip[4])) >= self.max_tilt_deg - 0.08 and float(ip[4]) * (-pitch_now) > 0.0
        roll_saturated = abs(float(ip[3])) >= self.max_tilt_deg - 0.08 and float(ip[3]) * roll_now > 0.0
        yaw_ok = yaw_trusted and not yaw_saturated and "YAW" not in self._att_settled
        pitch_ok = pitch_trusted and not pitch_saturated and "PITCH" not in self._att_settled
        roll_ok = roll_trusted and not roll_saturated and "ROLL" not in self._att_settled
        self.last_lyap_v = 0.0
        self.last_lyap_vdot = 0.0
        self.last_lyap_projected = False

        if self.sequential_1dof and pose_stale:
            # Re-used dropout-bridge frame: hold stationary (target stays 0) without dropping
            # the attitude trust gate, flickering phases, or burning attitude budget.
            lateral_gate = 1.0 if self._in_forward_approach else 0.0
        elif self.sequential_1dof:
            # Column-restricted LQG + Direct Lyapunov 1-DOF visual servoing on EKF state & bias
            e_seq = e_hat_ekf if self.control_law == "LQG" else e_composite_pred

            # Attitude alignment (yaw / pitch / roll) on the PnP-measured relative attitude.
            # Petal-corridor flag with 3 mm hysteresis (enter <= 105 mm, leave > 108 mm). Without it,
            # PnP depth jitter at Z ~ 105 mm (log 2026-11-13 20:09) flipped the axis ordering every
            # few frames, and every flicker consumed an attitude attempt.
            enter_m = self.petal_contact_m + 0.002
            exit_m = self.petal_contact_m + 0.005
            self._in_petal_latch = z_now <= (exit_m if self._in_petal_latch else enter_m)
            in_petal = self._in_petal_latch
            if not in_petal and z_now > exit_m + 0.005:
                self._front_att_checked = False
            att_scale = 1.0

            # Host could not execute an attitude phase (wrench-infeasible pose): skip that axis
            # after 1 s instead of freezing every axis forever. Do NOT count while the host is
            # executing ENVELOPE_RECOVERY (e.g. recovering X from -100 mm) or holding on a winch.
            host_in_recovery = "ENVELOPE_RECOVERY" in str(getattr(self, "host_guidance_phase", ""))
            if (self.host_workspace_limited and not host_in_recovery and not self.host_cable_hold
                    and self._align_latch in ("YAW", "PITCH", "ROLL")):
                self._att_block_timer += dt
                if self._att_block_timer >= 1.0:
                    self._att_blocked.add(self._align_latch)
                    self._att_settled.add(self._align_latch)   # tried; accept and dock as-is
                    self._att_block_timer = 0.0
            else:
                self._att_block_timer = 0.0

            att_tol = self.yaw_tol_deg * att_scale
            att_hold = self.yaw_hold_deg * att_scale
            att_misaligned = in_petal and (
                (yaw_ok and yaw_dec_deg > att_hold)
                or (pitch_ok and pitch_dec_deg > att_hold)
                or (roll_ok and abs(roll_now_deg) > 1.5 * self.roll_tol_deg)
            )
            front_att_needed = in_petal and (
                (yaw_ok and abs(yaw_coast_deg) > att_tol and yaw_dec_deg > att_tol)
                or (pitch_ok and abs(pitch_coast_deg) > att_tol and pitch_dec_deg > att_tol)
                or (roll_ok and abs(roll_coast_deg) > self.roll_tol_deg)
            )
            eff_align_done_mm = (
                min(self.align_reopen_mm - 0.3, self.align_done_mm + 0.3)
                if z_now <= self.petal_contact_m + 0.005
                else self.align_done_mm
            )

            # Forward-approach exit (hysteresis). All checks use the delay-compensated state.
            if self._in_forward_approach:
                terminal = z_now <= self.standoff_depth + 0.003 or self._hard_stop
                if in_petal and not self._front_att_checked:
                    self._front_att_checked = True
                    if front_att_needed:
                        # Reached the front pre-docking window (Z <= 105 mm): pause forward advance
                        # so Y/Z and then YAW/PITCH/ROLL are aligned after moving in front.
                        self._in_forward_approach = False
                if lat_now_mm > self.lateral_hold_mm:
                    self._in_forward_approach = False      # disturbance: freeze advance, re-align
                elif att_misaligned:
                    self._in_forward_approach = False      # tilted faces: freeze advance, re-align attitude
                elif terminal and lat_now_mm > self.lateral_tol_mm and not self.is_docked:
                    # Advance finished but not centred: re-align (forward is already zero)
                    # instead of sitting at the hard stop with every axis zeroed.
                    self._in_forward_approach = False
                elif terminal and not self.is_docked and (
                        (yaw_ok and yaw_dec_deg > self.att_dock_tol_deg)
                        or (pitch_ok and pitch_dec_deg > self.att_dock_tol_deg)):
                    # Rim-first contact (one side touching, wedge gap opposite): rotate flush
                    self._in_forward_approach = False
                    self._terminal_att = True

            # Lateral no-progress: sideways / vertical commanded for 1 s with < 0.5 mm change in the
            # measured offset INSIDE the petal engagement corridor (Z <= 108 mm) while the host is
            # actively tracking (not workspace-limited or cable-holding) means the collar is holding
            # the EE. Back out 10 mm to free the petals, then re-align. Never fire in free space.
            if (z_now <= self.petal_contact_m + 0.005
                    and not self.host_workspace_limited
                    and not self.host_cable_hold
                    and not host_in_recovery
                    and self._align_latch in ("Y", "Z")
                    and abs(self._prev_v_body[1 if self._align_latch == "Y" else 2]) > 0.002):
                d_meas = dx_now if self._align_latch == "Y" else dy_now
                if self._lat_np_ref is None or abs(d_meas - self._lat_np_ref) > 0.5:
                    self._lat_np_ref, self._lat_np_t = d_meas, 0.0
                else:
                    self._lat_np_t += dt
                    if self._lat_np_t >= 1.0:
                        self._backoff_until_z = z_now + 0.010
                        self._lat_np_ref, self._lat_np_t = None, 0.0
            else:
                self._lat_np_ref, self._lat_np_t = None, 0.0
            if self._backoff_until_z is not None and z_now >= self._backoff_until_z:
                self._backoff_until_z = None

            # Switched-Lyapunov hysteresis on petal-protection BACK_OFF (enter <= 103 mm when
            # lat > lateral_abort_mm, stay latched until Z >= 108 mm or lat <= lateral_hold + 2 mm)
            # so noise/compliance at Z ~ 103 mm never chatters BACK_OFF <-> ALIGN_SIDEWAYS.
            if self._backoff_latch:
                if z_now >= self.petal_contact_m + 0.005 or lat_now_mm <= self.lateral_hold_mm + 2.0:
                    self._backoff_latch = False
            elif (z_now <= self.petal_contact_m
                  and lat_now_mm > self.lateral_abort_mm
                  and self._align_latch not in ("YAW", "PITCH", "ROLL")):
                self._backoff_latch = True

            if self._backoff_until_z is not None:
                self._guidance_phase = "BACK_OFF_UNJAM"
                self._in_forward_approach = False
                self._align_latch = ""
                target[0] = -0.005
            elif self._backoff_latch:
                # Petal protection: back off if engaged while severely misaligned
                self._guidance_phase = "BACK_OFF"
                self._in_forward_approach = False
                self._align_latch = ""
                target[0] = -0.005
            else:
                if not self._in_forward_approach:
                    # Priority order with per-axis hysteresis: an axis opens above
                    # align_reopen_mm (< 5 mm) and closes at eff_align_done_mm (~2.2-2.5 mm),
                    # judged on the coast prediction so lag run-out does not overshoot.
                    latch = self._align_latch
                    # After a terminal "not flush" exit the attitude axes must open just below the
                    # dock tolerance; with the normal trigger (1.5 deg, 2.1 deg in the petals) a
                    # 1.0-1.5 deg tilt would neither align nor confirm and the loop would hunt.
                    att_trig = min(att_tol, 0.9 * self.att_dock_tol_deg) if self._terminal_att else att_tol
                    def lat_axis():
                        if abs(dx_coast) > self.align_reopen_mm or (latch == "Y" and abs(dx_coast) > eff_align_done_mm):
                            return "Y"
                        if abs(dy_coast) > self.align_reopen_mm or (latch == "Z" and abs(dy_coast) > eff_align_done_mm):
                            return "Z"
                        return ""

                    def att_axis():
                        # Defer YAW / PITCH / ROLL until the platform has moved in front into the
                        # pre-docking window (in_petal: Z <= 105 mm) and translational axes are set,
                        # because moving forward in +X on the CDPR hardware changes yaw along the way.
                        if not in_petal and not self._terminal_att:
                            return ""
                        # Opens only when both the coast prediction and the 1 s average exceed the
                        # tolerance; once open it runs until the coast prediction is inside done.
                        if yaw_ok and "YAW" not in self._att_settled and (
                                (abs(yaw_coast_deg) > att_trig and yaw_dec_deg > att_trig)
                                or (latch == "YAW" and abs(yaw_coast_deg) > self.yaw_done_deg)):
                            return "YAW"
                        if pitch_ok and "PITCH" not in self._att_settled and (
                                (abs(pitch_coast_deg) > att_trig and pitch_dec_deg > att_trig)
                                or (latch == "PITCH" and abs(pitch_coast_deg) > self.yaw_done_deg)):
                            return "PITCH"
                        if roll_ok and "ROLL" not in self._att_settled and (
                                abs(roll_coast_deg) > self.roll_tol_deg * att_scale
                                or (latch == "ROLL" and abs(roll_coast_deg) > self.roll_done_deg)):
                            return "ROLL"
                        return ""

                    # Always set translational axes (Y sideways, Z vertical, and far +X approach)
                    # BEFORE opening attitude (YAW, PITCH, ROLL). Once an attitude phase is already
                    # latched in the front window, let it finish reaching done_deg before re-centering
                    # the small camera-frame shift Z * tan(angle).
                    att_cand = att_axis()
                    if latch in ("YAW", "PITCH", "ROLL") and att_cand == latch:
                        axis = att_cand
                    else:
                        axis = lat_axis() or att_cand
                        if axis in ("YAW", "PITCH", "ROLL"):
                            self._front_att_checked = True

                    # Switched-Lyapunov Attitude Budget & Progress Guard:
                    # Requires positive attitude Lyapunov decay within 2.0 s (or sooner if an
                    # outward rotation pushes lateral > 12 mm without shrinking attitude error),
                    # preventing run-away tilt into the CDPR -8 deg pitch singularity wall.
                    att_err = {"YAW": abs(yaw_coast_deg), "PITCH": abs(pitch_coast_deg), "ROLL": abs(roll_coast_deg)}
                    if latch in att_err and axis != latch:
                        self._att_left_t[latch] = current_time

                    def _open_att(ax: str) -> bool:
                        # A re-opening within att_resume_grace_s of leaving resumes the SAME attempt
                        # (timer and start error kept): a few-frame ordering flicker is not a new try.
                        if (self._att_attempts.get(ax, 0) > 0
                                and current_time - self._att_left_t.get(ax, -1e9) <= self.att_resume_grace_s):
                            return True
                        if self._att_attempts.get(ax, 0) >= self.att_max_attempts:
                            return False
                        self._att_attempts[ax] = self._att_attempts.get(ax, 0) + 1
                        self._att_phase_t_ax[ax] = 0.0
                        self._att_err0_ax[ax] = att_err[ax]
                        return True

                    settle = ""
                    if axis in att_err:
                        if axis != latch or axis not in self._att_err0_ax:
                            if not _open_att(axis):
                                settle = axis                # every permitted attempt is used up
                        elif not host_in_recovery and not self.host_cable_hold:
                            self._att_phase_t_ax[axis] = self._att_phase_t_ax.get(axis, 0.0) + dt
                        if not settle:
                            t_ax = self._att_phase_t_ax.get(axis, 0.0)
                            err0 = self._att_err0_ax.get(axis, att_err[axis])
                            need = min(0.25 * err0, 1.0)
                            outward_stalled = (
                                self.lyapunov_clf and (not in_petal) and t_ax >= 1.5
                                and lat_now_mm > max(12.0, 2.4 * self.lateral_tol_mm)
                                and att_err[axis] > err0 - 0.5
                            )
                            if t_ax >= self.att_max_time_s or (t_ax >= 2.0 and att_err[axis] > err0 - need) or outward_stalled:
                                settle = axis
                    if settle:
                        self._att_settled.add(settle)
                        print(f"[IBVS] {settle} accepted as-is ({att_err[settle]:.1f} deg, "
                              f"{self._att_attempts.get(settle, 0)} attempt(s)): continuing on X, Y, Z")
                        axis = lat_axis() or att_axis()
                        if axis in att_err and not _open_att(axis):
                            self._att_settled.add(axis)
                            axis = lat_axis()
                    if axis in att_err:
                        self._att_phase_t = self._att_phase_t_ax.get(axis, 0.0)
                        self._att_phase_err0 = self._att_err0_ax.get(axis, 0.0)
                    self._align_latch = axis
                    if not axis:
                        self._in_forward_approach = True
                        self._terminal_att = False

                if self._in_forward_approach:
                    # 4. Forward docking advance along the optical axis (Body +X) on the metric
                    #    PnP standoff, governed by the smooth Lyapunov-braking approach profile.
                    self._guidance_phase = "FORWARD_DOCK"
                    lateral_gate = 1.0
                    z_err_fwd = max(0.0, z_now - self.standoff_depth)
                    w_z_fwd = self.q_img / (max(z_now, 0.04) ** 2)
                    self.last_lyap_v = 0.5 * w_z_fwd * (z_err_fwd ** 2)
                    if z_now > self.standoff_depth:
                        v_fwd = max(v_forward_limit, 0.0 if self._hard_stop else
                                    min(self.v_creep_mps, self.forward_speed_profile(z_now)))
                        target[0] = v_fwd
                        self.last_lyap_vdot = -w_z_fwd * z_err_fwd * v_fwd
                elif self._align_latch == "Y":
                    # 1. Sideways: 1-DOF LQG + Direct Lyapunov CLF on Body Y (Camera -X)
                    self._guidance_phase = "ALIGN_SIDEWAYS"
                    v_cmd, v_j, vdot_j, proj_j = self._lyapunov_supervise_1dof(
                        0, L_ctrl, e_seq, b_hat_ekf, dx_now, z_now, lam, assist[0], eff_align_done_mm
                    )
                    self.last_lyap_v, self.last_lyap_vdot, self.last_lyap_projected = v_j, vdot_j, proj_j
                    rem_m = max(0.0, abs(dx_coast) - 0.5 * eff_align_done_mm) / 1000.0
                    cap = min(self.max_v, float(np.sqrt(2.0 * a_brake * rem_m)))
                    target[1] = float(np.clip(v_cmd, -cap, cap))
                elif self._align_latch == "Z":
                    # 2. Vertical: 1-DOF LQG + Direct Lyapunov CLF on Body Z (Camera -Y)
                    self._guidance_phase = "ALIGN_VERTICAL"
                    v_cmd, v_j, vdot_j, proj_j = self._lyapunov_supervise_1dof(
                        1, L_ctrl, e_seq, b_hat_ekf, dy_now, z_now, lam, assist[1], eff_align_done_mm
                    )
                    self.last_lyap_v, self.last_lyap_vdot, self.last_lyap_projected = v_j, vdot_j, proj_j
                    rem_m = max(0.0, abs(dy_coast) - 0.5 * eff_align_done_mm) / 1000.0
                    cap = min(self.max_v, float(np.sqrt(2.0 * a_brake * rem_m)))
                    target[2] = float(np.clip(v_cmd, -cap, cap))
                elif self._align_latch == "YAW":
                    # 3. Yaw about Body Z on the measured relative yaw: w_body[2] = -w_cam[1]
                    self._guidance_phase = "ALIGN_YAW"
                    rem = max(0.0, np.radians(abs(yaw_coast_deg) - 0.5 * self.yaw_done_deg))
                    cap = min(self.max_yaw_rate, float(np.sqrt(self.max_ang_accel * rem)))
                    w_cmd = float(np.clip(-self.yaw_gain * yaw_now, -cap, cap))
                    target[5] = w_cmd
                    self.last_lyap_v = float(self.q_img * (yaw_now ** 2))
                    self.last_lyap_vdot = float(2.0 * self.q_img * yaw_now * w_cmd)
                elif self._align_latch == "PITCH":
                    # 3b. Pitch about Body Y on the measured relative pitch: w_body[1] = -w_cam[0],
                    #     and w_cam[0] = +gain * pitch drives the measured pitch to zero.
                    self._guidance_phase = "ALIGN_PITCH"
                    rem = max(0.0, np.radians(abs(pitch_coast_deg) - 0.5 * self.yaw_done_deg))
                    cap = min(self.max_yaw_rate, float(np.sqrt(self.max_ang_accel * rem)))
                    w_cmd = float(np.clip(-self.yaw_gain * pitch_now, -cap, cap))
                    target[4] = w_cmd
                    self.last_lyap_v = float(self.q_img * (pitch_now ** 2))
                    self.last_lyap_vdot = float(2.0 * self.q_img * pitch_now * w_cmd)
                elif self._align_latch == "ROLL":
                    # 3c. Roll about Body X (optical axis): w_body[0] = w_cam[2]. A camera rotation
                    #     +c about Z_c changes the measured roll by -c, so w_cam[2] = +gain * roll
                    #     drives it to zero. (The former -gain * roll diverged: 5 deg -> 15 deg.)
                    self._guidance_phase = "ALIGN_ROLL"
                    rem = max(0.0, np.radians(abs(roll_coast_deg) - 0.5 * self.roll_done_deg))
                    cap = min(self.max_yaw_rate, float(np.sqrt(self.max_ang_accel * rem)))
                    w_cmd = float(np.clip(self.yaw_gain * roll_now, -cap, cap))
                    target[3] = w_cmd
                    self.last_lyap_v = float(self.q_img * (roll_now ** 2))
                    self.last_lyap_vdot = float(-2.0 * self.q_img * roll_now * w_cmd)
        else:
            self._guidance_phase = "COUPLED_6DOF"
            lat_span = max(1e-3, self.lateral_abort_mm - self.lateral_tol_mm)
            lateral_gate = float(np.clip(1.0 - (lat_now_mm - self.lateral_tol_mm) / lat_span, 0.0, 1.0))
            # Even beyond 120 mm, taper forward advance when badly off-axis so shrinking Z
            # cannot push the target out of the camera FOV before lateral centering catches up.
            fov_gate = float(np.clip((22.0 - lat_now_mm) / 12.0, 0.0, 1.0))
            v_fwd_coupled = v_forward_limit * (lateral_gate if z_now <= 0.120 else fov_gate)

            # Bound attitude attempts in coupled 6-DOF mode so an unreachable target tilt (>7.2 deg
            # at the mate) is accepted after att_max_time_s (or 1 s of host workspace limit) and
            # never blocks att_flush confirmation. Only count when inside the front pre-docking
            # window (Z <= 105 mm, lat <= 10 mm) so far-range translational recovery from
            # [-107, -76, -30] never prematurely consumes the attitude budget.
            in_front_att_window = (z_now <= self.petal_contact_m + 0.002) and (lat_now_mm <= 10.0)
            host_in_recovery = "ENVELOPE_RECOVERY" in str(getattr(self, "host_guidance_phase", ""))
            for ax_name, ax_ok, ax_dec in (
                ("YAW", yaw_ok, yaw_dec_deg),
                ("PITCH", pitch_ok, pitch_dec_deg),
            ):
                if in_front_att_window and ax_ok and ax_dec > self.att_dock_tol_deg and not host_in_recovery and not self.host_cable_hold:
                    self._att_phase_t_ax[ax_name] = self._att_phase_t_ax.get(ax_name, 0.0) + dt
                    if self.host_workspace_limited:
                        self._att_block_timer += dt
                    t_spent = self._att_phase_t_ax[ax_name]
                    if t_spent >= self.att_max_time_s or self._att_block_timer >= 1.0:
                        self._att_settled.add(ax_name)
                elif ax_dec <= self.att_dock_tol_deg:
                    self._att_phase_t_ax[ax_name] = 0.0

            if self.lyapunov_clf and self.control_law in ("LQG", "LQR"):
                e_clf = e_hat_ekf if self.control_law == "LQG" else e_composite_pred
                v_lqr_cam = v_lqr_nom if v_lqr_nom is not None else F_u
                u_lqg_with_assist = F_u.copy()
                # assist is in body [vy, vz] -> camera [-vy, -vz] = [-assist[0], -assist[1]].
                # Scale vertical assist inside |dy_now| <= 12 mm so it does not double-count on top
                # of LQG F_u[1] and cause underdamped vertical hunting near dy = 0 (233702.csv).
                vert_assist_w = float(np.clip((abs(dy_now) - 2.0) / 10.0, 0.25, 1.0))
                u_lqg_with_assist[0] -= assist[0]
                u_lqg_with_assist[1] -= vert_assist_w * assist[1]
                # Prevent delayed EKF bias windup from pushing lateral camera velocities opposite
                # to the current metric offsets dx_now / dy_now near the centerline.
                if abs(dx_now) <= 15.0 and u_lqg_with_assist[0] * dx_now < 0.0:
                    u_lqg_with_assist[0] = float(0.85 * (dx_now / 1000.0))
                if abs(dy_now) <= 15.0 and u_lqg_with_assist[1] * dy_now < 0.0:
                    u_lqg_with_assist[1] = float(0.85 * (dy_now / 1000.0))
                # Inject PnP relative attitude terms directly into camera angular channels ONLY
                # once inside the front pre-docking window (Z <= 105 mm, lat <= 10 mm) after
                # translational axes are aligned, preventing far-range oblique dark-room lighting
                # shadows from driving pitch to -8..-10 deg or yaw to +6..+10 deg during approach.
                if in_front_att_window and pitch_ok and abs(dy_now) <= 6.0 and abs(pitch_coast_deg) > self.att_tol_deg:
                    rem_p = max(0.0, np.radians(abs(pitch_coast_deg) - 0.5 * self.yaw_done_deg))
                    cap_p = min(self.max_yaw_rate, float(np.sqrt(self.max_ang_accel * rem_p)))
                    u_lqg_with_assist[3] = float(np.clip(self.yaw_gain * pitch_now, -cap_p, cap_p))
                else:
                    u_lqg_with_assist[3] = 0.0
                if in_front_att_window and yaw_ok and abs(yaw_coast_deg) > self.yaw_done_deg:
                    rem_y = max(0.0, np.radians(abs(yaw_coast_deg) - 0.5 * self.yaw_done_deg))
                    cap_y = min(self.max_yaw_rate, float(np.sqrt(self.max_ang_accel * rem_y)))
                    u_lqg_with_assist[4] = float(np.clip(self.yaw_gain * yaw_now, -cap_y, cap_y))
                else:
                    u_lqg_with_assist[4] = 0.0
                if in_front_att_window and roll_ok and abs(roll_coast_deg) > self.roll_done_deg:
                    rem_r = max(0.0, np.radians(abs(roll_coast_deg) - 0.5 * self.roll_done_deg))
                    cap_r = min(self.max_yaw_rate, float(np.sqrt(self.max_ang_accel * rem_r)))
                    u_lqg_with_assist[5] = float(np.clip(self.yaw_gain * roll_now, -cap_r, cap_r))
                else:
                    u_lqg_with_assist[5] = 0.0
                eff_pitch_ok = bool(in_front_att_window and pitch_ok and abs(dy_now) <= 6.0)
                eff_yaw_ok = bool(in_front_att_window and yaw_ok)
                eff_roll_ok = bool(in_front_att_window and roll_ok)
                u_sup, lyap_v, lyap_vdot, lyap_proj = self._lyapunov_supervise_coupled(
                    L_ctrl=L_ctrl, e_hat=e_clf, v_lqr=v_lqr_cam, u_lqg=u_lqg_with_assist,
                    dx_mm=dx_now, dy_mm=dy_now, z_now_m=z_now,
                    yaw_now=yaw_now, pitch_now=pitch_now, roll_now=roll_now,
                    yaw_ok=eff_yaw_ok, pitch_ok=eff_pitch_ok, roll_ok=eff_roll_ok,
                    v_fwd_lim_mps=v_fwd_coupled,
                )
                # Coast-braking cap on lateral channels to prevent lag-induced overshoot.
                # Apply critically-damped proportional vertical envelope inside |dy_coast| <= 15 mm
                # (tau_z = 1 / 1.35 = 0.74 s > 2 * tau_winch) so vertical motion converges monotonically.
                cap_x = min(self.max_v, float(np.sqrt(2.0 * a_brake * (max(0.0, abs(dx_coast)) / 1000.0))))
                cap_y = min(self.max_v, float(np.sqrt(2.0 * a_brake * (max(0.0, abs(dy_coast)) / 1000.0))))
                if abs(dy_coast) <= 0.65 and z_now <= 0.095:
                    cap_y = 0.0
                elif abs(dy_coast) <= 15.0:
                    cap_y = min(cap_y, max(0.0006, 1.35 * (abs(dy_coast) / 1000.0)))
                u_sup[0] = float(np.clip(u_sup[0], -cap_x, cap_x))
                u_sup[1] = float(np.clip(u_sup[1], -cap_y, cap_y))
                self.last_lyap_v = lyap_v
                self.last_lyap_vdot = lyap_vdot
                self.last_lyap_projected = lyap_proj
                self.last_wrench = u_sup.copy()
                v_cam_s, w_cam_s = u_sup[:3], u_sup[3:]
                v_body = np.array([v_cam_s[2], -v_cam_s[0], -v_cam_s[1]])
                w_body = np.array([w_cam_s[2], -w_cam_s[0], -w_cam_s[1]])
            else:
                v_body[1] += assist[0]
                v_body[2] += assist[1]
                # Forward approach control along optical axis (Body +X): same terminal profile,
                # scaled by the lateral gate once inside the 140 mm approach corridor.
                if z_now <= self.standoff_depth:
                    v_body[0] = min(0.0, v_body[0])
                else:
                    gate = lateral_gate if z_now <= 0.140 else 1.0
                    v_body[0] = min(v_body[0], v_forward_limit * gate)

            if z_now <= self.petal_contact_m and lat_now_mm > self.lateral_abort_mm:
                v_body[0] = min(v_body[0], -0.004)
            target = np.concatenate([v_body, w_body])

        # Safety Clamping: Linear Velocity <= 35 mm/s, Angular Velocity <= 15 deg/s
        lin_speed = float(np.linalg.norm(target[:3]))
        if lin_speed > self.max_v:
            target[:3] *= self.max_v / lin_speed
        ang_speed = float(np.linalg.norm(target[3:]))
        if ang_speed > self.max_w:
            target[3:] *= self.max_w / ang_speed

        # Attitude clamps: never drive past the configured yaw / tilt limits
        current_yaw_deg = float(self.integrated_pose[5])
        if abs(current_yaw_deg) >= self.max_yaw_deg and current_yaw_deg * target[5] > 0.0:
            target[5] = 0.0
        for k in (3, 4):
            if abs(float(self.integrated_pose[k])) >= self.max_tilt_deg and float(self.integrated_pose[k]) * target[k] > 0.0:
                target[k] = 0.0

        # A bridged (re-used) pose carries no new information: bring the platform to rest
        if pose_stale:
            target[:] = 0.0

        # Jerk-limited S-curve per axis -> smooth CDPR cable tension changes.
        # Sequential mode hands over between axes: a newly selected axis is held at exactly
        # zero until every other axis has ramped down to rest, so at any instant only one DOF
        # carries a non-zero command and no axis is ever cut off abruptly.
        prev = np.concatenate([self._prev_v_body, self._prev_w_body])
        if self.sequential_1dof:
            active = target != 0.0
            if np.any(prev[~active] != 0.0):
                target[active] = 0.0
        out = np.zeros(6)
        for i in range(6):
            a_max = self.max_lin_accel if i < 3 else self.max_ang_accel
            j_max = self.max_lin_jerk if i < 3 else self.max_ang_jerk
            out[i], self._acc_body[i] = jerk_limited_step(prev[i], self._acc_body[i], target[i],
                                                          a_max, j_max, dt)
        v_body = out[:3]
        w_body = out[3:]

        # RMS Feature Tracking Error in pixel units for HUD
        rms_err_norm = float(np.sqrt(np.mean(e_composite ** 2)))
        rms_err_px = rms_err_norm * ((self.fx + self.fy) / 2.0)

        # Lateral offset in mm in camera coordinate frame (dist_xy_mm computed above)
        lateral_in_tol = (dist_xy_mm <= self.lateral_tol_mm)

        # Valid detection and depth sanity check (reject 0-depth or lost feature transients)
        valid_meas = bool(detection.get('detected', False)) and (0.030 <= z_est <= 0.150)

        # Docking Criteria for 65 +/- 25 mm tolerance band (40 mm to 90 mm):
        # 1. Z depth must be inside the [40 mm, 90 mm] band (standoff_in_tol)
        # 2. The forward advance must be COMPLETE: Z has reached the 65 mm mate plane, or the
        #    platform has stalled against the hard stop (mate reading high due to depth bias).
        #    Never confirm on "forward velocity < threshold", which is true for every slow
        #    approach speed inside the band and would declare DOCKED before the ports mate.
        # 3. Camera centre and ArUco centre coincide: lateral offset <= lateral_tol_mm (default 5 mm)
        # 4. Feature tracking error within tolerance (<= docking_err_threshold_px)
        z_settled = (z_est <= self.standoff_depth + 0.0005) or self._hard_stop or (
            str(getattr(self, "host_guidance_phase", "") or "").startswith("VERIFYING_DOCK") and standoff_in_tol
        )
        # 5. Faces flush: trusted relative yaw / pitch within att_dock_tol_deg (default = the attitude
        #    tolerance, so an attitude that is inside the tolerance and therefore never aligned can
        #    never block the dock). An axis accepted by the attitude budget is waived: it was
        #    rotated as far as the rig responds, and holding the dock for it only loops.
        att_flush = not (
            (yaw_trusted and not yaw_saturated and "YAW" not in self._att_settled and yaw_dec_deg > self.att_dock_tol_deg)
            or (pitch_trusted and not pitch_saturated and "PITCH" not in self._att_settled and pitch_dec_deg > self.att_dock_tol_deg)
        )
        in_docking_envelope = (
            valid_meas
            and standoff_in_tol
            and z_settled
            and lateral_in_tol
            and att_flush
            and (rms_err_px <= self.docking_err_threshold_px)
            and not pose_stale
        )

        # If target was out of view for >= 0.25 s before this frame, discard stale verification state
        if self._dock_verifying and self._dock_verify_last_t is not None and (current_time - self._dock_verify_last_t) >= 0.25:
            self._dock_verifying = False
            self._dock_verify_elapsed_s = 0.0
            self._dock_verify_anchor_z = None
            self._dock_verify_stale_s = 0.0
        self._dock_verify_last_t = current_time

        new_docked = False
        if not self.is_docked:
            if not self._dock_verifying:
                if in_docking_envelope:
                    self._docking_confirmed_frames = min(15, self._docking_confirmed_frames + 1)
                    if self._docking_confirmed_frames >= 3:
                        if self.dock_verify_time_s <= 0.05:
                            new_docked = True
                        else:
                            self._dock_verifying = True
                            self._dock_verify_elapsed_s = 0.0
                            self._dock_verify_anchor_z = z_est
                            self._dock_verify_stale_s = 0.0
                            print(
                                f"[IBVS] Mate measurement hit (Z={z_est*1000:.1f}mm, lat={dist_xy_mm:.1f}mm) "
                                f"-> Stopping & monitoring stationary for {self.dock_verify_time_s:.1f}s..."
                            )
                else:
                    self._docking_confirmed_frames = 0
            else:
                if pose_stale:
                    self._dock_verify_stale_s += dt
                    if self._dock_verify_stale_s >= 0.20:
                        self._dock_verifying = False
                        self._dock_verify_elapsed_s = 0.0
                        self._dock_verify_anchor_z = None
                        self._dock_verify_stale_s = 0.0
                        self._hard_stop = False
                        self._docking_confirmed_frames = 0
                else:
                    self._dock_verify_stale_s = 0.0
                    if self._dock_verify_anchor_z is None or z_est < self._dock_verify_anchor_z:
                        self._dock_verify_anchor_z = z_est
                    springback_m = z_est - self._dock_verify_anchor_z
                    z_mon_lo = self.standoff_depth - self.standoff_tolerance_m - 0.0015
                    z_mon_hi = self.standoff_depth + self.standoff_tolerance_m + 0.0010
                    still_ok = (
                        valid_meas
                        and (z_mon_lo <= z_est <= z_mon_hi)
                        and (springback_m <= 0.0025)
                        and (dist_xy_mm <= self.lateral_tol_mm + 0.5)
                        and att_flush
                        and (rms_err_px <= self.docking_err_threshold_px)
                    )
                    if still_ok:
                        self._dock_verify_elapsed_s += dt
                        if self._dock_verify_elapsed_s >= self.dock_verify_time_s:
                            if standoff_in_tol and lateral_in_tol:
                                new_docked = True
                                self._dock_verifying = False
                            else:
                                self._dock_verifying = False
                                self._dock_verify_elapsed_s = 0.0
                                self._dock_verify_anchor_z = None
                                self._hard_stop = False
                                self._docking_confirmed_frames = 0
                    else:
                        print(
                            f"[IBVS] Dock verification aborted at {self._dock_verify_elapsed_s:.2f}s/"
                            f"{self.dock_verify_time_s:.1f}s (Z={z_est*1000:.1f}mm, "
                            f"springback={springback_m*1000:+.1f}mm, lat={dist_xy_mm:.1f}mm) -> Resuming approach"
                        )
                        self._dock_verifying = False
                        self._dock_verify_elapsed_s = 0.0
                        self._dock_verify_anchor_z = None
                        self._hard_stop = False
                        self._fwd_anchor_z = None
                        self._fwd_stalled_push_m = 0.0
                        self._fwd_stall_time_s = 0.0
                        self._docking_confirmed_frames = 0

        if self._dock_verifying and not new_docked:
            # Stop moving completely while monitoring!
            v_body = np.zeros(3)
            w_body = np.zeros(3)
            self._acc_body = np.zeros(6)
            self._guidance_phase = f"VERIFYING_DOCK ({self._dock_verify_elapsed_s:.1f}/{self.dock_verify_time_s:.1f}s)"

        # Robust Latching: once confirmed, stay docked while in tolerance + 4 mm hysteresis zone and centred within lateral_hold_mm
        z_latch_lo = max(0.030, self.standoff_depth - self.standoff_tolerance_m - 0.004)
        z_latch_hi = self.standoff_depth + self.standoff_tolerance_m + 0.004
        if new_docked or (self.is_docked and valid_meas and (z_latch_lo <= z_est <= z_latch_hi) and dist_xy_mm <= self.lateral_hold_mm):
            self.is_docked = True
        else:
            self.is_docked = False

        docked = self.is_docked

        # If docked, hold platform still immediately
        if docked:
            v_body = np.zeros(3)
            w_body = np.zeros(3)
            self._acc_body = np.zeros(6)
            self._guidance_phase = "DOCKED_HOLD"

        # Store the twist that is ACTUALLY sent (body -> camera frame) for the observer.
        # Inverse of: v_body = [v_cam_z, -v_cam_x, -v_cam_y]
        self._prev_v_body = v_body.copy()
        self._prev_w_body = w_body.copy()
        if self.host_workspace_limited:
            self._v_cam_cmd = np.zeros(6, dtype=np.float64)
        else:
            self._v_cam_cmd = np.array([-v_body[1], -v_body[2], v_body[0],
                                        -w_body[1], -w_body[2], w_body[0]], dtype=np.float64)
            if self.host_cable_hold and self._v_cam_cmd[2] > 0.0:
                # Host blocks forward advance while a winch is stalled: it is not executed
                self._v_cam_cmd[2] = 0.0
            # Integrate estimated platform pose only when host is not workspace-limited
            self.integrated_pose[:3] += v_body * dt
            self.integrated_pose[3:] += np.degrees(w_body) * dt

        # Enforce Workspace Safety Boundaries (+/- 135 mm translation)
        self.integrated_pose[:3] = np.clip(self.integrated_pose[:3], -0.135, 0.135)
        self.integrated_pose[3:5] = np.clip(self.integrated_pose[3:5], -self.max_tilt_deg, self.max_tilt_deg)
        self.integrated_pose[5] = np.clip(self.integrated_pose[5], -self.max_yaw_deg, self.max_yaw_deg)

        # Output Twist: Linear in m/s, Angular in deg/s
        twist_out = np.zeros(6)
        twist_out[:3] = v_body
        twist_out[3:] = np.degrees(w_body)
        self.last_twist = twist_out

        if docked and not self.prev_docked:
            print("\n==================================================")
            print("  >>> [IBVS] DOCKING ACHIEVED! <<<")
            print(f"  Standoff Z: {z_est*1000:.1f} mm (Target: {self.standoff_depth*1000:.0f} +/- {self.standoff_tolerance_m*1000:.0f} mm)")
            print(f"  Lateral:    {dist_xy_mm:.1f} mm (dx={dist_x_mm:+.1f}, dy={dist_y_mm:+.1f}; Threshold: <= {self.lateral_tol_mm:.1f} mm)")
            print(f"  RMS Error:  {rms_err_px:.2f} px (Threshold: <= {self.docking_err_threshold_px:.1f} px)")
            print("==================================================\n")
        self.prev_docked = docked

        active_s_star = self.desired_features_in_px if track_scale == "INNER_ONLY" else self.desired_features_out_px
        active_s_curr = detection.get('features_2d_in') if track_scale == "INNER_ONLY" else detection.get('features_2d_out')
        if active_s_curr is None:
            active_s_curr = detection.get('features_2d')

        return twist_out, {
            'mode': self.current_mode,
            'track_scale': track_scale,
            'w_blend': w_blend,
            'phi_fov': phi_fov,
            'fov_truncated': fov_truncated,
            's_star_px': active_s_star,
            's_curr_px': active_s_curr,
            'wrench_Fu': F_u,
            'hcw_drift_W': W_hcw,
            'controller': f"{self.control_law}-IBVS",
            'ctrl_lambda': lam,
            'disturbance_hat': d_hat,
            'disturbance_norm': self.last_disturbance_norm,
            'observer_innovation': self.last_innovation,
            'observer_resets': self.eso_out.resets + self.eso_in.resets,
            'estimated_bias': self.last_bias.copy(),
            'bias_trans_norm_mmps': self.last_bias_trans_norm * 1000.0,
            'bias_rot_norm_degps': float(np.degrees(self.last_bias_rot_norm)),
            'ekf_innovation': self.last_ekf_innovation,
            'tracking_error_px': rms_err_px,
            'rms_error_norm': rms_err_norm,
            'standoff_z_mm': z_est * 1000.0,
            'standoff_target_mm': self.standoff_depth * 1000.0,
            'standoff_tolerance_mm': self.standoff_tolerance_m * 1000.0,
            'standoff_delta_mm': standoff_delta_m * 1000.0,
            'standoff_in_tolerance': standoff_in_tol,
            'dist_x_mm': dist_x_mm,
            'dist_y_mm': dist_y_mm,
            'dist_z_mm': dist_z_mm,
            'dist_3d_mm': dist_3d_mm,
            'dist_vec_mm': dist_vec_mm,
            'distance_vector_mm': dist_vec_mm,
            'lateral_mm': dist_xy_mm,
            'lateral_in_tolerance': lateral_in_tol,
            'dx_pred_mm': dx_now,
            'dy_pred_mm': dy_now,
            'z_pred_mm': z_now * 1000.0,
            'petal_funnel_mm': self.petal_funnel_capture_mm(z_now),
            'forward_speed_limit_mmps': v_forward_limit * 1000.0,
            'yaw_rel_deg': yaw_now_deg if yaw_meas is not None else None,
            'pitch_rel_deg': pitch_now_deg if pitch_meas is not None else None,
            'roll_rel_deg': roll_now_deg if roll_meas is not None else None,
            'yaw_sigma_deg': yaw_sigma_deg,
            'yaw_trusted': yaw_trusted,
            'pitch_trusted': pitch_trusted,
            'att_flush': att_flush,
            'att_settled': sorted(self._att_settled),
            'att_attempts': dict(self._att_attempts),
            'align_axis': self._align_latch,
            'hard_stop': self._hard_stop,
            'advance_complete': z_settled,
            'pose_stale': pose_stale,
            'measurement_age_ms': (current_time - t_meas) * 1000.0,
            'lateral_gate': lateral_gate,
            'docked': docked,
            'guidance_phase': self._guidance_phase,
            'sequential_1dof': self.sequential_1dof,
            'integrated_pose': self.integrated_pose.copy(),
            'lyapunov_V': self.last_lyap_v,
            'lyapunov_Vdot': self.last_lyap_vdot,
            'lyapunov_projected': self.last_lyap_projected,
            'lyapunov_clf_active': self.lyapunov_clf,
            'target_detected': True
        }

    def set_mode(self, new_mode: str):
        """Set controller state machine mode."""
        valid_modes = ["STANDBY", "START_HOMING", "IBVS_ACTIVE", "HOLD_POSE", "RETURN_TO_FLOOR", "ESTOP"]
        if new_mode in valid_modes:
            self.current_mode = new_mode
            if new_mode in ["STANDBY", "START_HOMING", "RETURN_TO_FLOOR", "ESTOP"]:
                self.is_docked = False
                self._docking_confirmed_frames = 0
                self.prev_docked = False
            elif new_mode == "IBVS_ACTIVE" and not self.is_docked:
                self._docking_confirmed_frames = 0
                self.prev_docked = False
            if new_mode in ["STANDBY", "ESTOP"]:
                self.last_wrench = np.zeros(6)
                self.last_twist = np.zeros(6)
                self.prev_error = None
                self.integral_h = None
            elif new_mode == "HOLD_POSE":
                self.last_wrench = np.zeros(6)
                self.last_twist = np.zeros(6)
                self.prev_error = None
                self.integral_h = None
            # Fresh observer state on every mode change (bump-less engage)
            self._reset_observers()
        else:
            print(f"[IBVS] Warning: Invalid mode requested: {new_mode}")

    def _reset_observers(self):
        """Clear ESO, EKF states, applied-command memory, and PID integrators."""
        self.eso_out.reset()
        self.eso_in.reset()
        if hasattr(self, 'ekf_out'):
            self.ekf_out.reset()
        if hasattr(self, 'ekf_in'):
            self.ekf_in.reset()
        self._v_cam_cmd = np.zeros(6)
        self._v_cam_est = np.zeros(6)
        self._prev_v_body = np.zeros(3)
        self._prev_w_body = np.zeros(3)
        self._acc_body = np.zeros(6)
        self._v_hist = []
        self._last_meas_time = None
        self._yaw_rel_f = None
        self._pitch_rel_f = None
        self._roll_rel_f = None
        self._att_blocked = set()
        self._att_block_timer = 0.0
        self._att_settled = set()
        self._att_attempts = {}
        self._att_phase_t = 0.0
        self._att_phase_err0 = 0.0
        self._att_phase_t_ax = {}
        self._att_err0_ax = {}
        self._att_left_t = {}
        self._in_petal_latch = False
        self._front_att_checked = False
        self._yaw_slow = None
        self._pitch_slow = None
        self._align_latch = ""
        self._terminal_att = False
        self._lat_np_ref = None
        self._lat_np_t = 0.0
        self._backoff_until_z = None
        self._backoff_latch = False
        self.last_lyap_v = 0.0
        self.last_lyap_vdot = 0.0
        self.last_lyap_projected = False
        self._z_f = None
        self._fwd_hist = []
        self._fwd_anchor_z = None
        self._fwd_stalled_push_m = 0.0
        self._fwd_stall_time_s = 0.0
        self._hard_stop = False
        self._dock_verifying = False
        self._dock_verify_elapsed_s = 0.0
        self._dock_verify_anchor_z = None
        self._dock_verify_last_t = None
        self._dock_verify_stale_s = 0.0
        self._integral_e = np.zeros(8, dtype=np.float64)
        self._prev_e = None
        self.last_bias = np.zeros(6)
        self.last_bias_trans_norm = 0.0
        self.last_bias_rot_norm = 0.0
        self.last_ekf_innovation = 0.0
        self._in_forward_approach = False
        self._guidance_phase = "INIT"
