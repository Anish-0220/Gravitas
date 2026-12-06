"""
Partitioned IBVS (XYZ) + PBVS (Attitude) Unified 6-DOF LQG + Outer Lyapunov CLF Controller.

Selected in main_fcc_runner.py with --control-law AXIS.

4-Stage Synchronized Architecture (at single timestamp t, zero per-axis S-curve skew)
-------------------------------------------------------------------------------------
Stage 1 (Partitioned Modality Split -- Nonsingular Observation):
  * Translation (Body X, Y, Z) via 2D IBVS: solves the orthogonal 8x3 desired-feature
    translational interaction matrix L_v_body(Z) on the 4 normalized fiducial corners
    (condition number ~ 5.16 vs ~704 for full 8x6 IBVS; immune to lateral-depth cross-talk).
  * Attitude (Roll, Pitch, Yaw) via 3D PBVS: extracts 3D orientation errors from the 3D
    kinematic / PnP pose model while locking Roll = 0 (0.9 mm CDPR roll moment arm).

Stage 2 (Unified 6-DOF / 12-State EKF + Smith Latency Predictor):
  * Estimates [e_hat (6x1); b_hat (6x1)] across all 6 DOFs simultaneously, filtering
    camera jitter and unmodeled cable-spring droop / stiction bias, and propagates the
    state across camera exposure + link dead-time to the exact current timestamp t.

Stage 3 (Unified 6-DOF CARE LQR + Bias Cancellation -- LQG at timestamp t):
  * Computes synchronized 6-DOF twist u_lqg(t) = W_funnel * K_lqr * e_hat(t) + K_bias * b_hat(t),
    where smooth scalar beta_funnel(e_lat, Z) in [0, 1] gates forward motion inside the
    3x 45-deg guiding-petal capture cone without discrete axis-handover delays.

Stage 4 (Single Outer Control Lyapunov Function Supervisor + 3.5 s Stationary Hold):
  * Unified quadratic Lyapunov candidate V(e_hat) = 0.5 * e_hat^T * P_clf * e_hat > 0.
  * Enforces exponential decay grad_V^T * u_clf <= -clf_gamma * V via closed-form R^6
    minimum-norm KKT vector projection at timestamp t, scaled by a single common startup
    envelope alpha_sync(t) in (0, 1] (preserving exact 6-DOF vector direction at timestamp t
    with zero per-axis S-curve phase lag).
  * Inside the calibrated mate band [68.0, 78.0] mm (73.0 +/- 5.0 mm) with lat <= 7.0 mm,
    commands u_cmd = 0 and monitors live measurements stationary for 3.5 s before DOCKED.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class ScalarAxisEKF:
    """
    2-state Kalman Filter for one error-plus-disturbance channel:
        state x = [e, b]^T   (e: error in m or rad; b: drift bias in m/s or rad/s)
        continuous model:    de/dt = -u + b + w_e,   db/dt = w_b
        measurement model:   y = e + nu
    """

    def __init__(
        self,
        q_pos: float = 2e-5,
        q_bias: float = 4e-6,
        r_meas: float = 4e-7,
        max_bias: float = 0.006,
        innovation_reset: float = 0.035,
    ) -> None:
        self.q_pos = float(q_pos)
        self.q_bias = float(q_bias)
        self.r_meas = float(r_meas)
        self.max_bias = float(max_bias)
        self.innovation_reset = float(innovation_reset)
        self.x = np.zeros(2, dtype=np.float64)
        self.P = np.diag([1e-4, 1e-5]).astype(np.float64)
        self.initialized = False
        self.last_innovation = 0.0

    def reset(self) -> None:
        self.x[:] = 0.0
        self.P = np.diag([1e-4, 1e-5]).astype(np.float64)
        self.initialized = False
        self.last_innovation = 0.0

    def step(
        self,
        y_meas: float,
        u_applied: float,
        dt: float,
        z_scale: float = 1.0,
        freeze_bias: bool = False,
    ) -> Tuple[float, float, float]:
        if not np.isfinite(y_meas):
            return float(self.x[0]), float(self.x[1]), 0.0
        if not self.initialized or dt <= 0.0 or dt > 0.35:
            self.x[0] = float(y_meas)
            self.x[1] = 0.0
            self.P = np.diag([1e-4, 1e-5]).astype(np.float64)
            self.initialized = True
            self.last_innovation = 0.0
            return float(self.x[0]), float(self.x[1]), 0.0

        b_eff = 0.0 if freeze_bias else float(self.x[1])
        e_pred = float(self.x[0]) + (-float(u_applied) + b_eff) * dt
        # Leaky bias decay (0.85 when frozen, 0.94 when active) prevents open-loop bias windup
        # whenever cable compliance or collar contact resists commanded motion.
        b_pred = float(self.x[1]) * (0.85 if freeze_bias else 0.94)

        p00, p01, p10, p11 = float(self.P[0, 0]), float(self.P[0, 1]), float(self.P[1, 0]), float(self.P[1, 1])
        qb = 0.0 if freeze_bias else self.q_bias * dt
        fp00 = p00 + dt * (p10 + p01) + (dt * dt) * p11 + self.q_pos * dt
        fp01 = p01 + dt * p11
        fp10 = p10 + dt * p11
        fp11 = p11 + qb

        innov = float(y_meas) - e_pred
        self.last_innovation = innov
        if abs(innov) > self.innovation_reset:
            self.x[0] = float(y_meas)
            self.x[1] = 0.0
            self.P = np.diag([1e-4, 1e-5]).astype(np.float64)
            return float(self.x[0]), float(self.x[1]), innov

        r_eff = max(1e-9, self.r_meas * max(0.5, float(z_scale) ** 2))
        s_cov = fp00 + r_eff
        k0 = fp00 / s_cov
        k1 = 0.0 if freeze_bias else (fp10 / s_cov)

        self.x[0] = e_pred + k0 * innov
        self.x[1] = float(np.clip(b_pred + k1 * innov, -self.max_bias, self.max_bias))

        self.P[0, 0] = max(1e-9, (1.0 - k0) * fp00)
        self.P[0, 1] = (1.0 - k0) * fp01
        self.P[1, 0] = fp10 - k1 * fp00
        self.P[1, 1] = max(1e-9, fp11 - k1 * fp01)
        return float(self.x[0]), float(self.x[1]), innov


class Unified6DOFEKF:
    """
    12-state block-diagonal 6-DOF EKF estimating x = [e (6,), b (6,)] simultaneously
    across [Body X, Body Y, Body Z (IBVS m), Roll, Pitch, Yaw (PBVS rad)].
    """

    def __init__(self) -> None:
        self.channels = [
            ScalarAxisEKF(q_pos=2.5e-5, q_bias=1.0e-6, r_meas=5.0e-7, max_bias=0.0020, innovation_reset=0.045),  # X (m)
            ScalarAxisEKF(q_pos=2.5e-5, q_bias=1.5e-6, r_meas=3.0e-7, max_bias=0.0020, innovation_reset=0.035),  # Y (m)
            ScalarAxisEKF(q_pos=2.5e-5, q_bias=1.5e-6, r_meas=3.0e-7, max_bias=0.0020, innovation_reset=0.035),  # Z (m)
            ScalarAxisEKF(q_pos=1.0e-5, q_bias=0.0, r_meas=1.0e-3, max_bias=0.0, innovation_reset=0.5),          # Roll (rad, locked)
            ScalarAxisEKF(q_pos=8.0e-5, q_bias=1.0e-6, r_meas=8.0e-5, max_bias=0.008, innovation_reset=0.35),    # Pitch (rad)
            ScalarAxisEKF(q_pos=8.0e-5, q_bias=1.0e-6, r_meas=8.0e-5, max_bias=0.008, innovation_reset=0.35),    # Yaw (rad)
        ]

    @property
    def initialized(self) -> bool:
        return self.channels[1].initialized

    def reset(self) -> None:
        for ch in self.channels:
            ch.reset()

    def state(self) -> Tuple[np.ndarray, np.ndarray]:
        e_hat = np.array([ch.x[0] for ch in self.channels], dtype=np.float64)
        b_hat = np.array([ch.x[1] for ch in self.channels], dtype=np.float64)
        e_hat[3] = 0.0
        b_hat[3] = 0.0
        return e_hat, b_hat

    def step(
        self,
        y_meas_6: np.ndarray,
        u_applied_6: np.ndarray,
        dt: float,
        z_scale: float = 1.0,
        freeze_trans_bias: bool = False,
        freeze_rot_bias: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        e_hat = np.zeros(6, dtype=np.float64)
        b_hat = np.zeros(6, dtype=np.float64)
        inn_sq_m = 0.0
        for i in range(6):
            if i == 3:
                self.channels[i].reset()
                continue
            fb = True if i == 0 else (freeze_trans_bias if i < 3 else freeze_rot_bias)
            zs = z_scale if i < 3 else max(1.0, z_scale)
            ei, bi, inni = self.channels[i].step(float(y_meas_6[i]), float(u_applied_6[i]), dt, z_scale=zs, freeze_bias=fb)
            e_hat[i] = ei
            b_hat[i] = bi
            if i < 3:
                inn_sq_m += inni * inni
        return e_hat, b_hat, math.sqrt(inn_sq_m) * 1000.0


class AxisDockingController:
    """Partitioned IBVS(XYZ) + PBVS(Attitude) -> Unified 6-DOF LQG -> Outer Lyapunov CLF controller."""

    def __init__(self,
                 camera_matrix: np.ndarray,
                 target_type: str = "circular",
                 outer_size_m: float = 0.100,
                 inner_size_m: float = 0.020,
                 marker_size_m: Optional[float] = None,
                 # --- metric docking geometry (measured: 72.03 mm outer cam body to ArUco -> 73.0 mm lens optical center)
                 standoff_depth_m: float = 0.073,        # detector Z reading with the ports hard-mated (73.0 mm)
                 standoff_tolerance_m: float = 0.005,    # contact-confirmed mate band (+/- 5.0 mm = 68..78 mm)
                 port_offset_mm: Tuple[float, float] = (-2.6, -1.0),
                 yaw_offset_deg: float = 0.0,
                 pitch_offset_deg: float = 0.0,
                 lateral_tol_mm: float = 7.0,            # lateral offset to CONFIRM a dock
                 lateral_hold_mm: float = 10.0,          # stay docked below this
                 # --- petal funnel (as built: 90/80 mm collar, 3 x 20 mm petals folded 45 deg inward)
                 petal_height_mm: float = 20.0,
                 petal_angle_deg: float = 45.0,
                 petal_count: int = 3,
                 mate_clearance_mm: float = 0.1,
                 petal_overlap_m: float = 0.038,         # tip-to-tip contact plane above the mate plane
                 # --- Unified 6-DOF CARE LQR + EKF + Outer Lyapunov CLF gains
                 k_lat: float = 1.35,                    # 1/s CARE LQR gain on IBVS Y & Z translation
                 k_fwd: float = 0.55,                    # 1/s CARE LQR gain on IBVS X depth inside funnel
                 q_img: float = 100.0,                   # Lyapunov translational weight scale
                 r_trans: float = 1.0,
                 w_ibvs: float = 1.0,                    # 1.0 = pure partitioned IBVS on XYZ
                 k_bias: float = 0.30,                   # EKF disturbance bias cancellation gain [0..1] (bounded against windup)
                 lyapunov_clf: bool = True,              # Single Outer Control Lyapunov Function supervisor
                 clf_gamma: float = 0.85,                # Exponential CLF decay rate gamma (1/s)
                 lat_done_mm: float = 0.45,              # continuous sub-millimeter deadband (no toggle step)
                 lat_reopen_mm: float = 1.0,
                 v_free_mps: float = 0.025,
                 v_entry_mps: float = 0.012,             # speed ceiling at the petal tip plane
                 v_touch_mps: float = 0.003,             # terminal seating floor inside the mate band
                 # --- PBVS Attitude gains & policy
                 enable_att_align: bool = False,         # False = PBVS regulates 3D EE attitude to 0 deg level; True = aligns to wide-board PnP
                 k_att: float = 1.8,                     # 1/s CARE LQR gain on PBVS Pitch & Yaw
                 max_att_rate_degps: float = 4.5,        # PBVS angular rate cap (deg/s)
                 att_tol_deg: float = 2.0,
                 att_done_deg: float = 1.0,
                 att_hold_deg: float = 4.5,
                 att_dock_tol_deg: float = 3.0,
                 att_window_m: float = 0.120,
                 att_max_time_s: float = 8.0,
                 att_trust_sigma_deg: float = 1.5,
                 att_filter_tau_s: float = 0.20,
                 att_decision_tau_s: float = 0.80,
                 align_pitch: bool = True,
                 align_roll: bool = False,
                 # --- contact / stall handling & 3.5s stationary verification
                 stall_push_mm: float = 3.0,
                 stall_time_s: float = 0.45,
                 stall_progress_mm: float = 0.4,
                 max_push_mm: float = 4.5,
                 contact_time_s: float = 1.5,
                 backoff_mm: float = 2.5,
                 max_contact_retries: int = 3,
                 dock_verify_time_s: float = 3.5,        # stationary stop-and-monitor hold (s) before confirming DOCKED
                 # --- safety envelope & synchronized startup ramp (NO per-axis S-curve)
                 engage_ramp_s: float = 0.20,            # single scalar synchronized ramp at t=0 (preserves exact vector direction)
                 max_linear_vel_mps: float = 0.035,
                 max_angular_vel_degps: float = 15.0,
                 max_lin_accel_mps2: float = 0.08,
                 max_ang_accel_degps2: float = 40.0,
                 max_yaw_deg: float = 3.0,
                 max_tilt_deg: float = 3.0,
                 camera_latency_s: float = 0.033,
                 link_latency_s: float = 0.015,
                 actuator_tau_s: float = 0.10,
                 **_ignored: Any):
        K = np.asarray(camera_matrix, dtype=np.float64)
        self.camera_matrix = K
        self.fx, self.fy, self.cx, self.cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        self.control_law = "AXIS"
        self.target_type = str(target_type).lower()
        self.outer_size = float(marker_size_m) if (marker_size_m is not None and marker_size_m > 0.05) else float(outer_size_m)
        self.inner_size = float(inner_size_m)

        self.standoff_depth = float(standoff_depth_m)
        self.standoff_depth_m = self.standoff_depth
        self.standoff_tolerance_m = float(max(0.001, standoff_tolerance_m))
        self.port_offset_mm = (float(port_offset_mm[0]), float(port_offset_mm[1]))
        self.yaw_offset = math.radians(yaw_offset_deg)
        self.pitch_offset = math.radians(pitch_offset_deg)
        self.lateral_tol_mm = float(lateral_tol_mm)
        self.lateral_hold_mm = float(max(lateral_hold_mm, lateral_tol_mm))

        self.petal_height_mm = float(petal_height_mm)
        self.petal_angle_deg = float(petal_angle_deg)
        self.petal_count = max(3, int(petal_count))
        self.mate_clearance_mm = float(mate_clearance_mm)
        self.petal_contact_m = self.standoff_depth + float(petal_overlap_m)

        self.k_lat = float(k_lat)
        self.k_fwd = float(k_fwd)
        self.q_img = float(q_img)
        self.r_trans = max(1e-4, float(r_trans))
        self.w_ibvs = float(np.clip(w_ibvs, 0.0, 1.0))
        self.k_bias = float(np.clip(k_bias, 0.0, 1.0))
        self.lyapunov_clf = bool(lyapunov_clf)
        self.clf_gamma = max(0.05, float(clf_gamma))
        self.lat_done_mm = float(lat_done_mm)
        self.lat_reopen_mm = float(max(lat_reopen_mm, lat_done_mm + 0.2))
        self.v_free = float(v_free_mps)
        self.v_entry = float(v_entry_mps)
        self.v_touch = float(v_touch_mps)

        self.enable_att_align = bool(enable_att_align)
        self.k_att = float(k_att)
        self.max_att_rate = math.radians(max_att_rate_degps)
        self.att_tol = math.radians(att_tol_deg)
        self.att_done = math.radians(min(att_done_deg, att_tol_deg))
        self.att_hold = math.radians(max(att_hold_deg, att_tol_deg))
        self.att_dock_tol = math.radians(att_dock_tol_deg)
        self.att_window_m = float(att_window_m)
        self.att_max_time_s = float(att_max_time_s)
        self.att_trust_sigma_deg = float(att_trust_sigma_deg)
        self.att_filter_tau_s = float(att_filter_tau_s)
        self.att_decision_tau_s = float(att_decision_tau_s)
        self.align_pitch = bool(align_pitch)
        self.align_roll = bool(align_roll)

        self.stall_push_m = float(stall_push_mm) / 1000.0
        self.stall_time_s = float(stall_time_s)
        self.stall_progress_m = float(stall_progress_mm) / 1000.0
        self.max_push_m = max(float(max_push_mm), float(stall_push_mm)) / 1000.0
        self.contact_time_s = float(contact_time_s)
        self.backoff_m = float(backoff_mm) / 1000.0
        self.max_contact_retries = int(max_contact_retries)
        self.dock_verify_time_s = max(0.0, float(dock_verify_time_s))
        self.engage_ramp_s = max(0.02, float(engage_ramp_s))

        self.max_v = float(max_linear_vel_mps)
        self.max_w = math.radians(max_angular_vel_degps)
        self.max_lin_accel = float(max_lin_accel_mps2)
        self.max_ang_accel = math.radians(max_ang_accel_degps2)
        self.max_yaw_deg = float(max_yaw_deg)
        self.max_tilt_deg = float(max_tilt_deg)
        self.camera_latency_s = max(0.0, float(camera_latency_s))
        self.link_latency_s = max(0.0, float(link_latency_s))
        self.actuator_tau_s = max(0.0, float(actuator_tau_s))

        # Unified 12-state (6-DOF) EKF [e_X, e_Y, e_Z, e_Roll, e_Pitch, e_Yaw; biases]
        self.ekf6 = Unified6DOFEKF()

        # Host feedback (set by the runner)
        self.host_workspace_limited = False
        self.host_cable_hold = False
        self.host_guidance_phase = ""

        self.current_mode = "STANDBY"
        self.is_docked = False
        self.prev_docked = False
        self.integrated_pose = np.zeros(6)
        self.last_twist = np.zeros(6)
        self.last_wrench = np.zeros(6)
        self.last_lyap_v = 0.0
        self.last_lyap_vdot = 0.0
        self.last_lyap_projected = False
        self.last_bias = np.zeros(6)
        self.last_ekf_innov = 0.0

        self._compute_desired_features()
        self._reset()

    # ------------------------------------------------------------------ helpers
    def _compute_desired_features(self) -> None:
        """Normalized and pixel positions of the 4 inner tag corners at the calibrated mate standoff Z*."""
        h = self.inner_size / 2.0
        pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=np.float64) / self.standoff_depth
        self.desired_features_norm_in = pts
        self._s_star_flat = pts.reshape(-1)
        self._a_star_sq8 = float(np.dot(self._s_star_flat, self._s_star_flat))  # 8 * a^2

        # Precompute 8x3 rotational Jacobian L_w(s*) at desired corners for rotational flow decoupling
        Lw = np.zeros((8, 3), dtype=np.float64)
        for k in range(4):
            xk, yk = float(pts[k, 0]), float(pts[k, 1])
            Lw[2 * k, :] = [xk * yk, -(1.0 + xk * xk), yk]
            Lw[2 * k + 1, :] = [1.0 + yk * yk, -xk * yk, -xk]
        self._Lw_star = Lw

        px = np.zeros((4, 2), dtype=np.float64)
        off_u_star = (self.port_offset_mm[0] / 1000.0) / self.standoff_depth
        off_v_star = (self.port_offset_mm[1] / 1000.0) / self.standoff_depth
        px[:, 0] = self.fx * (pts[:, 0] + off_u_star) + self.cx
        px[:, 1] = self.fy * (pts[:, 1] + off_v_star) + self.cy
        self.desired_features_in_px = px
        self.desired_features_out_px = px
        self.desired_features = px

    compute_ideal_docking_features = _compute_desired_features

    def _reset(self) -> None:
        self.prev_time: Optional[float] = None
        self._v_cam_cmd = np.zeros(6)
        self._v_cam_est = np.zeros(6)
        self._v_hist: List[Tuple[float, np.ndarray]] = []
        self._last_meas_time: Optional[float] = None
        self._prev_v_body = np.zeros(3)
        self._prev_w_body = np.zeros(3)
        self._engage_ramp = 0.0
        self.ekf6.reset()
        self.last_lyap_v = 0.0
        self.last_lyap_vdot = 0.0
        self.last_lyap_projected = False
        self.last_bias = np.zeros(6)
        self.last_ekf_innov = 0.0
        self._yaw_f: Optional[float] = None
        self._pitch_f: Optional[float] = None
        self._roll_f: Optional[float] = None
        self._yaw_slow: Optional[float] = None
        self._pitch_slow: Optional[float] = None
        self._att_settled: set = set()
        self._att_time: Dict[str, float] = {"YAW": 0.0, "PITCH": 0.0}
        self._att_limit_t = 0.0
        self._z_f: Optional[float] = None
        self._push_m = 0.0
        self._stall_t = 0.0
        self._push_anchor_z: Optional[float] = None
        self._stall_z_list: List[float] = []
        self._last_stall_z: Optional[float] = None
        self._contact = False
        self._contact_z = 0.0
        self._retries = 0
        self._backoff_left_m = 0.0
        self._credit_base = 0.0
        self._credit_used = 0.0
        self._stall_z_ref: Optional[float] = None
        self._funnel_backoff = False
        self._blocked = False
        self._docking_confirmed_frames = 0
        self._dock_verifying = False
        self._dock_verify_elapsed_s = 0.0
        self._dock_verify_anchor_z: Optional[float] = None
        self._dock_verify_stale_s = 0.0
        self._guidance_phase = "INIT"

    def set_mode(self, new_mode: str) -> None:
        valid = ["STANDBY", "START_HOMING", "IBVS_ACTIVE", "HOLD_POSE", "RETURN_TO_FLOOR", "ESTOP"]
        if new_mode not in valid:
            print(f"[AXIS] Warning: invalid mode {new_mode}")
            return
        self.current_mode = new_mode
        if new_mode in ("STANDBY", "START_HOMING", "RETURN_TO_FLOOR", "ESTOP"):
            self.is_docked = False
            self.prev_docked = False
        self.last_twist = np.zeros(6)
        self._reset()

    def notify_command_not_applied(self) -> None:
        """Host is not executing our twist: clear command memory, EKF biases, and startup ramp."""
        self._v_cam_cmd = np.zeros(6)
        self._v_cam_est = np.zeros(6)
        self._v_hist.clear()
        self._last_meas_time = None
        self._prev_v_body = np.zeros(3)
        self._prev_w_body = np.zeros(3)
        self._engage_ramp = 0.0
        self.last_twist = np.zeros(6)
        self.ekf6.reset()
        self._push_m = 0.0
        self._stall_t = 0.0
        self._push_anchor_z = None

    def reset_attitude_budget(self) -> None:
        self._att_settled.clear()
        self._att_time = {"YAW": 0.0, "PITCH": 0.0}
        self._att_limit_t = 0.0

    def petal_funnel_capture_mm(self, z_m: float) -> float:
        r_single = self.petal_height_mm * math.sin(math.radians(self.petal_angle_deg))
        r_entry = r_single * math.cos(math.pi / self.petal_count)
        axial_rem_mm = max(0.0, (float(z_m) - self.standoff_depth) * 1000.0)
        return float(min(r_entry, self.mate_clearance_mm + math.tan(math.radians(self.petal_angle_deg)) * axial_rem_mm))

    def forward_speed_profile(self, z_m: float) -> float:
        """Speed ceiling vs depth: brake to v_entry at the petal tip plane, then k_fwd * remaining."""
        rem = float(z_m) - self.standoff_depth
        if rem <= -self.standoff_tolerance_m:
            return 0.0
        if rem <= 0.0:
            return self.v_touch
        rem_tip = float(z_m) - self.petal_contact_m
        if rem_tip > 0.0:
            a_b = 0.5 * self.max_lin_accel
            return float(min(self.v_free, math.sqrt(self.v_entry ** 2 + 2.0 * a_b * rem_tip)))
        return float(min(self.v_entry, max(self.v_touch, self.k_fwd * rem)))

    def _history_integral(self, t0: float, t1: float) -> np.ndarray:
        out = np.zeros(6)
        if t1 <= t0 or not self._v_hist:
            return out
        for k, (tk, vk) in enumerate(self._v_hist):
            t_next = self._v_hist[k + 1][0] if k + 1 < len(self._v_hist) else t1
            a, b = max(t0, tk), min(t1, t_next)
            if b > a:
                out += vk * (b - a)
        return out

    def _solve_partitioned_ibvs_xyz(
        self,
        fn_in: Optional[np.ndarray],
        z_est_m: float,
        dx_fallback_mm: float,
        dy_fallback_mm: float,
        theta_cam_comp: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        """
        Stage 1A -- Partitioned 8x3 IBVS Translational Solver (Body X, Y, Z):
            Uses the orthogonal desired-feature translational Jacobian L_v_body(Z) on the 4
            normalized corners s(t) (cond(L_v_body) ~ 5.16, diagonal Gram matrix G(Z)):
                e_trans_ibvs = -G(Z)^-1 * L_v_body(Z)^T * ((s - s*) - L_w(s*) * theta_cam)
            Returns ([e_X_m, e_Y_m, e_Z_m], used_ibvs_corners).
        """
        z_s = max(0.035, float(z_est_m))
        if fn_in is None:
            return np.array([z_s - self.standoff_depth, -dx_fallback_mm / 1000.0, -dy_fallback_mm / 1000.0], dtype=np.float64), False
        arr = np.asarray(fn_in, dtype=np.float64)
        if arr.shape != (4, 2) or not np.all(np.isfinite(arr)):
            return np.array([z_s - self.standoff_depth, -dx_fallback_mm / 1000.0, -dy_fallback_mm / 1000.0], dtype=np.float64), False

        off_u = (self.port_offset_mm[0] / 1000.0) / z_s
        off_v = (self.port_offset_mm[1] / 1000.0) / z_s
        s_corr = np.empty((4, 2), dtype=np.float64)
        s_corr[:, 0] = arr[:, 0] - off_u
        s_corr[:, 1] = arr[:, 1] - off_v

        e_s = s_corr.reshape(-1) - self._s_star_flat
        if theta_cam_comp is not None:
            e_s = e_s - (self._Lw_star @ theta_cam_comp)

        # Exact orthogonal inversion of G(z_s) = L_v_body(z_s)^T * L_v_body(z_s):
        #   Col 0 (Body X forward depth): (1 / z_s) * s_star  -> G_00 = (8 * a^2) / z_s^2
        #   Col 1 (Body Y sideways)     : (1 / z_s) * [1,0,..] -> G_11 = 4 / z_s^2
        #   Col 2 (Body Z vertical)     : (1 / z_s) * [0,1,..] -> G_22 = 4 / z_s^2
        proj_x = float(np.dot(self._s_star_flat, e_s))
        proj_y = float(np.sum(e_s[0::2]))
        proj_z = float(np.sum(e_s[1::2]))

        e_x_ibvs = -z_s * proj_x / max(1e-9, self._a_star_sq8)
        e_y_ibvs = -z_s * proj_y / 4.0
        e_z_ibvs = -z_s * proj_z / 4.0

        # Blend depth smoothly with calibrated PnP standoff delta when corner foreshortening is large
        e_x_metric = z_s - self.standoff_depth
        e_x = 0.5 * e_x_ibvs + 0.5 * e_x_metric
        return np.array([e_x, e_y_ibvs, e_z_ibvs], dtype=np.float64), True

    def _supervise_6dof_lyapunov_clf(
        self,
        e_active_6: np.ndarray,
        u_lqg_6: np.ndarray,
        u_nom_6: np.ndarray,
        cap_6: np.ndarray,
        z_m: float,
    ) -> Tuple[np.ndarray, float, float, bool]:
        """
        Stage 4 -- Single Unified Outer Control Lyapunov Function (CLF) Supervisor in R^6:
            V(e) = 0.5 * e^T * P_clf(Z) * e > 0,    grad_u_V = -P_clf(Z) * e
        Enforces exponential convergence grad_u_V^T * u <= -beta_req simultaneously on the
        entire 6-DOF twist vector at timestamp t via closed-form minimum-norm KKT projection:
            u_clf = u_lqg - (max(0, grad_u_V^T * u_lqg + beta_req) / ||grad_u_V||^2) * grad_u_V
        Returns (u_clf_6, V_total, Vdot_total, projected).
        """
        z_s = max(0.04, float(z_m))
        w_lat = 2.0 * self.q_img / (z_s * z_s)
        w_fwd = 1.2 * self.q_img / (z_s * z_s)
        w_rot = 0.35 * self.q_img
        p_diag = np.array([w_fwd, w_lat, w_lat, 0.0, w_rot, w_rot], dtype=np.float64)

        V_total = 0.5 * float(np.dot(e_active_6 * p_diag, e_active_6))
        grad_u = -p_diag * e_active_6
        u_out = u_lqg_6.copy()

        g_norm_sq = float(np.dot(grad_u, grad_u))
        if not self.lyapunov_clf or V_total < 1e-10 or g_norm_sq < 1e-14:
            return u_out, V_total, float(np.dot(grad_u, u_out)), False

        # True CLF exponential decay requirement bounded only by actuator capacity cap_6 (NEVER
        # clamped below desc_nom, so the CLF actively boosts sluggish centering commands!).
        beta_max = 0.85 * float(np.dot(np.abs(grad_u), np.maximum(cap_6, 0.0)))
        desc_nom = max(0.0, float(-np.dot(grad_u, u_nom_6)))
        beta_clf = self.clf_gamma * V_total
        beta_req = min(max(beta_max, 1e-9), max(beta_clf, 0.85 * desc_nom))

        phi = float(np.dot(grad_u, u_out)) + beta_req
        projected = False
        if phi > 0.0:
            u_out = u_out - (phi / g_norm_sq) * grad_u
            projected = True

        # Enforce strict per-channel passivity and minimum stiction-breaking centering speed
        for i in (0, 1, 2, 4, 5):
            ei = float(e_active_6[i])
            ci = float(cap_6[i])
            if abs(ei) > 1e-6:
                if float(u_out[i]) * ei < 0.0:
                    u_out[i] = float(u_nom_6[i])
                    projected = True
                if i in (1, 2) and abs(ei) >= 0.0010 and ci > 1e-5:
                    # Guarantee enough lateral/vertical velocity to overcome ~1 mm winch stiction
                    u_min_lat = min(ci, max(0.0018, self.clf_gamma * abs(ei)))
                    if abs(float(u_out[i])) < u_min_lat:
                        u_out[i] = math.copysign(u_min_lat, ei)
                        projected = True
                u_out[i] = float(np.clip(u_out[i], -ci, ci))

        u_out[3] = 0.0
        return u_out, V_total, float(np.dot(grad_u, u_out)), projected

    def _relative_attitude(self, detection: Dict[str, Any], z_m: float) -> Tuple[Optional[float], Optional[float], Optional[float], float]:
        """(yaw, pitch, roll) of the target port axis in the camera frame and 1-sigma yaw noise (deg)."""
        R, size = None, self.inner_size
        R_board = detection.get("R_mat_board")
        R_out = detection.get("R_mat_out")
        if R_board is not None and not detection.get("pose_stale", False):
            R, size = np.asarray(R_board, dtype=np.float64), float(detection.get("board_span_m", 0.040) or 0.040)
        elif R_out is not None and detection.get("outer_detected", False) and not detection.get("fov_truncated", False):
            R, size = np.asarray(R_out, dtype=np.float64), self.outer_size
        elif detection.get("R_mat_in") is not None:
            R = np.asarray(detection["R_mat_in"], dtype=np.float64)
        elif detection.get("R_mat") is not None:
            R = np.asarray(detection["R_mat"], dtype=np.float64)
        if R is None or R.shape != (3, 3) or not np.all(np.isfinite(R)):
            return None, None, None, float("inf")
        n = R[:, 2].copy()
        if np.linalg.norm(n) < 1e-6 or abs(float(n[2])) < 1e-6:
            return None, None, None, float("inf")
        if n[2] < 0.0:
            n = -n
        yaw = math.atan2(float(n[0]), float(n[2]))
        pitch = math.atan2(-float(n[1]), float(n[2]))
        roll = math.atan2(float(R[1, 0]), float(R[0, 0]))
        z_safe = float(z_m) if (np.isfinite(z_m) and z_m > 0.02) else 0.073
        px_per_deg = 0.52 * (size / 0.020) ** 2 * (0.070 / z_safe) ** 2 * (self.fx / 1245.0)
        return yaw, pitch, roll, 0.3 / max(px_per_deg, 1e-6)

    def _idle_debug(self, detection: Dict[str, Any], phase: str, z_est: float,
                    dx: float, dy: float, dz: float) -> Dict[str, Any]:
        det = bool(detection.get("detected", False))
        vec = np.array([dx, dy, dz]) if det else np.zeros(3)
        yaw_i, pitch_i, roll_i, sig_i = self._relative_attitude(detection, z_est) if det else (None, None, None, float("inf"))
        if yaw_i is not None:
            yaw_i -= self.yaw_offset
        if pitch_i is not None:
            pitch_i -= self.pitch_offset
        return {
            "mode": self.current_mode, "track_scale": "AXIS", "guidance_phase": phase,
            "docked": self.is_docked, "target_detected": det, "tracking_error_px": 0.0,
            "yaw_rel_deg": None if yaw_i is None else math.degrees(yaw_i),
            "pitch_rel_deg": None if pitch_i is None else math.degrees(pitch_i),
            "roll_rel_deg": None if roll_i is None else math.degrees(roll_i),
            "yaw_trusted": (yaw_i is not None) and (sig_i <= self.att_trust_sigma_deg),
            "w_blend": self.w_ibvs, "phi_fov": detection.get("phi_fov", 1.0), "fov_truncated": detection.get("fov_truncated", False),
            "standoff_z_mm": z_est * 1000.0 if det else 0.0, "standoff_target_mm": self.standoff_depth * 1000.0,
            "standoff_tolerance_mm": self.standoff_tolerance_m * 1000.0,
            "standoff_delta_mm": (z_est - self.standoff_depth) * 1000.0 if det else 0.0,
            "standoff_in_tolerance": det and abs(z_est - self.standoff_depth) <= self.standoff_tolerance_m,
            "dist_x_mm": dx if det else 0.0, "dist_y_mm": dy if det else 0.0, "dist_z_mm": dz if det else 0.0,
            "dist_3d_mm": float(np.linalg.norm(vec)), "dist_vec_mm": vec, "distance_vector_mm": vec,
            "wrench_Fu": np.zeros(6), "integrated_pose": self.integrated_pose.copy(),
            "controller": "PARTITIONED-IBVS-PBVS-LQG-CLF", "hard_stop": self._contact, "att_flush": True,
            "att_settled": sorted(self._att_settled),
            "estimated_bias": self.last_bias.copy(),
            "bias_trans_norm_mmps": float(np.linalg.norm(self.last_bias[:3]) * 1000.0),
            "bias_rot_norm_degps": float(np.linalg.norm(np.degrees(self.last_bias[3:]))),
            "ekf_innovation": self.last_ekf_innov,
            "lyapunov_V": 0.0, "lyapunov_Vdot": 0.0, "lyapunov_projected": False, "lyapunov_clf_active": self.lyapunov_clf,
        }

    # ------------------------------------------------------------------ main step
    def compute_control_step(self, detection: Dict[str, Any], current_time: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        dt = current_time - self.prev_time if self.prev_time is not None else 1.0 / 30.0
        dt = max(0.001, min(0.1, dt))
        self.prev_time = current_time

        # ---- Stage 1. Partitioned IBVS (XYZ) + PBVS (Attitude) Measurements --------
        tvec = detection.get("tvec")
        z_raw = float(detection.get("standoff_z", self.standoff_depth) or 0.0)
        if tvec is not None:
            tv = np.asarray(tvec, dtype=np.float64).reshape(-1)
            dx_mm = float(tv[0] * 1000.0) if np.isfinite(tv[0]) else 0.0
            dy_mm = float(tv[1] * 1000.0) if np.isfinite(tv[1]) else 0.0
            z_est = float(tv[2]) if np.isfinite(tv[2]) and tv[2] > 0 else z_raw
        else:
            dx_mm = float(detection.get("dist_x_mm", 0.0) or 0.0)
            dy_mm = float(detection.get("dist_y_mm", 0.0) or 0.0)
            z_est = z_raw
        dx_mm -= self.port_offset_mm[0]
        dy_mm -= self.port_offset_mm[1]
        dz_mm = z_est * 1000.0
        detected = bool(detection.get("detected", False))

        if self.current_mode == "HOLD_POSE":
            self._prev_v_body[:] = 0.0
            self._prev_w_body[:] = 0.0
            self._engage_ramp = 0.0
            self.last_twist = np.zeros(6)
            d = self._idle_debug(detection, "DOCKED_HOLD" if self.is_docked else "HOLD_POSE", z_est, dx_mm, dy_mm, dz_mm)
            d["track_scale"] = "DOCKED_HOLD" if self.is_docked else "MANUAL_HOLD"
            return self.last_twist, d

        if self.current_mode != "IBVS_ACTIVE" or not detected or z_est > 0.350 or z_est < 0.025:
            self.last_twist = np.zeros(6)
            self._prev_v_body[:] = 0.0
            self._prev_w_body[:] = 0.0
            self._engage_ramp = 0.0
            self._v_cam_cmd[:] = 0.0
            if self.current_mode != "IBVS_ACTIVE" or z_est > 0.350 or (detected and z_est < 0.025):
                self.is_docked = False
                self._docking_confirmed_frames = 0
                self._dock_verifying = False
                self._dock_verify_elapsed_s = 0.0
                self._dock_verify_anchor_z = None
                self._dock_verify_stale_s = 0.0
            elif self._dock_verifying:
                self._dock_verify_stale_s += dt
                if self._dock_verify_stale_s >= 0.20:
                    print(f"[AXIS] Dock verification aborted (target lost {self._dock_verify_stale_s:.2f}s) -> Resuming")
                    self._dock_verifying = False
                    self._dock_verify_elapsed_s = 0.0
                    self._dock_verify_anchor_z = None
                    self._dock_verify_stale_s = 0.0
                    self._contact = False
                else:
                    phase_v = f"VERIFYING_DOCK ({self._dock_verify_elapsed_s:.1f}/{self.dock_verify_time_s:.1f}s)"
                    return self.last_twist, self._idle_debug(detection, phase_v, z_est, dx_mm, dy_mm, dz_mm)
            else:
                self.is_docked = False
                self._docking_confirmed_frames = 0
            phase = "TARGET_NOT_IN_FOV" if self.current_mode == "IBVS_ACTIVE" else self.current_mode
            return self.last_twist, self._idle_debug(detection, phase, z_est, dx_mm, dy_mm, dz_mm)

        pose_stale = bool(detection.get("pose_stale", False))

        # 1B. PBVS 3D Attitude Extraction
        yaw_m, pitch_m, roll_m, sigma_deg = self._relative_attitude(detection, z_est)
        trusted = (yaw_m is not None) and sigma_deg <= self.att_trust_sigma_deg and not pose_stale
        a_f = dt / (self.att_filter_tau_s + dt)
        a_s = dt / (self.att_decision_tau_s + dt)
        if yaw_m is not None:
            yaw_m -= self.yaw_offset
            pitch_m = (pitch_m - self.pitch_offset) if pitch_m is not None else None
            self._yaw_f = yaw_m if self._yaw_f is None else self._yaw_f + a_f * (yaw_m - self._yaw_f)
            self._yaw_slow = yaw_m if self._yaw_slow is None else self._yaw_slow + a_s * (yaw_m - self._yaw_slow)
            if pitch_m is not None:
                self._pitch_f = pitch_m if self._pitch_f is None else self._pitch_f + a_f * (pitch_m - self._pitch_f)
                self._pitch_slow = pitch_m if self._pitch_slow is None else self._pitch_slow + a_s * (pitch_m - self._pitch_slow)
            if roll_m is not None:
                self._roll_f = roll_m if self._roll_f is None else self._roll_f + a_f * (roll_m - self._roll_f)

        has_wide_board = (detection.get("R_mat_board") is not None) or bool(detection.get("outer_detected", False))
        use_pnp_att = (
            self.enable_att_align
            and trusted
            and (self.petal_contact_m < z_est <= max(self.att_window_m, self.petal_contact_m + 0.015))
            and (has_wide_board or sigma_deg <= 1.15)
        )

        # PBVS attitude error [e_Roll=0, e_Pitch, e_Yaw] in body frame (rad):
        #   * Default (enable_att_align=False): regulates 3D EE attitude to 0 deg level, damping
        #     any initial manual tilt (+/- 12 deg) synchronously while rejecting 20mm-tag PnP noise.
        #   * Tilted target mode (enable_att_align=True): regulates relative 3D PnP attitude when trusted.
        ee_pitch_rad = math.radians(float(self.integrated_pose[4]))
        ee_yaw_rad = math.radians(float(self.integrated_pose[5]))
        if use_pnp_att and self._yaw_f is not None and self._pitch_f is not None:
            e_pitch_pbvs = -float(self._pitch_f) if self.align_pitch else -ee_pitch_rad
            e_yaw_pbvs = -float(self._yaw_f)
            theta_cam_comp: Optional[np.ndarray] = np.array(
                [float(self._pitch_f), float(self._yaw_f), 0.0], dtype=np.float64
            )
        else:
            e_pitch_pbvs = -ee_pitch_rad
            e_yaw_pbvs = -ee_yaw_rad
            theta_cam_comp = None

        # 1A. IBVS 2D Corner Translation Solver (8x3 L_v_body -> [e_X, e_Y, e_Z])
        fn_in = detection.get("features_norm_in")
        if fn_in is None:
            fn_in = detection.get("features_norm")
        e_xyz_ibvs, _ = self._solve_partitioned_ibvs_xyz(fn_in, z_est, dx_mm, dy_mm, theta_cam_comp=theta_cam_comp)
        y_meas_6 = np.array(
            [e_xyz_ibvs[0], e_xyz_ibvs[1], e_xyz_ibvs[2], 0.0, e_pitch_pbvs, e_yaw_pbvs],
            dtype=np.float64,
        )

        # ---- Stage 2. Unified 6-DOF EKF + Smith Latency Predictor ------------------
        if self.host_workspace_limited:
            self._v_cam_est[:] = 0.0
        elif self.actuator_tau_s > 1e-4:
            self._v_cam_est += (dt / (self.actuator_tau_s + dt)) * (self._v_cam_cmd - self._v_cam_est)
        else:
            self._v_cam_est = self._v_cam_cmd.copy()
        self._v_hist.append((current_time, self._v_cam_est.copy()))
        while len(self._v_hist) > 2 and self._v_hist[1][0] < current_time - 1.0:
            self._v_hist.pop(0)

        frame_ts = detection.get("frame_ts")
        t_meas = (float(frame_ts) if frame_ts is not None else current_time) - self.camera_latency_s
        t_meas = min(current_time, max(current_time - 0.5, t_meas))

        dt_ekf = (t_meas - self._last_meas_time) if self._last_meas_time is not None else dt
        if self._last_meas_time is not None and dt_ekf > 1e-4:
            disp_iv = self._history_integral(self._last_meas_time, t_meas)
            u_body_iv = np.array([
                disp_iv[2], -disp_iv[0], -disp_iv[1], disp_iv[5], -disp_iv[3], -disp_iv[4]
            ], dtype=np.float64) / dt_ekf
        else:
            u_body_iv = np.array([
                self._v_cam_est[2], -self._v_cam_est[0], -self._v_cam_est[1],
                self._v_cam_est[5], -self._v_cam_est[3], -self._v_cam_est[4]
            ], dtype=np.float64)

        freeze_b = bool(
            pose_stale
            or self.host_workspace_limited
            or self.host_cable_hold
            or self._contact
            or self._dock_verifying
            # Freeze EKF bias accumulation inside the close-range collar seating zone (Z <= 85 mm)
            # where the physical collar restricts lateral motion, preventing fake drift-bias windup
            # while keeping full lateral centering authority at Z > 85 mm.
            or z_est <= self.standoff_depth + 0.012
        )
        z_scale = max(0.5, z_est / 0.100)
        if not pose_stale and dt_ekf > 1e-4:
            self._last_meas_time = t_meas
            e_hat_6, b_hat_6, inn_mm = self.ekf6.step(
                y_meas_6, u_body_iv, dt_ekf, z_scale=z_scale,
                freeze_trans_bias=freeze_b, freeze_rot_bias=(not use_pnp_att or freeze_b),
            )
            self.last_ekf_innov = float(inn_mm)
        else:
            e_hat_6, b_hat_6 = self.ekf6.state()
            if not self.ekf6.initialized:
                e_hat_6 = y_meas_6.copy()
                b_hat_6 = np.zeros(6, dtype=np.float64)

        self.last_bias[:] = b_hat_6

        # Propagate 6-DOF EKF state across camera + link dead-time to synchronized timestamp t
        disp_pred = self._history_integral(t_meas, current_time) + self._v_cam_est * self.link_latency_s
        disp_coast = self._v_cam_est * (self.link_latency_s + self.actuator_tau_s)

        e_x_now = float(e_hat_6[0]) - float(disp_pred[2])
        e_y_now = float(e_hat_6[1]) + float(disp_pred[0] + z_est * disp_pred[4])
        e_z_now = float(e_hat_6[2]) + float(disp_pred[1] - z_est * disp_pred[3])
        e_x_coast = e_x_now - float(disp_coast[2])
        e_y_coast = e_y_now + float(disp_coast[0] + z_est * disp_coast[4])
        e_z_coast = e_z_now + float(disp_coast[1] - z_est * disp_coast[3])

        # For PBVS EE-leveling, integrated_pose is already at current_time; for PnP attitude, apply latency pred
        if use_pnp_att:
            e_pitch_now = float(e_hat_6[4]) + float(disp_pred[3])
            e_yaw_now = float(e_hat_6[5]) + float(disp_pred[4])
        else:
            e_pitch_now = -ee_pitch_rad
            e_yaw_now = -ee_yaw_rad

        z_now = (z_est - float(disp_pred[2]))
        z_coast = z_now - float(disp_coast[2])
        dx_now = -e_y_now * 1000.0
        dy_now = -e_z_now * 1000.0
        lat_now = math.hypot(dx_now, dy_now)
        lat_meas = math.hypot(dx_mm, dy_mm)

        yaw_rel_now = (self._yaw_f - disp_pred[4]) if self._yaw_f is not None else 0.0
        pitch_rel_now = (self._pitch_f - disp_pred[3]) if self._pitch_f is not None else 0.0
        roll_rel_now = (self._roll_f - disp_pred[5]) if self._roll_f is not None else 0.0
        yaw_dec = min(abs(yaw_rel_now), abs(self._yaw_slow - disp_pred[4])) if self._yaw_slow is not None else 0.0
        pitch_dec = min(abs(pitch_rel_now), abs(self._pitch_slow - disp_pred[3])) if self._pitch_slow is not None else 0.0

        # ---- Stage 3. Unified 6-DOF LQG Control Law (Synchronized at timestamp t) ---
        a_brake = 0.5 * self.max_lin_accel
        in_funnel_zone = z_now <= self.petal_contact_m + 0.004
        lat_cap = 0.011 if in_funnel_zone else self.max_v
        db_m = self.lat_done_mm / 1000.0

        u_nom = np.zeros(6, dtype=np.float64)
        u_lqg = np.zeros(6, dtype=np.float64)
        e_active = np.zeros(6, dtype=np.float64)
        cap_6 = np.zeros(6, dtype=np.float64)

        # 3A. Lateral IBVS LQG channels (Body Y & Body Z):
        #   * Above Z = 85 mm (free flight & funnel entry): full centering authority down to 0.35 mm
        #     supervised by the outer Lyapunov CLF.
        #   * Inside Z <= 85 mm once aligned (lat <= 5.0 mm, SEATING zone): the EE is already 26+ mm
        #     deep inside the 45-deg guiding petals. Commanding sideways vy/vz here winds ref_y/ref_z
        #     up to +65 mm sideways against the collar (024750.csv), wedging the EE on the side!
        #     Freeze vy = vz = 0 in SEATING so the cables push 100% straight forward along +X.
        seating_zone = (z_now <= (self.standoff_depth + self.standoff_tolerance_m + 0.007)) and (lat_now <= 5.0)
        close_collar_zone = z_now <= self.standoff_depth + 0.012
        db_lat_m = 0.00035
        for idx, e_n, e_c, b_i in ((1, e_y_now, e_y_coast, b_hat_6[1]), (2, e_z_now, e_z_coast, b_hat_6[2])):
            if (not pose_stale) and (not seating_zone) and abs(e_n) > db_lat_m:
                e_eff = math.copysign(abs(e_n) - db_lat_m, e_n)
                rem_c = max(abs(e_eff), abs(e_c) - 0.5 * db_lat_m)
                cap_i = min(lat_cap, max(0.0020, math.sqrt(2.0 * a_brake * rem_c)))
                un = float(np.clip(self.k_lat * e_eff, -cap_i, cap_i))
                b_term = (self.k_bias * float(b_i)) if (not close_collar_zone and (float(b_i) * e_eff > 0.0)) else 0.0
                ul = float(np.clip(un + b_term, -cap_i, cap_i))
                u_nom[idx] = un
                u_lqg[idx] = ul
                e_active[idx] = float(e_n)
                cap_6[idx] = cap_i

        # 3B. Attitude PBVS LQG channels (Roll = 0; Pitch & Yaw simultaneous)
        att_db_rad = self.att_done if use_pnp_att else math.radians(0.20)
        for idx, e_r, b_r, lim_deg in (
            (4, e_pitch_now, b_hat_6[4], self.max_tilt_deg),
            (5, e_yaw_now, b_hat_6[5], self.max_yaw_deg),
        ):
            if not pose_stale and abs(e_r) > att_db_rad:
                e_r_eff = math.copysign(abs(e_r) - att_db_rad, e_r)
                cap_r = min(self.max_att_rate, math.sqrt(self.max_ang_accel * abs(e_r_eff)))
                un_r = float(np.clip(self.k_att * e_r_eff, -cap_r, cap_r))
                ul_r = float(np.clip(un_r + 0.5 * self.k_bias * float(b_r), -cap_r, cap_r))
                if use_pnp_att:
                    cur_ang_d = float(self.integrated_pose[idx])
                    if abs(cur_ang_d) >= lim_deg - 0.05 and (cur_ang_d * ul_r > 0.0):
                        un_r, ul_r, e_r_eff = 0.0, 0.0, 0.0
                u_nom[idx] = un_r
                u_lqg[idx] = ul_r
                e_active[idx] = e_r_eff
                cap_6[idx] = cap_r

        # 3C. Contact / Stall Detection & Forward IBVS Depth Channel (Body X)
        self._z_f = z_est if self._z_f is None else self._z_f + (dt / (0.12 + dt)) * (z_est - self._z_f)
        z_f = self._z_f
        v_fwd_est = float(self._v_cam_est[2])
        fwd_cmd_prev = float(self._prev_v_body[0])
        band_hi = self.standoff_depth + self.standoff_tolerance_m
        band_lo = self.standoff_depth - self.standoff_tolerance_m
        host_verifying = str(self.host_guidance_phase or "").startswith("VERIFYING_DOCK")
        host_holding = self.host_workspace_limited
        push_paused = host_holding or self.host_cable_hold or host_verifying or self._dock_verifying

        stall_zone = z_now <= max(band_hi + 0.004, self.standoff_depth + 0.022)
        if self._contact and (z_f - self._contact_z) > 0.0025:
            self._contact = False
            self._stall_z_list.clear()
        if self._last_stall_z is not None and (self._last_stall_z - z_f) > 0.002:
            self._retries = 0
            self._last_stall_z = None

        pushing = stall_zone and fwd_cmd_prev > 1e-4 and v_fwd_est > 1e-4 and not self._contact
        if pushing and not pose_stale and not push_paused:
            if self._push_anchor_z is None:
                self._push_anchor_z = z_f
                self._push_m, self._stall_t = 0.0, 0.0
            if (self._push_anchor_z - z_f) >= self.stall_progress_m:
                self._push_anchor_z = z_f
                self._push_m, self._stall_t = 0.0, 0.0
                self._credit_base, self._credit_used, self._stall_z_ref = 0.0, 0.0, None
            else:
                d_push = v_fwd_est * dt
                slip = max(0.0, self._stall_z_ref - z_f) if self._stall_z_ref is not None else 0.0
                credit_avail = max(0.0, self._credit_base + slip - self._credit_used)
                if credit_avail > 0.0:
                    used = min(credit_avail, d_push)
                    self._credit_used += used
                    d_push -= used
                if d_push > 0.0:
                    self._push_m += d_push
                    self._stall_t += dt
        elif not pushing:
            self._push_anchor_z = None
            self._push_m, self._stall_t = 0.0, 0.0

        in_band = band_lo - 0.001 <= z_f <= band_hi
        lat_fits = lat_now <= max(self.lateral_tol_mm, self.petal_funnel_capture_mm(max(z_f, self.standoff_depth)) + 1.5)
        host_confirms = (
            (self.host_cable_hold and in_band and (lat_now <= self.lateral_tol_mm) and (fwd_cmd_prev > 1e-4 or self._push_m > 0.0005))
            or (host_verifying and in_band and (lat_meas <= self.lateral_tol_mm))
        )
        push_budget = min(self.max_push_m, self.stall_push_m * (1.0 + 0.5 * self._retries))
        stalled_soft = self._push_m >= push_budget and self._stall_t >= 0.3
        # When already centered (lat <= 4 mm) and within 6 mm above the [68, 78] mm mate band
        # (78 < Z <= 84 mm), push directly through petal friction instead of backing off & BLOCKED
        # on a brief 4.8 mm / 0.7 s cable-compliance pause. Real obstacles >= 85 mm still trigger BLOCKED.
        near_mate_seating = (not in_band) and (band_hi < z_f <= band_hi + 0.007) and (lat_now <= 5.0)
        if near_mate_seating:
            # Centred and only a few mm short of the [68, 78] mm mate band: never back off / BLOCK, push straight in.
            stalled_above_band = False
        else:
            stalled_above_band = self._push_m >= max(push_budget, 0.0048) and self._stall_t >= 0.70
        stalled_hard = (self._push_m >= self.max_push_m and self._stall_t >= self.stall_time_s) or (
            self._stall_t >= self.contact_time_s and self._push_m >= self.stall_push_m)
        repeated_same_depth_mate = (
            in_band
            and lat_now <= self.lateral_tol_mm
            and (stalled_soft or stalled_hard)
            and len(self._stall_z_list) >= 1
            and abs(z_f - self._stall_z_list[-1]) <= 0.0015
        )

        if not self._contact and ((in_band and lat_fits and (stalled_hard or host_confirms)) or repeated_same_depth_mate):
            self._contact, self._contact_z = True, z_f
            self._push_anchor_z = None
            self._push_m, self._stall_t = 0.0, 0.0
        elif not self._contact and ((stalled_above_band and not in_band) or (stalled_hard and in_band and not lat_fits)):
            self._stall_z_list.append(z_f)
            retreat = max(self.backoff_m, self._push_m)
            self._credit_base = max(0.0, retreat - self._push_m)
            self._credit_used = 0.0
            self._stall_z_ref = z_f
            self._push_anchor_z = None
            self._push_m, self._stall_t = 0.0, 0.0
            self._last_stall_z = z_f
            self._retries += 1
            self._backoff_left_m = retreat
            if self._retries > self.max_contact_retries:
                self._blocked = True
        if self._backoff_left_m > 0.0:
            self._backoff_left_m -= max(0.0, -fwd_cmd_prev) * dt

        r_cap = self.petal_funnel_capture_mm(z_now)
        r_entry = self.petal_funnel_capture_mm(self.petal_contact_m)
        if self._funnel_backoff:
            if z_now >= self.petal_contact_m + 0.004 or lat_now <= max(r_entry, 8.0):
                self._funnel_backoff = False
        elif z_now <= 0.105 and lat_now > 15.0 and not self._contact:
            self._funnel_backoff = True

        v_profile = self.forward_speed_profile(z_coast)
        special_fwd = True
        if self._blocked:
            phase = "BLOCKED"
            u_lqg[0] = -0.004 if self._backoff_left_m > 0.0 else 0.0
            u_lqg[1:] = 0.0
            u_nom[:] = u_lqg
            e_active[:] = 0.0
        elif self._contact:
            phase = "CONTACT"
            u_lqg[0] = 0.0
            u_nom[0] = 0.0
            if lat_meas <= self.lateral_tol_mm:
                u_lqg[:] = 0.0
                u_nom[:] = 0.0
                e_active[:] = 0.0
        elif self._backoff_left_m > 0.0:
            phase = "BACK_OFF_RETRY"
            u_lqg[0] = -0.004
            u_nom[0] = -0.004
        elif self._funnel_backoff:
            phase = "BACK_OFF_PETALS"
            u_lqg[0] = -0.004
            u_nom[0] = -0.004
        elif host_holding:
            phase = "HOST_LIMIT"
            u_lqg[0] = 0.0
            u_nom[0] = 0.0
        elif self.host_cable_hold:
            phase = "HOST_WINCH_HOLD"
            u_lqg[0] = 0.0
            u_nom[0] = 0.0
        elif z_now <= band_lo:
            phase = "STANDOFF_FLOOR"
            u_lqg[0] = 0.0
            u_nom[0] = 0.0
        else:
            special_fwd = False
            if z_now > self.petal_contact_m + 0.025:
                beta_funnel = float(np.clip((24.0 - lat_now) / 12.0, 0.0, 1.0))
            elif not in_funnel_zone:
                beta_funnel = float(np.clip((max(r_entry, self.lateral_tol_mm) + 1.5 - lat_now) / 4.0, 0.0, 1.0))
            else:
                funnel_lat_lim = max(r_entry - 0.5, self.lateral_tol_mm)
                beta_funnel = float(np.clip((funnel_lat_lim + 2.0 - lat_now) / 2.0, 0.0, 1.0))

            # Pause forward entry into petals while PBVS finishes leveling a severe initial tilt (> 4.5 deg)
            ee_max_tilt_d = max(abs(float(self.integrated_pose[4])), abs(float(self.integrated_pose[5])))
            if z_now <= self.petal_contact_m + 0.018 and ee_max_tilt_d > 4.5:
                beta_funnel *= float(np.clip((7.0 - ee_max_tilt_d) / 2.5, 0.0, 1.0))

            # IBVS forward depth LQR velocity bounded by terminal braking ceiling & seating floor
            v_ibvs_x = max(self.v_touch, self.k_fwd * max(0.0, e_x_now) + self.v_touch)
            v_fwd_raw = min(v_profile, max(v_ibvs_x, 0.85 * v_profile))
            u_nom[0] = beta_funnel * v_fwd_raw
            u_lqg[0] = float(np.clip(u_nom[0] + beta_funnel * self.k_bias * float(b_hat_6[0]), 0.0, v_profile))
            e_active[0] = beta_funnel * max(0.0, max(e_x_now, z_now - self.standoff_depth))
            cap_6[0] = beta_funnel * v_profile

            if near_mate_seating:
                # Firm straight-in seating push (6.0 mm/s along +X, with vy=vz=0 locked above) to
                # overcome final petal friction across the last 2-7 mm into [68, 78] mm without
                # pulling sideways onto the collar rim.
                v_seat = max(0.006, self.v_touch)
                u_nom[0] = v_seat
                u_lqg[0] = v_seat
                cap_6[0] = v_seat
                e_active[0] = max(0.002, z_now - self.standoff_depth)
                if self._push_m >= 0.022:
                    u_nom[0] = 0.0
                    u_lqg[0] = 0.0
                    e_active[0] = 0.0
                    cap_6[0] = 0.0
                phase = "SEATING"
            elif in_funnel_zone:
                phase = "FUNNEL"
            elif beta_funnel < 0.25:
                phase = "ALIGN_LATERAL"
            else:
                phase = "APPROACH"
        self._guidance_phase = phase

        # ---- Stage 4. Single Outer Lyapunov CLF Supervisor (R^6 at timestamp t) -----
        if pose_stale:
            u_clf = np.zeros(6, dtype=np.float64)
            self.last_lyap_v = 0.0
            self.last_lyap_vdot = 0.0
            self.last_lyap_projected = False
        elif special_fwd and u_lqg[0] < 0.0:
            # Preserve explicit retreat speed while supervising active lateral/attitude axes
            e_lat_att = e_active.copy()
            e_lat_att[0] = 0.0
            cap_sub = cap_6.copy()
            cap_sub[0] = 0.0
            u_sub, v_tot, vdot_tot, proj = self._supervise_6dof_lyapunov_clf(e_lat_att, u_lqg, u_nom, cap_sub, z_now)
            u_sub[0] = u_lqg[0]
            u_clf = u_sub
            self.last_lyap_v = v_tot
            self.last_lyap_vdot = vdot_tot
            self.last_lyap_projected = proj
        else:
            u_clf, v_tot, vdot_tot, proj = self._supervise_6dof_lyapunov_clf(e_active, u_lqg, u_nom, cap_6, z_now)
            if not special_fwd:
                u_clf[0] = float(np.clip(u_clf[0], 0.0, cap_6[0]))
            self.last_lyap_v = v_tot
            self.last_lyap_vdot = vdot_tot
            self.last_lyap_projected = proj

        # Vector-norm-preserving bounds & single scalar synchronized startup ramp (NO per-axis S-curve!)
        lin_norm = float(np.linalg.norm(u_clf[:3]))
        if lin_norm > self.max_v:
            u_clf[:3] *= self.max_v / lin_norm
        ang_norm = float(np.linalg.norm(u_clf[3:]))
        if ang_norm > self.max_w:
            u_clf[3:] *= self.max_w / ang_norm
        u_clf[3] = 0.0

        self._engage_ramp = min(1.0, self._engage_ramp + dt / self.engage_ramp_s)
        out = self._engage_ramp * u_clf
        v_body, w_body = out[:3].copy(), out[3:].copy()

        # ---- Stationary 3.5 s Stop-and-Monitor Docking Verification ------------------
        valid = 0.030 <= z_est <= 0.150
        reached = self._contact
        att_flush = (not use_pnp_att) or (max(yaw_dec, pitch_dec) <= self.att_dock_tol)
        z_in_strict_band = (band_lo - 0.001) <= z_est <= band_hi
        in_envelope = valid and self._contact and z_in_strict_band and lat_meas <= self.lateral_tol_mm and att_flush and not pose_stale

        new_docked = False
        if not self.is_docked:
            if not self._dock_verifying:
                if in_envelope:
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
                                f"[AXIS] Mate measurement hit (Z={z_est*1000:.1f}mm, lat={lat_meas:.1f}mm) "
                                f"-> Stopping & monitoring stationary for {self.dock_verify_time_s:.1f}s..."
                            )
                else:
                    self._docking_confirmed_frames = 0
            else:
                if pose_stale:
                    self._dock_verify_stale_s += dt
                    if self._dock_verify_stale_s >= 0.20:
                        print(f"[AXIS] Dock verification aborted (stale pose {self._dock_verify_stale_s:.2f}s) -> Resuming")
                        self._dock_verifying = False
                        self._dock_verify_elapsed_s = 0.0
                        self._dock_verify_anchor_z = None
                        self._dock_verify_stale_s = 0.0
                        self._contact = False
                        self._docking_confirmed_frames = 0
                else:
                    self._dock_verify_stale_s = 0.0
                    if self._dock_verify_anchor_z is None or z_est < self._dock_verify_anchor_z:
                        self._dock_verify_anchor_z = z_est
                    springback_m = z_est - self._dock_verify_anchor_z
                    z_mon_ok = valid and ((band_lo - 0.0015) <= z_est <= (band_hi + 0.0010))
                    no_springback = springback_m <= 0.0025
                    lat_mon_ok = lat_meas <= (self.lateral_tol_mm + 0.5)
                    if z_mon_ok and no_springback and lat_mon_ok and att_flush:
                        self._dock_verify_elapsed_s += dt
                        if self._dock_verify_elapsed_s >= self.dock_verify_time_s:
                            if z_in_strict_band and lat_meas <= self.lateral_tol_mm:
                                new_docked = True
                                self._dock_verifying = False
                            else:
                                self._dock_verifying = False
                                self._dock_verify_elapsed_s = 0.0
                                self._dock_verify_anchor_z = None
                                self._contact = False
                                self._docking_confirmed_frames = 0
                    else:
                        print(
                            f"[AXIS] Dock verification aborted at {self._dock_verify_elapsed_s:.2f}s/"
                            f"{self.dock_verify_time_s:.1f}s (Z={z_est*1000:.1f}mm, "
                            f"springback={springback_m*1000:+.1f}mm, lat={lat_meas:.1f}mm) -> Resuming approach"
                        )
                        self._dock_verifying = False
                        self._dock_verify_elapsed_s = 0.0
                        self._dock_verify_anchor_z = None
                        self._contact = False
                        self._stall_z_list.clear()
                        self._docking_confirmed_frames = 0

        if self._dock_verifying and not new_docked:
            v_body = np.zeros(3)
            w_body = np.zeros(3)
            self._guidance_phase = f"VERIFYING_DOCK ({self._dock_verify_elapsed_s:.1f}/{self.dock_verify_time_s:.1f}s)"

        z_latch_lo = max(0.030, band_lo - 0.004)
        z_latch_hi = band_hi + 0.004
        if new_docked or (self.is_docked and valid and (z_latch_lo <= z_est <= z_latch_hi) and lat_meas <= self.lateral_hold_mm):
            self.is_docked = True
        else:
            self.is_docked = False
        docked = self.is_docked
        if docked:
            v_body = np.zeros(3)
            w_body = np.zeros(3)
            self._guidance_phase = "DOCKED_HOLD"

        # ---- Bookkeeping -------------------------------------------------------------
        self._prev_v_body = v_body.copy()
        self._prev_w_body = w_body.copy()
        if self.host_workspace_limited:
            self._v_cam_cmd = np.zeros(6)
        else:
            self._v_cam_cmd = np.array([-v_body[1], -v_body[2], v_body[0], -w_body[1], -w_body[2], w_body[0]])
            if self.host_cable_hold and self._v_cam_cmd[2] > 0.0:
                self._v_cam_cmd[2] = 0.0
            self.integrated_pose[:3] += v_body * dt
            self.integrated_pose[3:] += np.degrees(w_body) * dt
        self.integrated_pose[:3] = np.clip(self.integrated_pose[:3], -0.140, 0.140)
        self.integrated_pose[3:5] = np.clip(self.integrated_pose[3:5], -15.0, 15.0)
        self.integrated_pose[5] = np.clip(self.integrated_pose[5], -15.0, 15.0)

        twist_out = np.zeros(6)
        twist_out[:3] = v_body
        twist_out[3:] = np.degrees(w_body)
        self.last_twist = twist_out
        self.last_wrench = self._v_cam_cmd.copy()

        if docked and not self.prev_docked:
            print("\n==================================================")
            print("  >>> [PARTITIONED-IBVS-PBVS-LQG-CLF] DOCKING ACHIEVED! <<<")
            print(f"  Standoff Z: {z_est * 1000:.1f} mm (mate plane {self.standoff_depth * 1000:.1f} mm, "
                  f"{'contact-confirmed' if self._contact else 'plane reached'})")
            print(f"  Lateral:    {lat_meas:.1f} mm (dx={dx_mm:+.1f}, dy={dy_mm:+.1f}; <= {self.lateral_tol_mm:.1f} mm)")
            print("==================================================\n")
        self.prev_docked = docked

        feats = detection.get("features_2d_in")
        if feats is None:
            feats = detection.get("features_2d")
        rms_px = 0.0
        if feats is not None and np.asarray(feats).shape == (4, 2):
            rms_px = float(np.sqrt(np.mean((np.asarray(feats, dtype=np.float64) - self.desired_features_in_px) ** 2)))

        vec = np.array([dx_mm, dy_mm, dz_mm])
        return twist_out, {
            "mode": self.current_mode, "track_scale": "AXIS", "w_blend": self.w_ibvs,
            "phi_fov": detection.get("phi_fov", 1.0), "fov_truncated": detection.get("fov_truncated", False),
            "s_star_px": self.desired_features_in_px, "s_curr_px": feats,
            "wrench_Fu": self._v_cam_cmd.copy(), "controller": "PARTITIONED-IBVS-PBVS-LQG-CLF",
            "ctrl_lambda": self.k_lat,
            "tracking_error_px": rms_px,
            "standoff_z_mm": z_est * 1000.0, "standoff_target_mm": self.standoff_depth * 1000.0,
            "standoff_tolerance_mm": self.standoff_tolerance_m * 1000.0,
            "standoff_delta_mm": (z_est - self.standoff_depth) * 1000.0,
            "standoff_in_tolerance": abs(z_est - self.standoff_depth) <= self.standoff_tolerance_m,
            "dist_x_mm": dx_mm, "dist_y_mm": dy_mm, "dist_z_mm": dz_mm, "dist_3d_mm": float(np.linalg.norm(vec)),
            "dist_vec_mm": vec, "distance_vector_mm": vec, "lateral_mm": lat_meas,
            "lateral_in_tolerance": lat_meas <= self.lateral_tol_mm,
            "dx_pred_mm": dx_now, "dy_pred_mm": dy_now, "z_pred_mm": z_now * 1000.0,
            "petal_funnel_mm": r_cap, "forward_speed_limit_mmps": v_profile * 1000.0,
            "yaw_rel_deg": math.degrees(yaw_rel_now) if yaw_m is not None else None,
            "pitch_rel_deg": math.degrees(pitch_rel_now) if pitch_m is not None else None,
            "roll_rel_deg": math.degrees(roll_rel_now) if roll_m is not None else None,
            "yaw_sigma_deg": sigma_deg, "yaw_trusted": trusted, "pitch_trusted": trusted and self.align_pitch,
            "att_flush": att_flush, "att_settled": sorted(self._att_settled),
            "align_axis": "", "hard_stop": self._contact, "contact": self._contact,
            "stall_retries": self._retries, "blocked": self._blocked,
            "advance_complete": reached or self._contact, "pose_stale": pose_stale,
            "measurement_age_ms": (current_time - t_meas) * 1000.0,
            "lateral_gate": 1.0, "docked": docked, "guidance_phase": self._guidance_phase,
            "sequential_1dof": False, "integrated_pose": self.integrated_pose.copy(),
            "estimated_bias": self.last_bias.copy(),
            "bias_trans_norm_mmps": float(np.linalg.norm(self.last_bias[:3]) * 1000.0),
            "bias_rot_norm_degps": float(np.linalg.norm(np.degrees(self.last_bias[3:]))),
            "ekf_innovation": self.last_ekf_innov,
            "lyapunov_V": self.last_lyap_v,
            "lyapunov_Vdot": self.last_lyap_vdot,
            "lyapunov_projected": self.last_lyap_projected,
            "lyapunov_clf_active": self.lyapunov_clf,
            "target_detected": True,
        }
