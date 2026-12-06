"""
config.py  --  Central Object-Oriented Configuration for the 8-Cable 6-DOF CDPR.

Provides:
    • CDPRConfig  --  Strongly-typed, encapsulated dataclass defining all physical,
                      geometric, control, actuator, safety, and communication parameters.
    • Default singleton instance  `DEFAULT_CONFIG`
    • Backward-compatible module-level constants for existing scripts.

All physical dimensions use **meters (m)** internally in the Python host for SI physics.
GUI labels and diagnostics convert to **millimeters (mm)** and **degrees (deg)** for display.

As-Built Physical Assembly Reference (2026):
    Frame anchor-to-anchor side : S = 0.320 m (320 mm)  [Hx = Hy = Hz = 0.160 m]
    End-effector geometry       : 180 x 80 x 78 mm     [sx = 90, sy = 40, sz = 39 mm]
    Payload mass                : m = 0.535 kg (535 grams)
    Skelton Prestress bounds    : 5.0 N <= T_i <= 50.0 N
    Routing                     : Straight-line uncrossed (corner-to-corner)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class CDPRConfig:
    """
    Encapsulated, immutable configuration for the 8-cable 6-DOF CDPR system.
    """

    # ── 1. Physical Dimensions (meters) ──────────────────────────────────────
    frame_side_m: float = 0.320          # Anchor-to-anchor cubic frame side length (m) (320 mm)
    ee_width_m:   float = 0.180          # End-effector width  sx * 2 (m) (180 mm)
    ee_depth_m:   float = 0.080          # End-effector depth  sy * 2 (m) (80 mm)
    ee_height_m:  float = 0.078          # End-effector height sz * 2 (m) (78 mm)

    # ── 2. Structural & Dynamics Parameters ──────────────────────────────────
    # End-effector payload mass breakdown (total 535 grams = 0.535 kg):
    # - Base frame: 180 g (centered at 0, 0, 0)
    # - HP w300 webcam (half-body removed): 60 g (span X=[-70, -45] mm, center X=-57.5 mm, Z=-25 mm)
    # - Jetson Orin Nano: 176 g (span X=[-35, +65] mm, center X=+15 mm, Z=-10 mm)
    # - Pillar fake counterweights: 104 g total attached to left (-80 mm) and right (+80 mm) pillars
    # - Webcam USB cable (tied to right longer face): ~15 g (X=+85 mm, Z=-10 mm)
    payload_mass_kg: float = 0.535       # End-effector platform mass m (kg) (535 grams)
    gravity_mps2:    float = 9.81        # Gravitational acceleration g (m/s²)
    # Centre-of-Mass offset from geometric centre of end-effector (body frame, meters).
    # Accounts for asymmetric payload (webcam, Jetson, pillars, counterweights, cable drag).
    # Positive X = toward M5/M6/M7/M8 (right), Positive Y = toward M1/M4/M6/M8 (front),
    # Negative Z = below geometric centre (components on bottom face).
    com_offset_body_m: np.ndarray = field(
        default_factory=lambda: np.array([0.00087, 0.0, -0.00637], dtype=np.float64)
    )
    # Principal moments of inertia for updated 180x80x78 mm end-effector (m=0.535 kg)
    # Computed via parallel-axis theorem accounting for off-centre components:
    # I_xx = 2.221e-4 kg·m² (roll), I_yy = 1.624e-3 kg·m² (pitch), I_zz = 1.594e-3 kg·m² (yaw)
    inertia_tensor_kgm2: np.ndarray = field(
        default_factory=lambda: np.diag([
            2.221e-4,  # I_xx (roll):  0.000222 kg·m²
            1.624e-3,  # I_yy (pitch): 0.001624 kg·m²
            1.594e-3,  # I_zz (yaw):   0.001594 kg·m²
        ]).astype(np.float64)
    )

    # ── 3. Actuator & Spool Parameters ───────────────────────────────────────
    cable_stiffness_npm: float = 10000.0  # k_effective (N/m) — matches physical 10 N/mm series springs in pulley mechanism
    spool_radius_m:      float = 0.025   # r_pulley (m) (25 mm, pulley diameter = 50 mm)
    encoder_ppr:         int   = 600     # Pulses per revolution (optical 2-phase)
    encoder_cpr:         int   = 2400    # Counts per rev (4x quadrature decoding)
    # Encoder polarities (Top: +1.0 because spooled out gives +ticks; Bottom: -1.0 because spooled out gives -ticks)
    encoder_polarity_map: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    )
    # Encoder tick scale: M1-M6 (TIM 4x=2400CPR) = 1.0, M7-M8 (LPTIM 2x=1200CPR) = 2.0
    encoder_scale_map: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float64)
    )
    motor_rpm:           float = 23.0    # JGY370 DC worm-gear motor rated RPM
    num_cables:          int   = 8       # Number of cables / actuator axes

    # ── 3b. Mirrored 1-DOF Swivel-Pulley Mechanism Geometry (As-Built CAD) ───
    # Each corner outlet swivels freely around a vertical shaft at radial arm R_arm = 85 mm
    # to the exit sheave centre (diameter 43 mm -> r_sheave = 21.5 mm). Top mechanisms exit
    # from the bottom perimeter (6 o'clock at +H = +160 mm); bottom mechanisms are mirrored
    # vertically and exit from the top perimeter (12 o'clock at -H = -160 mm).
    use_swivel_pulleys:         bool  = True    # True = exact 1-DOF swivel + 43 mm mirrored sheave kinematics
    swivel_arm_length_m:        float = 0.085   # R_arm: horizontal spin-axis to exit-pulley centre (85.0 mm)
    pulley_radius_m:            float = 0.0215  # r_sheave: exit pulley groove radius (43.0 / 2 = 21.5 mm)
    pulley_mirrored_top_bottom: bool  = True    # Bottom 4 pulley assemblies mirrored vertically vs top 4

    # ── 4. Skelton Tensegrity & Safety Limits ────────────────────────────────
    tension_min_n:      float = 5.0      # Absolute minimum safety tension (N) (prevents slack)
    prestress_min_n:    float = 9.0      # Nominal static equilibrium prestress lower bound (N) (provides +/-4N headroom for pure 6-DOF torque)
    tension_max_n:      float = 50.0     # Maximum motor tension (N) (hardware limit)
    tension_warn_n:     float = 45.0     # High-tension warning threshold (N)
    z_safety_floor_m:   float = -0.320   # Emergency stop boundary if Pz drops below this (m)

    # ── 5. LQR Optimal Control Tuning Weights ────────────────────────────────
    q_pos:     float = 2000.0            # Position error penalty (states 0-2) — firm translation tracking
    q_ori:     float = 250.0             # Orientation error penalty (states 3-5) — balanced to prevent tension saturation & spring breakdown
    q_vel:     float = 30.0              # Linear velocity error penalty (states 6-8)
    q_angv:    float = 15.0              # Angular velocity error penalty (states 9-11)
    r_tension: float = 0.03              # Control effort penalty (per cable) — smooth actuator demands

    # ── 6. Serial & Control Timing ───────────────────────────────────────────
    serial_baud:     int   = 115200      # Baud rate (115200 or 921600)
    serial_port_win: str   = "COM3"      # Default Windows COM port
    serial_port_lin: str   = "/dev/ttyACM0"  # Default Linux device node
    serial_timeout_s: float = 0.01       # Read/write timeout (s)
    control_rate_hz: int   = 50          # Host LQR control loop frequency (Hz)

    # ── 7. Hardware Assembly Startup & Calibration Homing ────────────────────
    floor_rest_z_m:        float = -0.121  # Initial resting altitude: bottom face (-160mm) + payload sz (39mm) = -121mm
    base_length_top_m:     float = 0.27904 # Ideal geometric resting length for top motors (279.04 mm)
    base_length_bottom_m:  float = 0.13892 # Ideal geometric resting length for bottom motors (138.92 mm)
    homing_duration_s:     float = 6.0     # S-curve cosine lift-off transition duration (s) (paced for 23 RPM motor lifting)
    homing_pretension_s:   float = 1.0     # Duration to establish initial positive cable tension (s)

    # ── 8. Gamepad / Dual-Joystick Input Configuration ───────────────────────
    gamepad_deadzone:               float = 0.12   # Deadzone threshold for analog sticks (12% deadband)
    gamepad_max_trans_speed_mps:    float = 0.035  # Max translation speed (m/s) (35 mm/s for smooth controllable jog)
    gamepad_max_rot_speed_radps:    float = 0.260  # Max rotation speed (rad/s) (~15 deg/s)
    gamepad_turbo_multiplier:       float = 2.0    # Speed multiplier when RB (Right Bumper) is held
    gamepad_precision_multiplier:   float = 0.25   # Speed multiplier when LB (Left Bumper) is held
    gamepad_pos_limit_m:            float = 0.100  # Max soft workspace translation bound from origin (m)
    gamepad_angle_limit_rad:        float = 0.523  # Max soft attitude angle bound (rad) (30 deg)

    # ── 9. IBVS Vision Docking Configuration ─────────────────────────────────
    ibvs_listen_port:               int   = 5005    # UDP port receiving IBVS twist commands from Jetson
    ibvs_telemetry_port:            int   = 5006    # UDP port to send CDPR telemetry back to Jetson
    ibvs_fcc_ip:                    str   = "192.168.55.1"  # Jetson Orin Nano IP (USB gadget default)
    ibvs_watchdog_timeout_s:        float = 0.5     # Link-loss timeout before auto HOLD_POSE (s)
    ibvs_max_linear_vel_mps:        float = 0.035   # Safety cap: max 35 mm/s linear velocity
    ibvs_max_angular_vel_degps:     float = 15.0    # Safety cap: max 15 deg/s angular velocity
    max_yaw_deg:                    float = 10.0    # Attitude limit on yaw (10.0 deg)
    max_tilt_deg:                   float = 10.0    # Attitude limit on roll / pitch (10.0 deg)
    ibvs_pos_limit_m:               float = 0.140   # Extended soft workspace translation bound for docking approach (140 mm; +5 mm workspace tolerance).
                                                    # NOTE: not the binding limit. With T in [5, 45] N the wrench-feasible
                                                    # workspace is only about +/-50 mm in X and Y (+100 / -110 mm in Z), so every
                                                    # IBVS target pose is additionally checked by IBVSBridgeAdapter._pose_wrench_feasible.
    ibvs_cmd_stale_s:               float = 0.15    # Zero the IBVS twist if no new FCC packet within this (s), well before the 0.5 s watchdog
    ibvs_tension_margin_n:          float = 1.0     # Required tension slack inside [tension_min_n, tension_warn_n] for an IBVS target pose (N)
    ibvs_cable_lag_hold_m:          float = 0.006   # Block IBVS forward advance when a winch lags its command by > 6 mm more than at TRACKING
                                                    # start AND has not turned (< 1 mm) in 0.3 s (or lags > 15 mm regardless)
    ibvs_cable_lag_release_m:       float = 0.003   # ...and release once that lag growth is back below 3 mm
    ibvs_workspace_pos_tol_m:       float = 0.020   # Open-loop pose & 10 N/mm spring-compliance tolerance (20 mm = 15 mm + 5 mm workspace limit tolerance)
    ibvs_workspace_x_tol_m:         float = 0.005   # Extra +5 mm workspace limit tolerance on ArUco-anchored X wrench evaluation
    ibvs_aruco_mate_x_m:            float = 0.038   # Physical +X pose (m) of mated EE relative to frame centre when ArUco Z == docked_standoff_distance_m
    ibvs_max_unmatched_travel_m:    float = 0.045   # Max open-loop +X winch travel allowed beyond optical ArUco Z progress (45 mm mid-air snag guard)
    search_yaw_amplitude_deg:       float = 0.0     # Disabled: Zero search sweep (assume target in FOV, hold stationary)
    search_pitch_amplitude_deg:     float = 0.0     # Disabled: Zero search sweep (assume target in FOV, hold stationary)
    search_frequency_hz:            float = 0.05    # Search oscillation frequency (unused when amplitude is 0)
    search_angular_speed_degps:     float = 0.0     # Disabled: Zero rotation speed when target is not detected
    ibvs_acquire_stabilize_s:       float = 0.5     # Hold time after first target detection before tracking (s)
    ibvs_target_lost_grace_s:       float = 0.35    # Brief camera-dropout grace window (s) before dropping TRACKING -> SEARCHING
    axis_max_yaw_deg:               float = 3.0     # Max yaw excursion (deg) in AXIS mode (prevents 20mm IPPE mirror flip from wedging collar)
    axis_max_tilt_deg:              float = 3.0     # Max pitch excursion (deg) in AXIS mode (prevents close-range petal shadow pitch runaway)

    # ── 10. Docking Port & Camera Mechanical Offset Model (As-Built CAD) ─────
    # End-Effector size: 180 mm (width X) x 80 mm (depth Y) x 78 mm (height Z)
    # Docking Ring CAD: 90 mm OD, 80 mm ID (5 mm wall), 40 mm total extrusion:
    #   - 20 mm cylindrical base collar + 3 symmetric 20 mm guiding petals (120 deg apart)
    #   - Petals folded inwards at 45 deg; EE & target rings intermesh with ~0.1 mm clearance
    # Camera is mounted inside the EE; optical axis points along the docking face
    camera_lens_to_face_m:          float = 0.023   # Distance from camera lens to outer EE face (23 mm)
    docking_ring_outer_diam_m:      float = 0.090   # Docking collar outer diameter (90 mm, R_out = 45 mm)
    docking_ring_inner_diam_m:      float = 0.080   # Docking collar inner bore diameter (80 mm, R_in = 40 mm)
    docking_port_base_m:            float = 0.021   # EE docking port base collar + mount (20-21 mm)
    docking_port_petals_m:          float = 0.040   # EE docking port total extension incl. 20 mm petals (40 mm)
    docking_petal_height_m:         float = 0.020   # Guiding petal height folded inwards (20 mm)
    docking_petal_count:            int   = 3       # 3 symmetric intermeshing guiding petals per port (120 deg)
    docking_petal_angle_deg:        float = 45.0    # Inward petal fold angle (45 deg conical funnel)
    docking_mate_clearance_m:       float = 0.0001  # Coaxial ring-to-petal seating clearance at hard mate (0.1 mm)
    target_port_base_m:             float = 0.021   # Target docking port base collar + mount (20-21 mm)
    target_port_petals_m:           float = 0.040   # Target docking port total extension incl. petals (40 mm)
    docked_standoff_distance_m:     float = 0.073   # Measured distance from camera lens to ArUco when physically mated (72.03 mm cam body + recessed lens = 73.0 mm)
    docked_standoff_tolerance_m:    float = 0.005   # Standoff tolerance band (+/- 5.0 mm = 68..78 mm for IBVS)
    axis_standoff_tolerance_m:      float = 0.005   # Contact-confirmed mate band for AXIS (+/- 5.0 mm = 68..78 mm)
    ibvs_dock_verify_hold_s:        float = 3.5     # Stationary stop-and-monitor hold duration (s) before confirming DOCKED
    petal_engagement_distance_m:    float = 0.103   # Distance from lens to target when 40 mm petals first overlap (103 mm)
    docked_lateral_tolerance_m:     float = 0.007   # Max lateral offset to CONFIRM docking (7.0 mm; +2 mm widened)
    docked_lateral_hold_m:          float = 0.010   # Max lateral offset allowed while staying in forward approach / docked hold (10.0 mm)
    ibvs_align_done_m:              float = 0.0022  # Per-axis alignment deadband (+/- 2.2 mm) to commit straight to slide-in
    ibvs_slide_in_tol_m:            float = 0.0035  # Radial offset (3.5 mm) inside which 45 deg petals smoothly funnel EE in
    ibvs_petal_tension_margin_n:    float = 0.35    # Cable slack margin (N) inside engaged petals (keeps T in [5.35, 44.65] N)
    ibvs_sequential_1dof:           bool  = False   # Default False: execute full 6-DOF twist [vx, vy, vz, wx, wy, wz] simultaneously at time t
    ibvs_x_override_limit_m:        float = 0.055   # When horizontally aligned, allow +X forward advance up to +55 mm (+5 mm workspace tolerance) past WORKSPACE_LIMIT
    ibvs_x_override_lateral_tol_m:  float = 0.008   # Horizontal alignment threshold (8 mm) to allow +X forward advance past WORKSPACE_LIMIT

    # ── Derived & Helper Properties ──────────────────────────────────────────

    @property
    def control_dt(self) -> float:
        """Control loop sampling interval (s)."""
        return 1.0 / self.control_rate_hz

    @property
    def half_side(self) -> float:
        """Half of frame side length H = S / 2 (m)."""
        return self.frame_side_m / 2.0

    @property
    def sx(self) -> float:
        """Payload half-width sx = ee_width / 2 (m)."""
        return self.ee_width_m / 2.0

    @property
    def sy(self) -> float:
        """Payload half-depth sy = ee_depth / 2 (m)."""
        return self.ee_depth_m / 2.0

    @property
    def sz(self) -> float:
        """Payload half-height sz = ee_height / 2 (m)."""
        return self.ee_height_m / 2.0

    @property
    def meters_per_tick(self) -> float:
        """Linear cable displacement per encoder tick (m/tick)."""
        return (2.0 * np.pi * self.spool_radius_m) / self.encoder_cpr

    @property
    def mm_per_tick(self) -> float:
        """Linear cable displacement per encoder tick in millimeters (mm/tick)."""
        return self.meters_per_tick * 1000.0

    @property
    def max_cable_speed_mps(self) -> float:
        """Maximum physical cable retraction/deployment speed (m/s)."""
        return self.motor_rpm * 2.0 * np.pi * self.spool_radius_m / 60.0

    @property
    def max_cable_speed_mmps(self) -> float:
        """Maximum cable speed in mm/s."""
        return self.max_cable_speed_mps * 1000.0

    @property
    def gravity_wrench(self) -> np.ndarray:
        """
        Static gravity wrench vector about the geometric centre, including
        torque from centre-of-mass offset.

        With CoM at offset d = [dx, dy, dz] from geometric centre:
            Force  = [0, 0, -m*g]
            Torque = d x F_gravity = [dx, dy, dz] x [0, 0, -m*g]
                   = [-m*g*dy, m*g*dx, 0]

        Returns [Fx, Fy, Fz, Tau_x, Tau_y, Tau_z] in N and N*m.
        """
        mg = self.payload_mass_kg * self.gravity_mps2
        d = self.com_offset_body_m
        return np.array([
            0.0, 0.0, -mg,
            -mg * d[1],   # Torque about X-axis from Y-offset
             mg * d[0],   # Torque about Y-axis from X-offset
            0.0
        ], dtype=np.float64)

    @property
    def base_lengths_m(self) -> np.ndarray:
        """
        Ideal physical resting cable lengths [m] for Motors 1..8 (payload on ground):
        Top motors (M1, M2, M5, M6): 279.04 mm (0.27904 m)
        Bottom motors (M3, M4, M7, M8): 138.92 mm (0.13892 m)
        """
        return np.array([
            self.base_length_top_m,    # M1 (Top FL)
            self.base_length_top_m,    # M2 (Top BL)
            self.base_length_bottom_m, # M3 (Bot BL)
            self.base_length_bottom_m, # M4 (Bot FL)
            self.base_length_top_m,    # M5 (Top BR)
            self.base_length_top_m,    # M6 (Top FR)
            self.base_length_bottom_m, # M7 (Bot BR)
            self.base_length_bottom_m  # M8 (Bot FR)
        ], dtype=np.float64)

    @property
    def base_lengths_mm(self) -> np.ndarray:
        """Calibrated resting cable lengths in millimeters (mm)."""
        return self.base_lengths_m * 1000.0

    # ── Geometry Generation Methods ──────────────────────────────────────────

    def generate_anchor_points(self) -> np.ndarray:
        """
        Generate the 8x3 Anchor Points matrix A in meters matching physical motor layout (Motors 1..8):
            M1 (idx 0): Top Front-Left   [-H, +H, +H]
            M2 (idx 1): Top Back-Left    [-H, -H, +H]
            M3 (idx 2): Bottom Back-Left [-H, -H, -H]
            M4 (idx 3): Bottom Front-Left[-H, +H, -H]
            M5 (idx 4): Top Back-Right   [+H, -H, +H]
            M6 (idx 5): Top Front-Right  [+H, +H, +H]
            M7 (idx 6): Bottom Back-Right[+H, -H, -H]
            M8 (idx 7): Bottom Front-Right[+H, +H, -H]
        """
        H = self.half_side
        return np.array([
            [-H,  H,  H],   # Motor 1: Top front-left  (-x, +y, +z)
            [-H, -H,  H],   # Motor 2: Top back-left   (-x, -y, +z)
            [-H, -H, -H],   # Motor 3: Bottom back-left(-x, -y, -z)
            [-H,  H, -H],   # Motor 4: Bottom front-left(-x, +y, -z)
            [ H, -H,  H],   # Motor 5: Top back-right  (+x, -y, +z)
            [ H,  H,  H],   # Motor 6: Top front-right (+x, +y, +z)
            [ H, -H, -H],   # Motor 7: Bottom back-right(+x, -y, -z)
            [ H,  H, -H],   # Motor 8: Bottom front-right(+x, +y, -z)
        ], dtype=np.float64)

    def generate_swivel_axes(self) -> np.ndarray:
        """
        Generate the (8, 3) swivel-pulley reference coordinates [x_swivel, y_swivel, z_pulley_center] (m).

        When the 8 swivel arms (R_arm = 85 mm) point inward along the 45-deg frame diagonals,
        the exit pulley reference perimeter points form the 320 x 320 x 320 mm (+/-H) box:
          - Vertical spin axes sit at x_s = +/- (H + R_arm / sqrt(2)), y_s = +/- (H + R_arm / sqrt(2)).
          - Top pulley centres sit at z_c = +(H + r_sheave) so their 6 o'clock perimeter is at +H.
          - Mirrored bottom pulley centres sit at z_c = -(H + r_sheave) so their 12 o'clock perimeter is at -H.
        """
        H = self.half_side
        r_arm = self.swivel_arm_length_m
        r_p = self.pulley_radius_m
        xy_s = H + r_arm / np.sqrt(2.0)
        z_top = H + r_p
        z_bot = -(H + r_p) if self.pulley_mirrored_top_bottom else (-H + r_p)
        return np.array([
            [-xy_s,  xy_s, z_top],   # Motor 1: Top front-left
            [-xy_s, -xy_s, z_top],   # Motor 2: Top back-left
            [-xy_s, -xy_s, z_bot],   # Motor 3: Bottom back-left
            [-xy_s,  xy_s, z_bot],   # Motor 4: Bottom front-left
            [ xy_s, -xy_s, z_top],   # Motor 5: Top back-right
            [ xy_s,  xy_s, z_top],   # Motor 6: Top front-right
            [ xy_s, -xy_s, z_bot],   # Motor 7: Bottom back-right
            [ xy_s,  xy_s, z_bot],   # Motor 8: Bottom front-right
        ], dtype=np.float64)

    def generate_ee_local_points(self) -> np.ndarray:
        """
        Generate the 8x3 End-Effector attachment points E_local in body frame (meters).
        Straight-line non-crossed cuboid routing matching physical Motors 1..8:
            M1 (idx 0): Top Front-Left   [-sx, +sy, +sz]
            M2 (idx 1): Top Back-Left    [-sx, -sy, +sz]
            M3 (idx 2): Bottom Back-Left [-sx, -sy, -sz]
            M4 (idx 3): Bottom Front-Left[-sx, +sy, -sz]
            M5 (idx 4): Top Back-Right   [+sx, -sy, +sz]
            M6 (idx 5): Top Front-Right  [+sx, +sy, +sz]
            M7 (idx 6): Bottom Back-Right[+sx, -sy, -sz]
            M8 (idx 7): Bottom Front-Right[+sx, +sy, -sz]
        """
        sx, sy, sz = self.sx, self.sy, self.sz
        return np.array([
            [-sx,  sy,  sz],   # Motor 1: Top front-left
            [-sx, -sy,  sz],   # Motor 2: Top back-left
            [-sx, -sy, -sz],   # Motor 3: Bottom back-left
            [-sx,  sy, -sz],   # Motor 4: Bottom front-left
            [ sx, -sy,  sz],   # Motor 5: Top back-right
            [ sx,  sy,  sz],   # Motor 6: Top front-right
            [ sx, -sy, -sz],   # Motor 7: Bottom back-right
            [ sx,  sy, -sz],   # Motor 8: Bottom front-right
        ], dtype=np.float64)

    def petal_funnel_capture_m(self, standoff_z_m: float) -> float:
        """
        Compute the 3D omnidirectional passive radial capture radius (m) of the
        80 mm ID / 90 mm OD docking collar with N inward-folded guiding petals:
          - Each petal of height L_p (20 mm) folded inwards at theta_p (45 deg) projects
            radially inward by L_p * sin(theta_p) (~14.14 mm), discounted by the discrete
            N-petal chord factor cos(pi / N) (0.5 for 3 petals -> ~7.07 mm 360-deg capture).
          - From initial petal overlap (103 mm) down to hard mate (65 mm), the 45 deg ramp
            funnels lateral residual linearly down to docking_mate_clearance_m (0.1 mm).
        """
        r_single = self.docking_petal_height_m * np.sin(np.radians(self.docking_petal_angle_deg))
        chord_factor = float(np.cos(np.pi / max(3, int(self.docking_petal_count))))
        r_entry_max = r_single * chord_factor
        axial_rem = max(0.0, float(standoff_z_m) - self.docked_standoff_distance_m)
        slope = float(np.tan(np.radians(self.docking_petal_angle_deg)))
        return float(min(r_entry_max, self.docking_mate_clearance_m + slope * axial_rem))


# ═══════════════════════════════════════════════════════════════════════════════
#  Default Configuration Singleton & Backward Compatibility Constants
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_CONFIG = CDPRConfig()

FRAME_SIDE          = DEFAULT_CONFIG.frame_side_m
EE_WIDTH            = DEFAULT_CONFIG.ee_width_m
EE_DEPTH            = DEFAULT_CONFIG.ee_depth_m
EE_HEIGHT           = DEFAULT_CONFIG.ee_height_m

PAYLOAD_MASS        = DEFAULT_CONFIG.payload_mass_kg
GRAVITY             = DEFAULT_CONFIG.gravity_mps2
INERTIA_TENSOR      = DEFAULT_CONFIG.inertia_tensor_kgm2

CABLE_STIFFNESS     = DEFAULT_CONFIG.cable_stiffness_npm
SPOOL_RADIUS        = DEFAULT_CONFIG.spool_radius_m
ENCODER_PPR         = DEFAULT_CONFIG.encoder_ppr
ENCODER_CPR         = DEFAULT_CONFIG.encoder_cpr
MOTOR_RPM           = DEFAULT_CONFIG.motor_rpm
NUM_CABLES          = DEFAULT_CONFIG.num_cables

MM_PER_TICK         = DEFAULT_CONFIG.meters_per_tick
MAX_CABLE_SPEED_MS  = DEFAULT_CONFIG.max_cable_speed_mps
MAX_CABLE_SPEED_MMPS = DEFAULT_CONFIG.max_cable_speed_mmps

ANCHOR_POINTS       = DEFAULT_CONFIG.generate_anchor_points()
E_LOCAL             = DEFAULT_CONFIG.generate_ee_local_points()

F_GRAVITY           = DEFAULT_CONFIG.gravity_wrench

Q_POS               = DEFAULT_CONFIG.q_pos
Q_ORI               = DEFAULT_CONFIG.q_ori
Q_VEL               = DEFAULT_CONFIG.q_vel
Q_ANGV              = DEFAULT_CONFIG.q_angv
R_TENSION           = DEFAULT_CONFIG.r_tension

T_MIN               = DEFAULT_CONFIG.tension_min_n
PRESTRESS_MIN       = DEFAULT_CONFIG.prestress_min_n
T_MAX               = DEFAULT_CONFIG.tension_max_n
T_WARN              = DEFAULT_CONFIG.tension_warn_n

Z_SAFETY_FLOOR      = DEFAULT_CONFIG.z_safety_floor_m

SERIAL_BAUD         = DEFAULT_CONFIG.serial_baud
SERIAL_PORT_WIN     = DEFAULT_CONFIG.serial_port_win
SERIAL_PORT_LIN     = DEFAULT_CONFIG.serial_port_lin
SERIAL_TIMEOUT      = DEFAULT_CONFIG.serial_timeout_s

CONTROL_RATE_HZ     = DEFAULT_CONFIG.control_rate_hz
CONTROL_DT          = DEFAULT_CONFIG.control_dt
