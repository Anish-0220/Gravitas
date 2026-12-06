# GRAVITAS & IBVS Testbed: Complete System Architecture & FCC Interface Specification

**System Name**: GRAVITAS (Ground-based Robotic Actuation & Virtual Zero-g Integrated Tensioned Actuator Satellite)  
**Mission Application**: Autonomous Satellite Proximity Operations & Docking (Decoupled Per-Axis PBVS `AXIS` & Image-Based Visual Servoing `LQG/LQR/PID/ESO`)  
**Rig Architecture**: 8-Cable 6-DOF Cable-Driven Parallel Robot (CDPR) — Straight-Line Non-Crossed Geometry with Mirrored 1-DOF Swivel-Pulley Outlets  
**Version**: 2.0 (Current As-Built Hardware Release)  
**Date**: November 2026  

---

## 1. System Overview & Concept of Operations

### 1.1 Mission Context
The GRAVITAS testbed is a high-precision 6-Degree-of-Freedom (6-DOF) Cable-Driven Parallel Robot designed to emulate on-orbit zero-gravity satellite proximity operations, inspection, and autonomous docking maneuvers in a laboratory environment.

The physical end-effector suspended inside the rig represents a **Chaser Satellite / Inspection Probe**. An onboard companion computer—the **Flight Control Computer (FCC)** running on an **NVIDIA Jetson Nano**—executes real-time Computer Vision and Image-Based Visual Servoing (IBVS) algorithms. 

The Jetson Nano tracks visual features (e.g. an optical docking port, visual target pattern, or ArUco/fiducial markers) on a target spacecraft, calculates the required relative spatial correction, and commands the GRAVITAS testbed to dynamically move the satellite into alignment.

### 1.2 Multi-Tier System Hierarchy

```
+-------------------------------------------------------------------------+
|                  TESTING SATELLITE (PAYLOAD & SENSORS)                  |
|                                                                         |
|   +-----------------------------------------------------------------+   |
|   |         Flight Control Computer (FCC) - NVIDIA Jetson Nano      |   |
|   |   - Monocular / Stereo Camera Capture                           |   |
|   |   - IBVS Feature Extraction & Image Jacobian L_e Calculation    |   |
|   |   - Guidance & Navigation Control (GNC) Pose/Twist Generation   |   |
|   +-----------------------------------------------------------------+   |
+------------------------------------|------------------------------------+
                                     |  Command & Telemetry Interface
                                     |  (UDP / Socket / ROS / Serial)
+------------------------------------v------------------------------------+
|                GRAVITAS HOST PC CONTROLLER (PYTHON RUNNER)              |
|                                                                         |
|   - 50 Hz Real-Time Control & Dynamic Coordinator                       |
|   - Spatial Kinematics & Structure Wrench Matrix W(P, R)                |
|   - 12-State 6-DOF Linear Quadratic Regulator (LQR)                     |
|   - Skelton Prestress Tension Optimizer (5.0 N <= T_i <= 50.0 N)        |
|   - Cable Elasticity & Spring Compliance Compensation                   |
|   - Safety Watchdog, Workspace Clamping, & Flight Recorder              |
+------------------------------------|------------------------------------+
                                     |  Bidirectional Serial (115200 baud)
                                     |  Target Lengths L: & Encoder Ticks
+------------------------------------v------------------------------------+
|             EMBEDDED ACTUATOR CONTROLLER (STM32 NUCLEO-144)             |
|                                                                         |
|   - STM32H7 Microcontroller @ 280 MHz (100 Hz Control Loop)             |
|   - I2C PCA9685 16-Channel 12-bit PWM Controller (200 Hz Carrier)       |
|   - 8x High-Power BTS7960 H-Bridge Motor Drivers (13.34V Tuned Rail)    |
|   - 8x Hardware Quadrature Timers (600 PPR / 2400 CPR Encoders)         |
|   - Closed-Loop Individual Cable Length Tracking (P-Control + Deadband) |
|   - 8x 23 RPM JGY370 DC Worm-Gear Winch Actuators                       |
+-------------------------------------------------------------------------+
```

---

## 2. Complete Physical & Hardware Specifications

### 2.1 Mechanical Rig & Active Geometry
- **Outer Rig Frame**: 500 mm x 500 mm x 500 mm cubic structure constructed from rigid aluminum extrusion.
- **Active Actuator Anchor Span (Frame S)**: 320 mm x 320 mm x 320 mm (pulley exit to pulley exit at 45 deg inward alignment).
  - Nominal half-span: Hx = 160 mm, Hy = 160 mm, Hz = 160 mm.
- **Mirrored 1-DOF Swivel-Pulley Mechanism**:
  - Each of the 8 corner outlets swivels freely around a fixed vertical spin shaft located at `x_s = +/- (160 + 85 / sqrt(2)) = +/- 220.10 mm`, `y_s = +/- 220.10 mm`.
  - Horizontal swivel arm length (spin axis to exit-sheave centre): `R_arm = 85.0 mm` (`0.085 m`).
  - Exit pulley diameter: `43.0 mm` (`r_sheave = 21.5 mm` / `0.0215 m`).
  - Top 4 mechanisms (`M1, M2, M5, M6`): cable wraps underneath the exit sheave and exits from the bottom perimeter (6 o'clock at `+160.0 mm`, sheave centre at `z_c = +181.5 mm`).
  - Bottom 4 mechanisms (`M3, M4, M7, M8`): vertically mirrored — cable wraps over the exit sheave and exits from the top perimeter (12 o'clock at `-160.0 mm`, sheave centre at `z_c = -181.5 mm`).
  - Inline extension spring mechanism provides ~`10.0 N/mm` (`10,000 N/m`) compliance to prevent cable snapping and maintain positive tension.
- **Cable Routing Topology**: Straight-line, uncrossed corner-to-corner configuration. Each winch motor located at a corner of the frame connects directly to the corresponding corner of the end-effector.
- **Cables**: High-tensile, low-friction Nipstone rigid braided nylon cables (negligible longitudinal stretching under operating tensions).
- **Winch Drums / Spools**: Precision grooved spools with radius r = 25.0 mm (pulley diameter = 50.0 mm).

### 2.2 Actuation & Motor Drive System
- **Motors**: 8x JGY370 12V DC worm-gear motors.
  - Rated Speed: 23 RPM at nominal voltage.
  - Maximum linear cable speed: v_max = (23 * 2 * pi * 0.025) / 60 = 0.0602 m/s (60.2 mm/s).
  - High gear-ratio worm gearbox provides self-locking capability to hold payload against gravity when de-energized.
- **Motor Drivers**: 8x BTS7960 43A High-Current H-Bridge modules.
  - Driver logic supply: +5V.
  - Enable inputs (R_EN and L_EN) bridged permanently to +5V.
  - Direction and speed governed by dual complementary PWM inputs (RPWM, LPWM).
- **PWM Controller**: PCA9685 16-Channel 12-bit I2C controller.
  - I2C Bus: I2C1 (SCL on PB8/PB6, SDA on PB9/PB7).
  - I2C Address: 0x40 (7-bit) / 0x80 (8-bit HAL).
  - Carrier Frequency: 200 Hz (optimal for BTS7960 MOSFET gate switching).
  - Duty Cycle Resolution: 12-bit (0 to 4095 counts).
  - Breakaway duty threshold: 1350 counts (~33% duty cycle required to overcome static worm-gear friction).
  - Maximum safe duty limit: 3900 counts (~95% duty cycle to avoid gate saturation).
- **Feedback Encoders**: 8x optical incremental quadrature encoders mounted on motor shafts.
  - Base resolution: 600 Pulses Per Revolution (PPR).
  - Quadrature Decoding (4x): 2400 Counts Per Revolution (CPR).
  - Linear resolution: 0.06545 mm per encoder count.
  - Timer Assignment:
    - Motors 1 to 6 (Axes 0 to 5): Decoded via regular 32-bit/16-bit hardware timers (TIM1, TIM2, TIM3, TIM4, TIM5, TIM8) in 4x encoder mode (Scale = 1.0).
    - Motors 7 and 8 (Axes 6 and 7): Decoded via Low-Power Timers (LPTIM1, LPTIM2) in 2x counting mode (Scale = 2.0 applied in firmware to equalize CPR to 2400).

### 2.3 Electrical Architecture & Star Grounding
- **Primary Power Supply**: 12V / 20A variable benchtop switching DC power supply.
- **Operating Voltage**: Tuned to 13.34V DC to provide positive breakaway torque through the worm-gear heads.
- **Grounding Architecture**: Single-point central star grounding. The bench power supply negative terminal, STM32 logic ground, PCA9685 ground, and all 8 BTS7960 power and logic grounds connect to a common low-impedance copper bus bar to eliminate electromagnetic interference (EMI) and encoder pulse corruption.
- **Boot Protocol**: Staggered motor initialization with 200–250 ms delay per channel to prevent 8-axis inrush current from triggering power supply over-current foldback.

### 2.4 Microcontroller & Firmware Configuration
- **Processor**: STM32H7 (Nucleo-144 board) operating at 280 MHz core clock.
- **Execution Loop Rate**: 100 Hz (10 ms period).
- **Closed-Loop Length Controller**: Proportional controller running on position error:
  - Error: e_i = L_target_i - L_measured_i
  - Proportional gain: KP_LENGTH = 300.0 (PWM duty per mm of error).
  - Deadband threshold: DEADBAND_MM = 0.25 mm (~3 encoder ticks) to eliminate motor hunting.
- **Host Communications**: USART3 (connected to ST-LINK Virtual COM Port) operating at 115200 baud (8 data bits, no parity, 1 stop bit).

### 2.5 End-Effector (Satellite Platform) Specifications
- **As-Built Cuboid Geometry (180 x 80 x 78 mm)**:
  - Width (X-axis, sx * 2): 180.0 mm (sx = 90.0 mm)
  - Depth (Y-axis, sy * 2): 80.0 mm (sy = 40.0 mm)
  - Height (Z-axis, sz * 2): 78.0 mm (sz = 39.0 mm)
  - Origin: Geometric center of the cuboid frame
- **Mass & Payload Breakdown along X-axis (-90 mm to +90 mm)**:
  - Base Frame: 180.0 g (centered at X=0, Y=0, Z=0)
  - Left Pillar (20 mm): span [-90, -70] mm, center X = -80.0 mm
  - HP w300 Webcam (half body removed): 60.0 g, span [-70, -45] mm, center X = -57.5 mm, Z = -25 mm
  - Gap: 10 mm, span [-45, -35] mm
  - Jetson Orin Nano (100 mm): 176.0 g, span [-35, +65] mm, center X = +15.0 mm, Z = -10 mm
  - Gap: 5 mm, span [+65, +70] mm
  - Right Pillar (20 mm): span [+70, +90] mm, center X = +80.0 mm
  - Fake Counterweights: 104.0 g attached to pillars (nominal 52 g on left pillar, 52 g on right pillar)
  - Webcam USB Cable: ~15.0 g tied to the right longer face (+X side, center X = +85 mm, Z = -10 mm)
  - Total Platform Mass: M_total = 535.0 g (0.535 kg)
- **Center of Mass (COM) Offset**:
  - X_com = +0.87 mm (+0.00087 m)
  - Y_com = 0.00 mm (0.00000 m)
  - Z_com = -6.37 mm (-0.00637 m)
- **Inertia Tensor (Parallel-Axis Theorem about COM)**:
  - I_xx (Roll) = 2.221e-4 kg*m^2
  - I_yy (Pitch) = 1.624e-3 kg*m^2
  - I_zz (Yaw) = 1.594e-3 kg*m^2

### 2.6 Docking Port, Camera Mechanical Offset & Optical Standoff Model
- **Camera Mounting**:
  - HP w300 Webcam mounted internally inside the end-effector.
  - Optical axis points forward along the docking face (+X body direction).
  - Distance from camera lens to outer EE face: 23 mm (recessed inside frame).
- **Docking Port CAD Geometry (Chaser & Target)**:
  - Cylindrical Collar Dimensions: ~90 mm outer diameter (R_out = 45 mm), 80 mm inner bore diameter (R_in = 40 mm, 5 mm wall thickness).
  - Axial Extrusion: 40 mm total (20-21 mm base collar + 20 mm guiding petals).
  - Guiding Petals: 3 symmetric trapezoidal petals spaced 120 deg apart on both EE and Target ports, folded inwards at 45 deg into the 80 mm bore (~7.1 mm 360-deg omnidirectional capture radius at entry, up to 14.1 mm along petal centerline), intermeshing with ~0.1 mm radial seating clearance so the ports smoothly slide into coaxial alignment without disturbance.
  - Target ArUco Code: Mounted coplanar with the base flange of the target docking port.
- **Engagement Standoff Timeline (Camera Lens to ArUco Marker)**:
  1. Free-Flight Approach (`Z > 103 mm`): Simultaneous per-axis lateral (`Y, Z`) centering and forward (`+X`) approach (`AXIS` default), or coupled/sequential IBVS (`LQG/LQR/PID/ESO`).
  2. Front Attitude Window (`Z <= 115 mm`) & Petal Funnel (`Z <= 103 mm`): `23 mm` (lens to EE face) + `40 mm` (EE petals) + `40 mm` (target petals) = `103 mm`. Relative yaw/pitch P-loops engage inside `115 mm`; inside the petal funnel, lateral speed caps at `10 mm/s` while the 45 deg inward petals passively self-centre the collar.
  3. Mated Docking Plane (`Z = 70.0 mm` default): Configured via `--standoff 70` (or measured directly with `measure_mate_standoff.py`). The Host PC dynamically adopts `standoff_target_mm`, `standoff_tol_mm`, and `lateral_tol_mm` from incoming FCC UDP packets.
  4. Docking Confirmation Criteria:
     - **`AXIS` (default)**: Contact-based confirmation inside `70.0 +/- 6.0 mm` (`64.0` to `76.0 mm`), lateral offset `<= 5.0 mm`, relative yaw/pitch flush `<= 3.0 deg`, and physical contact confirmed (`>= 6.0 mm` unmatched push for `>= 0.6 s`, or `>= 3.0 mm` for `>= 2.5 s`, or `host_cable_hold`), held for `6` consecutive FCC frames + `3` host cycles. Never declares `DOCKED` in mid-air without physical contact.
     - **`LQG / LQR / PID / ESO`**: Standoff within `70.0 +/- 18.5 mm`, lateral offset `<= 5.0 mm`, RMS error `<= 350 px`, attitude flush `<= 3.0 deg`, and advance complete (`Z <= target + 0.3 mm` or hard-stop stall), held for `6` FCC frames + `10` host cycles.
- **Per-Axis `AXIS` Guidance vs. Coupled IBVS**:
  - `AXIS` (`--control-law AXIS`, default in all launchers) runs independent per-axis PBVS loops on the PnP state (not 6x LQG); see Section 4.2 for the full per-axis law breakdown.
  - `LQG / LQR / PID / ESO` (`--control-law LQG`) runs a single coupled 6-DOF EKF + LQR visual servoing law on the `8 x 6` image Jacobian `L_s`.


---

## 3. Mathematical Kinematics & Control Pipeline

### 3.1 Coordinate Systems
The testbed uses a right-handed Cartesian coordinate system:
- **Global Origin (0, 0, 0)**: Defined at the exact geometric center of the 320 mm x 320 mm x 320 mm active cube.
- **Axis Orientations**:
  - **+X**: Points Right (Starboard)
  - **+Y**: Points Forward (towards front face of rig)
  - **+Z**: Points Upwards (opposite gravity vector)
- **Attitude Representation**:
  - Tait-Bryan Euler angles: Roll (phi, about X), Pitch (theta, about Y), Yaw (psi, about Z) following Z-Y-X intrinsic rotation sequence.
  - Rotation matrix R(phi, theta, psi) maps local end-effector vectors into global frame coordinates.

### 3.2 Anchor Point & End-Effector Attachment Coordinates

#### Anchor Coordinates A_i (Global Frame, Half-span H = 160 mm):
- Motor 1 (Top Front-Left):  [-160, +160, +160] mm
- Motor 2 (Top Back-Left):   [-160, -160, +160] mm
- Motor 3 (Bot Back-Left):   [-160, -160, -160] mm
- Motor 4 (Bot Front-Left):  [-160, +160, -160] mm
- Motor 5 (Top Back-Right):  [+160, -160, +160] mm
- Motor 6 (Top Front-Right): [+160, +160, +160] mm
- Motor 7 (Bot Back-Right):  [+160, -160, -160] mm
- Motor 8 (Bot Front-Right): [+160, +160, -160] mm

#### End-Effector Attachment Coordinates E_local_i (Platform Body Frame):
- Eyelet 1: [-sx, +sy, +sz] mm
- Eyelet 2: [-sx, -sy, +sz] mm
- Eyelet 3: [-sx, -sy, -sz] mm
- Eyelet 4: [-sx, +sy, -sz] mm
- Eyelet 5: [+sx, -sy, +sz] mm
- Eyelet 6: [+sx, +sy, +sz] mm
- Eyelet 7: [+sx, -sy, -sz] mm
- Eyelet 8: [+sx, +sy, -sz] mm

### 3.3 Mirrored Swivel-Pulley Kinematics & Structure Wrench Matrix W(P, R)
For a given platform position P and orientation R, the global attachment point of cable i is:
`E_global_i = P + R * E_local_i`

With `use_swivel_pulleys = True` (default in `python_host/config.py`), `CDPRKinematics` solves the exact closed-form 3D tangent geometry for each mirrored 1-DOF swiveling pulley (`R_arm = 85.0 mm`, `r_sheave = 21.5 mm`):
1. **Swivel Azimuth**: Each corner's vertical shaft at `(xs_i, ys_i) = (+/- 220.10, +/- 220.10) mm` rotates freely so the pulley plane faces `E_global_i` (`rho_E = hypot(E_ix - xs_i, E_iy - ys_i)`).
2. **2D Circle-to-Point Tangent**: In the instantaneous radial-vertical pulley plane, the exit sheave centre sits at `(R_arm, zc_i)` (`+181.5 mm` top, `-181.5 mm` mirrored bottom). Solving the exact tangent gives the 3D rope exit point `B_exit_i`, free-span length `L_free_i`, and elevation wrap angle `alpha_i`.
3. **Floor-Calibrated Unwrapped Cable Length** (zero STM32 firmware changes):
   `L_raw_i = L_free_i - r_sheave * alpha_i`
   `L_cal_i(P, R) = base_lengths_m[i] + (L_raw_i(P, R) - L_raw_i(P_floor, I))`
   This satisfies the exact virtual-work identity `grad_E(L_cal_i) == -u_i` (`J = -W^T` to `< 1e-9`) and equals `279.04 mm` (top) / `138.92 mm` (bottom) at floor rest `P_floor = [0, 0, -121 mm]`.
4. **Pulling Unit Vector & Wrench Matrix**:
   `l_i = B_exit_i - E_global_i`,   `u_i = l_i / ||l_i||`

```
W(P, R) = [   u_1        u_2     ...     u_8     ]  <-- 3x8 Force row blocks
          [ r_1 x u_1  r_2 x u_2 ... r_8 x u_8   ]  <-- 3x8 Torque row blocks (r_i = E_global_i - P)
```
*(Setting `use_swivel_pulleys = False` reverts to fixed point anchors `A_i = [+/-160, +/-160, +/-160] mm` for MATLAB point-anchor benchmark comparisons.)*

### 3.4 6-DOF Linear Quadratic Regulator (LQR)
The host PC runs an LQR controller at 50 Hz.
- **State Vector** (12x1):
  `x = [x, y, z, phi, theta, psi, vx, vy, vz, omega_x, omega_y, omega_z]^T`
- **Equilibrium Prestress Tensions T_eq** (8x1):
  Pre-calculated tension distribution in the null-space of W(0, I) that balances gravity (F_g = [0, 0, -mg, 0, 0, 0]^T) while ensuring all cables maintain positive tension within [9.0 N, 11.0 N].
- **Control Law**:
  `T_cmd = T_eq - K * (x - x_ref)`
  where K (8x12) is the optimal LQR gain matrix solved from Riccati equations with weights:
  - Position penalty: q_pos = 2000.0
  - Orientation penalty: q_ori = 250.0
  - Linear velocity penalty: q_vel = 30.0
  - Angular velocity penalty: q_angv = 15.0
  - Control effort penalty: r_tension = 0.03
- **Tension Clamping**:
  `T_clamped = clip(T_cmd, T_min = 5.0 N, T_max = 50.0 N)`
- **Actuator Elasticity Mapping**:
  `L_motor_i = ||l_i|| - (T_clamped_i / k_cable)`

---

## 4. Flight Control Computer (Jetson Nano) Interface Specification

The Flight Control Computer (FCC) on the testing satellite executes Image-Based Visual Servoing. This section defines the exact inputs, protocols, limits, and handshakes required by the GRAVITAS testbed to safely drive the satellite according to FCC guidance.

### 4.1 Physical & Network Connection Options

```
   [ Jetson Nano (FCC) ]
             |
             +---> Option A: Direct Ethernet (UDP / TCP Socket)  <-- Recommended
             |               IP: 192.168.1.100 (Static) / Port 5005
             |
             +---> Option B: ROS / ROS2 Network Bridge
             |               Topics: /fcc/cmd_pose or /fcc/cmd_twist
             |
             +---> Option C: USB-to-UART Serial Bridge
                             Baud: 115200 or 921600 / 8N1
```

- **Recommended Connection**: Direct Ethernet connection using UDP. UDP eliminates TCP buffering delays and guarantees sub-5ms communication latency between the Jetson Nano and the GRAVITAS host PC.
- **Transmission Frequency**: The Jetson Nano must stream setpoints at **20 Hz to 50 Hz** (synchronized with its vision pipeline output rate).

### 4.2 FCC Guidance Laws Implemented on the Jetson

The Jetson FCC (`main_fcc_runner.py`) streams body-frame 6-DOF velocity twists `[vx, vy, vz (m/s), wx, wy, wz (deg/s)]` at 30 Hz over UDP port `5005` (`control_type = "TWIST"`). Two guidance architectures are selectable via `--control-law`:

#### 1. Decoupled Per-Axis PBVS (`--control-law AXIS`, Default in Launchers)
Implemented in `axis_docking_controller.py` (`AxisDockingController`). **This is NOT 6x LQG** — there is no `8 x 6` image Jacobian `L_s` and no EKF/LQR Riccati solver. Instead, each body axis runs an independent position/attitude loop directly on the 3D PnP state `(dx, dy, Z, yaw, pitch)` simultaneously:
- **Body Y (sideways) & Body Z (vertical)**: Two independent proportional (P) loops (`v = k_lat * offset_m`) with hysteresis deadband (`lat_done = 1.0 mm`, `lat_reopen = 2.0 mm`) and a square-root coast-braking speed cap `sqrt(2 * a_brake * remaining_m)` (`35 mm/s` free flight, `10 mm/s` inside the petal funnel).
- **Body X (forward)**: Piecewise standoff speed profile `forward_speed_profile(z_coast)` scaled by a lateral/funnel/attitude gate. Creeps past `--standoff` (`70 mm`) down to `standoff - tol` (`64 mm`) at `3 mm/s` until physical contact is confirmed. On an obstruction outside the contact band (or off-centre inside it), backs off by the exact pushed distance (`BACK_OFF_RETRY`, up to `3` retries) and then halts in `BLOCKED`.
- **Body Yaw & Body Pitch**: Two independent P-loops (`w = -k_att * angle_rad`) active only inside the front window (`Z <= 115 mm`), with hysteresis (`att_tol = 2.0 deg`, `att_done = 1.0 deg`), coast-braking cap, and a timeout/workspace-limit acceptance budget.
- **Body Roll**: Held at `0.0` (off by default because the `80 x 78 mm` CDPR cross-section is roll-singular).
- **Latency Compensation & Smoothing**: All axes use a Smith-predictor coast estimate (`camera_latency + link_latency + actuator_tau`) and pass through a per-axis jerk-limited S-curve profiler (`JerkLimitedProfiler.step`).

#### 2. Coupled / Sequential Image-Space IBVS (`--control-law LQG | LQR | PID | ESO`)
Implemented in `ibvs_controller_node.py` (`IBVSControllerNode`). Computes image feature error `e = s - s*` on the 4 fiducial corners and solves a single 6-DOF optimal control law on the `8 x 6` interaction matrix `L_s`:
- **`LQG` (default IBVS law)**: Extended Kalman Filter (feature error + 6-DOF disturbance/bias estimation) paired with an LQR gain + Control Lyapunov Function (CLF) stability guard.
- **`LQR` / `PID` / `ESO`**: Direct LQR, proportional-integral-derivative, or Extended State Observer variants.
- Supports simultaneous 6-DOF (default) or `--sequential-1dof` decoupled axis sequencing.

The GRAVITAS Host PC (`IBVSBridgeAdapter`) integrates the received 6-DOF twist at 50 Hz, enforces wrench-feasibility and safety limits, and automatically detects `AXIS` vs. IBVS packets via `vision_status.control_law` and `vision_status.guidance_phase`.

---

### 4.3 Data Packet Specification: FCC -> Testbed (Commands)

#### JSON Format Specification (Standard UDP / TCP / Serial)
Each command packet sent from the Jetson Nano to the GRAVITAS host PC must adhere to the following JSON schema:

```json
{
  "timestamp_ms": 128450,
  "seq": 1042,
  "mode": "IBVS_ACTIVE",
  "control_type": "POSE",
  "pose": {
    "x_m": 0.025,
    "y_m": -0.010,
    "z_m": 0.015,
    "roll_deg": 2.5,
    "pitch_deg": -1.2,
    "yaw_deg": 3.0
  },
  "twist": {
    "vx_mps": 0.0,
    "vy_mps": 0.0,
    "vz_mps": 0.0,
    "wx_degps": 0.0,
    "wy_degps": 0.0,
    "wz_degps": 0.0
  },
  "vision_status": {
    "target_detected": true,
    "confidence": 0.95,
    "tracking_error_px": 4.2
  },
  "estop": false
}
```

#### Field Definitions:
- `timestamp_ms` (integer): Monotonic timestamp from Jetson Nano boot in milliseconds. Used by host PC to compute transmission jitter and reject out-of-order packets.
- `seq` (integer): Rolling sequence number (0 to 65535) incremented by the Jetson Nano on each transmission.
- `mode` (string): State of the FCC mission manager:
  - `"STANDBY"`: Satellite holds origin (0,0,0) or resting position; motors idle.
  - `"START_HOMING"`: Requests the testbed to lift the satellite from floor rest to center origin.
  - `"IBVS_ACTIVE"`: Active visual servo tracking. The testbed follows the streaming pose/twist commands.
  - `"HOLD_POSE"`: Freezes platform at current position; holds position firmly via LQR.
  - `"RETURN_TO_FLOOR"`: Gracefully lands satellite back on the floor at end of test.
  - `"ESTOP"`: Emergency stop. Motors immediately disengaged.
- `control_type` (string): `"POSE"` (host moves to specified pose) or `"TWIST"` (host integrates commanded velocities).
- `pose` (object): Commanded target Cartesian position in meters and Euler angles in degrees relative to rig center (0,0,0).
- `twist` (object): Commanded linear velocity (m/s) and angular velocity (deg/s).
- `vision_status` (object):
  - `target_detected` (boolean): Set to `false` if target is occluded, lost, or out of camera frame.
  - `confidence` (float): Value between 0.0 (lost) and 1.0 (perfect tracking). If confidence drops below 0.5 for > 500 ms, testbed automatically enters safe hover.
  - `tracking_error_px` (float): RMS feature error in camera pixels.
- `estop` (boolean): Hard abort flag. If `true`, halts all motion instantly.

---

### 4.4 Data Packet Specification: Testbed -> FCC (Telemetry Feedback)

The GRAVITAS host PC streams real-time feedback back to the Jetson Nano at 50 Hz so the FCC can perform closed-loop estimation, sensor fusion (IMU + vision), and safety verification.

```json
{
  "timestamp_ms": 128452,
  "seq": 1042,
  "status": "TRACKING_OK",
  "actual_pose": {
    "x_m": 0.0248,
    "y_m": -0.0098,
    "z_m": 0.0149,
    "roll_deg": 2.48,
    "pitch_deg": -1.18,
    "yaw_deg": 2.95
  },
  "actual_twist": {
    "vx_mps": 0.0012,
    "vy_mps": -0.0005,
    "vz_mps": 0.0003,
    "wx_degps": 0.05,
    "wy_degps": -0.02,
    "wz_degps": 0.08
  },
  "cable_tensions_n": [10.5, 11.2, 9.8, 9.4, 10.6, 11.0, 9.5, 9.3],
  "safety_clamped": false,
  "mcu_connected": true,
  "control_latency_ms": 3.4
}
```

#### Field Definitions:
- `actual_pose`: Real-time reconstructed physical 6-DOF pose of the satellite platform inside the rig.
- `actual_twist`: Estimated spatial velocities.
- `cable_tensions_n`: Measured/computed cable tensions across all 8 winches (allows FCC to monitor load balance and detect tension saturation).
- `safety_clamped` (boolean): Indicates whether the FCC's commanded setpoint exceeded the physical rig boundary and was clamped by the testbed.
- `control_latency_ms`: Round-trip execution latency of the control loop.

---

### 4.5 ROS / ROS2 Native Topic Interface (Optional Alternative)

If the Jetson Nano software runs inside a ROS / ROS2 environment, the testbed exposes the following standardized topics:

| Topic Name | Message Type | Direction | Description |
| :--- | :--- | :---: | :--- |
| `/gravitas/cmd_pose` | `geometry_msgs/PoseStamped` | FCC -> Testbed | Target pose from IBVS |
| `/gravitas/cmd_twist` | `geometry_msgs/TwistStamped` | FCC -> Testbed | Target velocity from Image Jacobian |
| `/gravitas/state` | `geometry_msgs/PoseStamped` | Testbed -> FCC | Ground-truth platform pose |
| `/gravitas/tensions` | `std_msgs/Float64MultiArray` | Testbed -> FCC | 8-axis cable tension telemetry |
| `/gravitas/system_mode` | `std_msgs/String` | Bidirectional | Mode negotiation (HOMING, ACTIVE, ESTOP) |

---

## 5. Operational Envelope & Safety Constraints for the FCC

The Jetson Nano control software must strictly enforce the following physical limits in its trajectory planner to avoid rig collision, cable slackness, or motor stall:

### 5.1 Workspace Translation Boundaries & Swivel-Pulley Wrench Envelope
The active workspace is centered at `(0, 0, 0)` within the 320 mm pulley-to-pulley frame (`440.2 mm` swivel-shaft span):

| Parameter | Current Value | Notes |
| :--- | :---: | :--- |
| **Soft Box Limit (`ibvs_pos_limit_m`)** | **+/- 135.0 mm** (X, Y, Z) | Hard clip on integrated reference pose |
| **Wrench-Feasible Margin (`use_swivel_pulleys=True`)** | `+18.96 N` at `X=0`, `+12.15 N` at `X=+40 mm`, `+7.52 N` at `X=+65 mm`, `+4.53 N` at `X=+80 mm` | Checked every 50 Hz cycle via LP (`T in [5, 45] N`, `1.0 N` margin, `0.35 N` inside petals) |
| **Floor Rest Calibration Pose** | **Z = -121.0 mm** | Bottom face at `-160 mm`; `base_lengths_m` = `279.04 mm` top / `138.92 mm` bottom |

### 5.2 Attitude Angle Boundaries (`180 x 80 x 78 mm` As-Built EE)
| Degree of Freedom | Operational Limit | Notes |
| :--- | :---: | :--- |
| **Roll Angle (phi)** | **0.0 deg** (damped) | Physically singular on `80 x 78 mm` cross-section (`0.9 mm` moment arm); zeroed in actuator mapping |
| **Pitch Angle (theta)** | **+/- 10.0 deg** (`max_tilt_deg`) | Active in `AXIS` front window (`Z <= 115 mm`) |
| **Yaw Angle (psi)** | **+/- 10.0 deg** (`max_yaw_deg`) | Active in `AXIS` front window (`Z <= 115 mm`) |

### 5.3 Host PC Motor Stall Protection & `AXIS:BLOCKED` Halt
To prevent endless motor straining against physical limits or stuck encoders (`python_host/main.py`):
- **Per-Motor Stall Cutoff**: Outside Homing/Landing, if any motor holds `|target - measured| > 10.0 mm` for `>= 2.0 s` with `< 1.0 mm` encoder progress toward target, its commanded target snaps to `measured_length` (`error = 0 -> 0 PWM` on STM32). Automatically unlatches when the reference returns within `4.0 mm` or reverses direction.
- **`AXIS:BLOCKED` Auto-Halt**: Once `AXIS` enters `BLOCKED` and finishes its brief unload backoff (`twist == 0` for `0.10 s`), the Host PC immediately transmits `STOP`, halts closed-loop `L:` commands, and disengages docking cleanly (which also returns the Jetson FCC to `STANDBY`).

### 5.4 Velocity, Acceleration & Watchdog Limits
- **Maximum Linear Velocity**: `35.0 mm/s` (`0.035 m/s`); **Linear Accel / Jerk**: `80.0 mm/s^2` / `400.0 mm/s^3`.
- **Maximum Angular Velocity**: `15.0 deg/s` (`3.0 deg/s` in `AXIS` attitude loops); **Angular Accel / Jerk**: `40.0 deg/s^2` / `200.0 deg/s^3`.
- **Stale Command Cutoff**: `150 ms` (`ibvs_cmd_stale_s = 0.15 s`) zeroes twist immediately; **Watchdog Timeout**: `500 ms` (`ibvs_watchdog_timeout_s = 0.5 s`) drops to `SEARCHING` stationary hold (zero velocity, no scanning).

---

## 6. End-to-End IBVS Test Procedure

To execute an autonomous visual servoing docking test:

### Step 1: Pre-Test Setup & Boot
1. Place the satellite platform resting at the bottom center of the rig floor: P_0 = [0, 0, -120 mm], R_0 = identity.
2. Power on the 13.34V bench power supply. The STM32 Nucleo board executes its staggered boot sequence.
3. Power on the NVIDIA Jetson Nano. Launch camera stream and target feature detector (verify visual target is in view).
4. Launch the GRAVITAS host application on the Host PC:
   `python python_host/main.py`
5. Connect serial link to STM32 (COM port verified at 115200 baud).

### Step 2: Homing & Calibration
1. Send `"mode": "START_HOMING"` from the Jetson Nano (or click "Lift to Centre" on the host GUI).
2. The testbed winches pre-tension cables for 1.0 second, then smoothly lifts the satellite along a cosine S-curve to origin (0, 0, 0) over 6.0 seconds.
3. Once settled at (0, 0, 0), the optical encoders zero, LQR active holding engages, and the testbed transmits `"status": "READY"`.

### Step 3: IBVS Autonomous Engagement
1. The Jetson Nano confirms visual acquisition of the target docking port.
2. The Jetson Nano transmits `"mode": "IBVS_ACTIVE"` and begins streaming setpoints at 30–50 Hz.
3. The GRAVITAS testbed translates and rotates the satellite in real time, simulating orbital relative motion.
4. As the satellite approaches the target, visual error converges to zero.

### Step 4: Mission Completion & Landing
1. When docking alignment is achieved (RMS feature error < threshold for 3 seconds), the Jetson Nano transmits `"mode": "HOLD_POSE"`.
2. To conclude the test, send `"mode": "RETURN_TO_FLOOR"`. The testbed smoothly lowers the satellite back to Z = -120 mm and releases cable tension.
