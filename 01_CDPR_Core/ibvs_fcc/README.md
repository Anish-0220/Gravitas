# GRAVITAS: Autonomous IBVS Flight Control Computer & CDPR Integration Suite

This self-contained directory (`whole/`) is the **primary standalone flight software package deployed directly to the NVIDIA Jetson Orin Nano**. It provides the complete, production-ready Image-Based Visual Servoing (IBVS) perception, guidance, and robot communication stack.

### Key Capabilities
- **ISS Standardized Circular Docking Target**: International Docking System Standard (IDSS / NDS compliant) with a $180\text{ mm}$ outer circular peripheral ring ($R = 90\text{ mm}$), 4 cardinal alignment fiducials (Zenith, Starboard, Nadir, Port), apex roll orientation chevron, and concentric $30\text{ mm}$ Centerline Visual Target (CVT) ArUco micro-target.
- **Continuous Sigmoidal Scale Blending**: Smooth, chattering-free transition across $Z \in [220, 340]\text{ mm}$ with analytical FOV margin $\Phi(Z) \le 0$ truncation failover.
- **Hill-Clohessy-Wiltshire (HCW) Feedforward**: Continuous relative orbital dynamics drift compensation ($n = 0.0011\text{ rad/s}$) embedded in the spatial control wrench $\mathbf{F}_u$.
- **50 Hz Binary UART DMA Telemetry**: 33-byte serialized DMA packet (`0xAA55 | 6x float32 Wrench | float32 Standoff Z | uint8 Status | CRC16`) for companion microcontrollers, with secondary UDP JSON telemetry bridge.
- **Live 30 FPS Web Streamer**: HTTP MJPEG streaming with real-time HUD showing target bounds, scale mode badges, $w(Z)$ blend bar, $\Phi(Z)$ gauge, error vectors, and CDPR cable tensions over `http://192.168.55.1:8080`.

---

## 1. Directory File Manifest

| File | Purpose |
| :--- | :--- |
| **`feature_detector.py`** | Subpixel ISS circular target & ArUco micro-target detector, analytical FOV margin $\Phi(Z)$, and PnP 3D pose/depth estimator. Safe across all OpenCV versions (4.4 – 5.0) on Jetson ARM64. |
| **`ibvs_controller_node.py`** | 6-DOF Image Jacobian ($\mathbf{L}_s$) analytical computation, sigmoidal blending $w(Z)$, HCW orbital feedforward, sliding mode wrench $\mathbf{F}_u$, and CDPR safety velocity clamping ($35\text{ mm/s}, 15^\circ/\text{s}, |\psi| \le 3.5^\circ$). |
| **`generate_docking_target.py`** | Generates 1:1 metric A4 printable ISS standardized circular docking target (`docking_target_A4.pdf` & `.png` @ 300 DPI) with 100 mm scale verification bar. |
| **`docking_target_A4.pdf`** | Ready-to-print A4 target sheet with 180 mm ISS circular peripheral target and 30 mm CVT ArUco marker. |
| **`docking_target_A4.png`** | High-resolution (300 DPI, $2480 \times 3508\text{ px}$) printable target image. |
| **`fcc_comms.py`** | 50 Hz binary UART DMA packet serializer (`0xAA55` + CRC16) and bidirectional UDP client module. |
| **`test_vision_ibvs_live.py`** | Proven live perception & HTTP MJPEG streaming server (port 8080) with interactive HUD, target lock display, velocity vector telemetry, and goal setting buttons. |
| **`main_fcc_runner.py`** | Headless 50 Hz Flight Control Computer runner combining camera acquisition, hierarchical tracking, IBVS wrench computation, UART DMA, and UDP streaming to the CDPR. |
| **`cdpr_ibvs_bridge.py`** | Plug-and-play Python bridge for your CDPR controller. Runs a thread-safe UDP listener yielding real-time 6-DOF velocity commands (`get_twist()`). |
| **`cdpr_example_integration.py`** | Complete working example converting spatial twist into 8 winch cable rates ($\dot{\mathbf{L}} = -\mathbf{W}^T \mathbf{v}$). |
| **`camera_stream.py`** | Multi-threaded camera grabber with V4L2 manual exposure and white-balance locking at 30 FPS. |
| **`test_end_to_end_pipeline.py`** | Automated verification test suite verifying all 7 subsystem components. |
| **`run_live_web.sh`** | Primary Jetson Linux launch script for live vision and web streaming. |
| **`run_live_web.bat`** | Windows launcher for local live vision and web streaming. |

---

## 2. Quick Integration into your CDPR Controller

### Option A: Using the `CDPRVisionBridge` inside your CDPR Script (Recommended)

In your CDPR robot control script (e.g. `cdpr_main.py` or `motor_controller.py`), simply add:

```python
from whole.cdpr_ibvs_bridge import CDPRVisionBridge

# 1. Initialize and start the vision bridge (listens on port 5005)
vision_bridge = CDPRVisionBridge(listen_port=5005)
vision_bridge.start()

# 2. Inside your CDPR real-time control loop (e.g. 50 Hz or 100 Hz):
while running:
    # Check if the camera has locked onto the docking target
    if vision_bridge.is_target_detected():
        # Get 6-DOF Twist command: [vx, vy, vz (m/s), wx, wy, wz (deg/s)]
        twist_cmd = vision_bridge.get_twist()
        
        # Map 6-DOF twist to 8 cable length rates: L_dot = -W^T * twist
        # (See whole/cdpr_example_integration.py for exact formula)
        cable_velocities = my_cdpr_kinematics.compute_cable_rates(current_pos, twist_cmd)
        
        # Send velocity commands to your winch motor drivers (e.g. STM32 / CAN / PWM)
        send_motor_commands(cable_velocities)
    else:
        # Target not visible: hold position or hover
        hold_position()

# 3. Clean shutdown:
vision_bridge.stop()
```

---

## 3. System Architectures

### Architecture 1: Jetson Orin Nano (on End-Effector) + CDPR Host PC (Winch Control)
1. **On Jetson Orin Nano** (suspended on robot end-effector):
   * Connect HP w300 camera to Jetson USB port.
   * Connect Jetson USB-C to PC (Gadget IP `192.168.55.1`) or via Ethernet.
   * Start the live monitor:
     ```bash
     ./run_live_web.sh
     ```
   * Open the interactive dashboard in your browser on PC:
     **`http://192.168.55.1:8080/dashboard`**
2. **On CDPR Host PC**:
   * Run your CDPR controller with `CDPRVisionBridge`.
   * It receives the 50 Hz guidance packets automatically over UDP.

---

### Architecture 2: All-in-One on Single PC
If the camera is plugged directly into the CDPR computer:
1. Run `test_vision_ibvs_live.py`:
   ```bash
   python test_vision_ibvs_live.py --port 8080
   ```
2. In your CDPR controller script on the same machine, `CDPRVisionBridge(listen_port=5005)` receives commands over localhost `127.0.0.1`.

---

## 4. Coordinate Frames & Units

* **Translational Velocities ($v_x, v_y, v_z$)**: Expressed in **meters per second (m/s)** in the CDPR platform body frame:
  * $+X$: Right (Starboard)
  * $+Y$: Forward (Approaching target)
  * $+Z$: Upward (Against gravity)
* **Angular Velocities ($\omega_x, \omega_y, \omega_z$)**: Expressed in **degrees per second (deg/s)**:
  * $\omega_x$: Roll rate
  * $\omega_y$: Pitch rate
  * $\omega_z$: Yaw rate
* **Built-in Physical Safety Caps**:
  * Linear speed clamped to **$\le 35.0$ mm/s** (0.035 m/s) to protect rig winches.
  * Angular rate clamped to **$\le 15.0$ deg/s**.
  * Yaw angle authority capped at **$\pm 3.5^\circ$** to prevent cable slackness/tension saturation on the 120x100mm platform.

---

## 5. Verification Commands

To verify all components after copying this folder:

```bash
# 1. Run full end-to-end automated test suite:
python test_end_to_end_pipeline.py

# 2. Run CDPR integration demo (kinematics + winch velocities):
python cdpr_example_integration.py

# 3. Run hardware & subsystem diagnostics:
python diagnose_jetson.py
```
