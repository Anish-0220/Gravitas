# CDPR 6-DOF Object-Oriented Python Host Application

Real-time LQR optimal control, spatial kinematics, 3D OpenGL visualization, multi-body simulation, hardware homing calibration, and dual-joystick gamepad interface for the **8-Cable, 6-Degree-of-Freedom Cable-Driven Parallel Robot (CDPR)**.

---

## 1. As-Built System Specifications

| Parameter | Value | Description |
|---|---|---|
| **Frame Dimensions** | $500\text{ mm} \times 500\text{ mm} \times 500\text{ mm}$ | Cubic anchor structure ($S = 0.500\text{ m}$) |
| **End-Effector (Payload)** | $180\text{ mm} \times 80\text{ mm} \times 78\text{ mm}$ | Asymmetric rectangular prism (breaks torque singularity, high yaw authority) |
| **Payload Mass** | $0.50\text{ kg}$ | Central end-effector assembly |
| **Floor Rest Altitude** | $Z = -0.200\text{ m}$ | Initial resting position flush on the lower rig face |
| **Cable Stiffness** | $800.0\text{ N/m}$ ($0.8\text{ N/mm}$) | Longitudinal axial nylon elasticity |
| **Spool / Pulley Radius** | $15.0\text{ mm}$ | Helical grooved winch drum |
| **Encoders** | $600\text{ PPR}$ ($2400\text{ CPR}$) | Optical 2-phase incremental ($0.03927\text{ mm/tick}$) |
| **Actuators / Drivers** | 8x JGY370 / BTS7960 | 23 RPM rated DC worm-gear motors |
| **Tension Prestress Floor** | $5.0\text{ N} \le T_i \le 50.0\text{ N}$ | Skelton tensegrity stability bounds |
| **Control Loop Frequency** | $50\text{ Hz}$ | Host PC LQR control & dynamic simulation |
| **Baud Rate** | $115200\text{ baud}$ / $921600\text{ baud}$ | 8N1 serial link |

---

## 2. Hardware Startup & Calibration Sequence

To match physical reality when the assembly is placed inside the frame:
1. **Initial State (Floor Rest)**:
   - The end-effector starts resting at the center of the lower face: $P_0 = [0, 0, -0.200\text{ m}]$.
   - Top cables (C0..C3) are fully extended (~$0.49\text{ m}$) and bottom cables (C4..C7) are short (~$0.12\text{ m}$).
2. **Automated 3-Stage Calibration Routine**:
   - **Stage 1 (Pre-Tensioning - 0.8s)**: Motor winches take up slack to establish minimum positive tension ($T_i \ge 5.0\text{ N}$) at the floor rest pose.
   - **Stage 2 (Smooth S-Curve Lift-Off - 3.5s)**: End-effector lifts off following a smooth cosine transition $Z(t) = Z_{\text{floor}} \cdot \frac{1 + \cos(\pi t / T)}{2}$ with zero start/end velocity ($\dot{Z} = 0$).
   - **Stage 3 (Stabilize & Zero - 0.7s)**: Settles at geometric origin $[0, 0, 0, 0, 0, 0]$, zeros optical encoders, and transitions to `HOMED & READY`.
3. **Operator Control Unlocked**:
   - Manual joystick rate control, GUI sliders, and mission profiles are enabled once homed.
   - Re-homing can be triggered at any time via the **"🏠 Calibrate & Home"** button on the GUI dashboard.

---

## 3. Dual-Joystick Controller Mapping (SDL2 GameController API)

Standardized mapping automatically configured for PlayStation (PS4/PS5), Xbox (One/Series/360), Switch Pro, and USB/DirectInput controllers:

| Controller Input | Degree of Freedom / Function | Action & Default Speed |
|---|---|---|
| **Left Stick X** | End-Effector **X Translation** | Left / Right translation ($\pm 35\text{ mm/s}$) |
| **Left Stick Y** | End-Effector **Y Translation** | Forward / Backward translation ($\pm 35\text{ mm/s}$) |
| **Right Stick Y** | End-Effector **Z Translation** | Up / Down altitude ($\pm 35\text{ mm/s}$) |
| **Right Stick X** | End-Effector **Yaw Rotation** ($\psi$) | Clockwise / Counter-clockwise ($\pm 15^\circ\text{/s}$) |
| **D-Pad Up / Down** | End-Effector **Pitch Rotation** ($\theta$) | Pitch tilt ($\pm 11^\circ\text{/s}$) |
| **D-Pad Left / Right** | End-Effector **Roll Rotation** ($\phi$) | Roll bank ($\pm 11^\circ\text{/s}$) |
| **Right Bumper (RB / R1)** | **Turbo Boost Mode** | $2.0\times$ speed multiplier ($70\text{ mm/s}$) |
| **Left Bumper (LB / L1)** | **Precision Creep Mode** | $0.25\times$ speed multiplier ($9\text{ mm/s}$) |
| **Button A (Cross / ⨉)** | **Origin Reset** | Smoothly resets pose to center $[0, 0, 0, 0, 0, 0]$ |
| **Button B (Circle / ⭕)** | **Emergency Stop (ESTOP)** | Immediate tension relax / safety brake |
| **Button Y (Triangle / 🔺)** | **Toggle Autonomous Mission** | Starts / pauses selected trajectory profile |
| **L3 / R3 Clicks** | **Center Trans / Attitude** | Resets $(X, Y, Z)$ or $(\phi, \theta, \psi)$ to zero |
| **GUI Live Sliders** | **Sensitivity Adjustment** | Live adjustment for Translation (10–80 mm/s) & Rotation (5–45°/s) |

---

## 4. Quick Start & Execution

### Installation
```bash
pip install -r python_host/requirements.txt
```

### Launching the Host Application
```bash
# From repository root (d:/BTP/Runner)
python -m python_host
# or
python python_host/main.py
```

### Running Verification Test Suites
```bash
# Gamepad & Calibration Unit Tests (9/9)
python verification/test_gamepad.py

# Full MATLAB Dynamic Verification Suite (10/10)
python verification/verify_against_matlab.py
```

---

## 5. Mathematical Verification Against MATLAB Reference

The test suite validates 10 key mathematical and dynamic properties against `matlab_reference/`:
1. **$R(\Theta)$ SO(3) Rotation Matrix**: Matched within $2.78 \times 10^{-17}$.
2. **$W_{rot}(\Theta)$ Euler Rate Converter**: Matched within $0.00$ with soft-clamp shield.
3. **$W(P, R)$ Structure Wrench Matrix**: Matched within $1.11 \times 10^{-16}$.
4. **$T_{eq}$ Prestress Equilibrium Tensions**: Matched within $3.77 \times 10^{-9}\text{ N}$.
5. **$(A, B)$ Linearized State Space**: Matched within $0.00$.
6. **$K$ Riccati LQR Gain Matrix**: Matched within $1.61 \times 10^{-10}$.
7. **$\dot{x}$ Nonlinear Multi-Body State Derivative**: Matched within $1.31 \times 10^{-7}$.
8. **$x_{ref}(t)$ 6-Phase Attitude Validation Profile**: Validated across all 6 phases.
9. **Cable Elasticity & Optical Encoders**: Reconstructed within 1 encoder count ($0.0393\text{ mm}$).
10. **Closed-Loop Lift-Off Tracking Stability**: Stabilized from floor ($Z = -0.20\text{ m}$) to hover within $0.348\text{ mm}$.
