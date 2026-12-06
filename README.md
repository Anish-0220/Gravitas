# GRAVITAS: 6-DOF Cable-Driven Parallel Robot for Spacecraft Dynamics Emulation & Autonomous Visual Docking

**Authors:** Anish Kumar, Dr. Sanat K. Biswas — Indraprastha Institute of Information Technology Delhi (IIIT-Delhi)

GRAVITAS is an 8-cable, 6-DOF Cable-Driven Parallel Robot (CDPR) hardware-in-the-loop (HIL) testbed designed for emulating spacecraft proximity dynamics and validating autonomous monocular Image-Based Visual Servoing (IBVS) / Position-Based Visual Servoing (PBVS) docking with an onboard Flight Control Computer (NVIDIA Jetson Orin Nano) and STM32H7 embedded winch controller.

---

## Repository Organization

```text
GRAVITAS/
├── 01_CDPR_Core/                    # Main CDPR Host Controller + IBVS Flight Control Computer + MATLAB Reference
│   ├── python_host/                 # 50 Hz Host PC CDPR controller, kinematics, LQR/QP tension solver, simulation & PyQt5 GUI
│   ├── ibvs_fcc/                    # 30 Hz NVIDIA Jetson Orin Nano FCC (AXIS partitioned IBVS-PBVS-LQG-CLF, vision, UDP comms)
│   ├── matlab_reference/            # Analytical 6-DOF MATLAB dynamics, wrench matrix, and LQR reference models
│   └── scripts/                     # Launchers (run_host.bat, deploy_to_jetson.bat, run_tests.bat)
│
├── 02_Electronics_and_Firmware/     # Embedded Microcontroller Firmware, STM32CubeIDE Project & Electrical Hardware
│   ├── stm32h7_cubeide_project/     # Full importable STM32CubeIDE project (config_3_f.ioc, Core/, Drivers/, latest main.c)
│   ├── stm32h7_firmware/            # Standalone latest STM32H7A3ZI-Q 100 Hz winch-tracking firmware (main_hw.c)
│   ├── benchtop_bringup_tests/      # Standalone Arduino & STM32 motor/encoder bring-up sketches
│   ├── diagrams/                    # BTS7960 (IBT-2) H-bridge wiring & pinout diagram
│   └── HARDWARE_AND_PINOUT_MANIFEST.md  # Star-grounding electrical topology, PCA9685 PWM channels, STM32 timer pinouts
│
├── 03_Verification_and_Simulation/  # Automated Test Suites & Full-System Monte Carlo Validation
│   ├── verification/                # Analytical, MATLAB cross-check, IBVS bridge integration, GUI & sequential docking tests
│   └── monte_carlo_500/             # 500-trial randomized 8-cable closed-loop Monte Carlo docking harness & results
│
├── 04_Experiments/                  # Physical Hardware-in-the-Loop Validation Data, Plots & Videos
│   ├── four_stage_mission_test/     # 4-stage 6-DOF logs, SVG figures, report & four_stage_mission_test.mp4
│   ├── ibvs_21_runs/                # 21-run HIL campaign: end-to-end video + runs/run_XX/ (logs, figures & run_XX_stitched.mp4)
│   └── analysis_scripts/            # Experiment analysis & plot generator, video sync/stitcher, test matrix derivation
│
└── 05_Documentation_and_Theory/     # First-Principles Control Derivations, System Architecture & Contingency Analysis
    ├── control_theory/              # Partitioned IBVS+PBVS+LQG+Lyapunov CLF mathematical derivations
    ├── architecture_justification/  # Structural roll singularity & wrench-feasible workspace derivations
    └── SYSTEM_ARCHITECTURE_AND_FCC_INTERFACE.md
```

---

## Quick Start

### 1. One-Click Launch (Windows or Cross-Platform)
- **Windows**: Double-click `run_gravitas.bat` (or run `run_gravitas.bat install` first to install dependencies, `run_gravitas.bat check` to verify setup, `run_gravitas.bat tests` for verification, `run_gravitas.bat montecarlo` for Monte Carlo).
- **Linux / macOS / Windows CLI**:
  ```bash
  python run_gravitas.py --install-deps   # First-time setup
  python run_gravitas.py --check          # Verify imports & environment
  python run_gravitas.py                  # Launch 50 Hz Host PC CDPR Dashboard
  ```

### 2. Deploy & Run Visual Guidance on Jetson Orin Nano
```bash
01_CDPR_Core/scripts/deploy_to_jetson.bat <jetson_user> <jetson_ip>
```
On the Jetson:
```bash
cd ~/fcc_runner
bash setup_jetson.sh
bash run_fcc_web.sh
```

### 4. Run Automated Verification Suites
```bash
01_CDPR_Core/scripts/run_tests.bat
```
Or run individual suites directly:
```bash
python 03_Verification_and_Simulation/verification/test_ibvs_docking_integration.py
python 03_Verification_and_Simulation/verification/verify_analytical.py
python 03_Verification_and_Simulation/verification/verify_against_matlab.py
python 01_CDPR_Core/ibvs_fcc/test_end_to_end_pipeline.py
```

---

## Hardware-in-the-Loop Validation Videos

- **Individual Run & Mission Videos (included directly in this repository)**:
  - `04_Experiments/four_stage_mission_test/four_stage_mission_test.mp4` — Open-vision 4-stage 6-DOF trajectory tracking validation with live pose/attitude telemetry.
  - `04_Experiments/ibvs_21_runs/runs/run_01/run_01_stitched.mp4` through `run_21/run_21_stitched.mp4` — All 21 individual synchronized POV + External run clips right alongside each run's logs and `.svg` figures.
- **Full 21-Run End-to-End Compilation (GitHub Release `v1.0`)**:
  - `ibvs_all_21_runs_end_to_end.mp4` (`674 MB`, `19 min 43 s`) — Hosted in **Releases (`v1.0`)** due to GitHub's `100 MB` per-file git limit.
