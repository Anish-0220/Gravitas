# 01_CDPR_Core — Main CDPR Controller & Onboard IBVS Guidance

This box contains the complete flight and ground control software stack:

- **`python_host/`** — 50 Hz Host PC CDPR controller (`config.py`, `main.py`), mirrored 1-DOF swivel-pulley kinematics (`control/kinematics.py`), sensorless thrust-to-tension QP/LQR allocation (`control/lqr_controller.py`), 12-state plant simulator (`control/simulation.py`), IBVS UDP bridge with wrench-feasibility LP gate and winch-stall guard (`control/ibvs_bridge_adapter.py`), STM32 UART protocol (`comms/`), flight recorder (`diagnostics/`), and PyQt5 live telemetry dashboard (`gui/`).
- **`ibvs_fcc/`** — 30 Hz NVIDIA Jetson Orin Nano Flight Control Computer package:
  - `axis_docking_controller.py` — Primary 4-stage synchronized Partitioned IBVS(XYZ) + PBVS(Attitude) + 12-state EKF/Smith Predictor + 6-DOF CARE LQG + outer Lyapunov CLF law.
  - `ibvs_controller_node.py` — Comparative classical/observer IBVS controllers (`LQG`, `LQR`, `PID`, `ESO`).
  - `feature_detector.py`, `camera_stream.py`, `camera_calibration.npz` — Undistorted monocular ArUco nested docking target perception.
  - `main_fcc_runner.py`, `fcc_comms.py`, `cdpr_ibvs_bridge.py` — Main Jetson runner and bidirectional UDP telemetry interface.
  - `sim_docking_trials.py`, `test_end_to_end_pipeline.py` — Standalone FCC verification and comparative controller benchmark harness.
- **`matlab_reference/`** — Independent MATLAB analytical reference models (`Core_Dynamics_Function.m`, `calculate_W_matrix.m`, `LQR_Design.m`, `LQR_Gains.mat`, etc.).
- **`scripts/`** — Ready-to-use Windows launchers (`run_host.bat`, `deploy_to_jetson.bat`, `run_tests.bat`).
