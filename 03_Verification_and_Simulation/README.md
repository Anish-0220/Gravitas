# 03_Verification_and_Simulation — Automated Tests & 500-Trial Monte Carlo

This box contains all software verification suites and full-system closed-loop simulation studies:

- **`verification/`** — Automated test suites (configured to resolve `01_CDPR_Core` automatically):
  - `verify_analytical.py` — First-principles kinematics, wrench matrix, prestress, and dynamics checks.
  - `verify_against_matlab.py` — Cross-validation against `01_CDPR_Core/matlab_reference/`.
  - `test_ibvs_docking_integration.py` — 7-scenario Host–FCC IBVS bridge, wrench-LP gate, watchdog, and winch-stall guard verification.
  - `sim_ibvs_sequential_docking.py` — Closed-loop delayed/lagged CDPR IBVS docking simulation.
  - `test_gamepad.py`, `test_diagnostic_buttons.py`, `test_jetson_tab.py` — Homing, manual override, and GUI telemetry tests.
- **`monte_carlo_500/`** — 500-trial randomized 8-cable closed-loop Monte Carlo verification (`software_montecarlo.py`, `montecarlo_500_results.csv`, summary & trajectory figures).
