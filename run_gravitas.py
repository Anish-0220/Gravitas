#!/usr/bin/env python3
"""
GRAVITAS Unified Launcher
-------------------------
Cross-platform entry point for running GRAVITAS directly from the GRAVITAS/ folder.

Usage:
    python run_gravitas.py                 # Launch the 50 Hz CDPR 6-DOF Host GUI
    python run_gravitas.py --tests         # Run analytical & MATLAB verification suites
    python run_gravitas.py --montecarlo    # Run the 500-trial closed-loop Monte Carlo suite
    python run_gravitas.py --install-deps  # Install Python dependencies from requirements.txt
    python run_gravitas.py --check         # Verify environment, paths, and imports without opening GUI
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CDPR_CORE_DIR = os.path.join(ROOT_DIR, "01_CDPR_Core")
IBVS_FCC_DIR = os.path.join(CDPR_CORE_DIR, "ibvs_fcc")
VERIF_DIR = os.path.join(ROOT_DIR, "03_Verification_and_Simulation", "verification")
MC_SCRIPT = os.path.join(ROOT_DIR, "03_Verification_and_Simulation", "monte_carlo_500", "software_montecarlo.py")
REQ_FILE = os.path.join(CDPR_CORE_DIR, "python_host", "requirements.txt")


def build_env() -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    paths = [CDPR_CORE_DIR, IBVS_FCC_DIR]
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def install_deps() -> int:
    print(f"[GRAVITAS] Installing dependencies from {REQ_FILE}...")
    return subprocess.call([sys.executable, "-m", "pip", "install", "-r", REQ_FILE])


def check_environment() -> int:
    for p in (CDPR_CORE_DIR, IBVS_FCC_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)

    required = ["numpy", "scipy", "serial", "PyQt5", "pyqtgraph"]
    missing = []
    for mod in required:
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)

    try:
        from python_host.config import DEFAULT_CONFIG
        from python_host.control.kinematics import CDPRKinematics
        from python_host.control.lqr_controller import LQRController
        import axis_docking_controller  # noqa: F401
        print(f"[GRAVITAS] Core imports OK (frame={DEFAULT_CONFIG.frame_side_m * 1000:.0f} mm, "
              f"mass={DEFAULT_CONFIG.payload_mass_kg * 1000:.1f} g)")
    except Exception as exc:
        print(f"[GRAVITAS] Core import error: {exc}", file=sys.stderr)
        return 1

    if missing:
        print(f"[GRAVITAS] Missing optional/GUI packages: {', '.join(missing)}")
        print(f"           Run: python run_gravitas.py --install-deps")
        return 1

    print("[GRAVITAS] Environment check PASSED.")
    return 0


def run_host(extra_args: list[str]) -> int:
    print("===================================================================")
    print("  GRAVITAS  |  6-DOF CDPR Host Controller & Telemetry Dashboard")
    print("===================================================================")
    cmd = [sys.executable, "-m", "python_host"] + extra_args
    return subprocess.call(cmd, cwd=ROOT_DIR, env=build_env())


def run_tests() -> int:
    env = build_env()
    suites = [
        ("Analytical Kinematics & Dynamics (11 tests)", os.path.join(VERIF_DIR, "verify_analytical.py")),
        ("MATLAB Reference Cross-Check (10 tests)", os.path.join(VERIF_DIR, "verify_against_matlab.py")),
        ("Gamepad, Homing & Landing Suite (10 tests)", os.path.join(VERIF_DIR, "test_gamepad.py")),
        ("Jetson FCC End-to-End Pipeline (7 tests)", os.path.join(IBVS_FCC_DIR, "test_end_to_end_pipeline.py")),
    ]
    for label, script in suites:
        print(f"\n--- Running: {label} ---")
        rc = subprocess.call([sys.executable, script], cwd=ROOT_DIR, env=env)
        if rc != 0:
            return rc
    print("\n[GRAVITAS] ALL 4 CORE VERIFICATION SUITES (38/38 TESTS) PASSED!")
    return 0


def run_montecarlo(extra_args: list[str]) -> int:
    return subprocess.call([sys.executable, MC_SCRIPT] + extra_args, cwd=ROOT_DIR, env=build_env())


def main() -> int:
    parser = argparse.ArgumentParser(description="GRAVITAS Unified Launcher")
    parser.add_argument("--tests", action="store_true", help="Run core verification suites")
    parser.add_argument("--montecarlo", action="store_true", help="Run 500-trial Monte Carlo simulation")
    parser.add_argument("--install-deps", action="store_true", help="Install host Python requirements")
    parser.add_argument("--check", action="store_true", help="Check environment and imports without opening GUI")
    args, unknown = parser.parse_known_args()

    if args.install_deps:
        return install_deps()
    if args.check:
        return check_environment()
    if args.tests:
        return run_tests()
    if args.montecarlo:
        return run_montecarlo(unknown)
    return run_host(unknown)


if __name__ == "__main__":
    raise SystemExit(main())
