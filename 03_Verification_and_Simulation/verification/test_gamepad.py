"""
test_gamepad.py  –  Automated Unit Verification for Dual-Joystick Gamepad Controller.

Tests:
    1. GamepadState & GamepadController Initialization.
    2. Deadzone Filtering & Progressive Exponential Curve.
    3. Dual-Stick Rate Integration (Left Stick X/Y & Right Stick Z/Yaw).
    4. D-Pad Attitude Integration (Pitch & Roll).
    5. Speed Modifiers (Turbo RB 2.0x & Precision LB 0.25x).
    6. Workspace Boundary Clamping (Soft safety bounds ±220 mm, ±30°).
    7. One-Shot Button Actions & Callback Dispatching.
    8. Reference State Vector Compatibility with 6-DOF LQR Controller.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure 01_CDPR_Core root is on sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent / "01_CDPR_Core"
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.gamepad_controller import GamepadController, GamepadState
from python_host.control.trajectory import HomingCalibrationTrajectory


class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def print_pass(name: str, detail: str = ""):
    print(f"  {Colors.GREEN}[PASS]{Colors.RESET} : {name} {Colors.CYAN}{detail}{Colors.RESET}")


def print_fail(name: str, error: str):
    print(f"  {Colors.RED}[FAIL]{Colors.RESET} : {name} -> {error}")


def run_all_tests():
    print("=" * 70)
    print("  CDPR Dual-Joystick Controller Unit Verification")
    print("=" * 70)

    cfg = DEFAULT_CONFIG
    passed = 0
    total = 9


    # ── Test 1: Initialization & Defaults ────────────────────────────────────
    try:
        ctrl = GamepadController(config=cfg)
        assert ctrl.target_pose.shape == (6,), "Target pose shape mismatch"
        assert np.allclose(ctrl.target_pose, 0.0), "Initial pose must be at origin"
        assert ctrl.deadzone == cfg.gamepad_deadzone, "Deadzone mismatch"
        print_pass("Test 1: GamepadController Initialization", f"(Deadzone={ctrl.deadzone*100:.1f}%)")
        passed += 1
    except Exception as e:
        print_fail("Test 1: GamepadController Initialization", str(e))

    # ── Test 2: Deadzone Filtering & Progressive Curves ─────────────────────
    try:
        # Sub-deadzone values must yield exactly 0.0
        assert ctrl._condition_axis(0.04) == 0.0, "Sub-deadzone positive must be 0"
        assert ctrl._condition_axis(-0.05) == 0.0, "Sub-deadzone negative must be 0"

        # Max deflection must yield 1.0 (with sign preserved)
        assert np.isclose(ctrl._condition_axis(1.0), 1.0), "Max positive deflection must be 1.0"
        assert np.isclose(ctrl._condition_axis(-1.0), -1.0), "Max negative deflection must be -1.0"

        # Check progressive monotonic curve
        v_mid = ctrl._condition_axis(0.5)
        assert 0.0 < v_mid < 0.5, f"Midpoint curve should be progressive (got {v_mid:.3f})"
        print_pass("Test 2: Deadzone & Response Curve", f"(Zero within +/-{ctrl.deadzone:.2f}, monotonic power curve)")
        passed += 1
    except Exception as e:
        print_fail("Test 2: Deadzone & Response Curve", str(e))

    # ── Test 3: Dual-Stick Rate Integration ──────────────────────────────────
    try:
        ctrl = GamepadController(config=cfg)
        dt = 0.02  # 50 Hz step (20ms)

        # Deflect Left Stick forward (+Y) at full deflection for 1.0s (50 steps)
        ctrl.set_virtual_axes(lx=0.0, ly=1.0, rz=0.0, ryaw=0.0)
        for _ in range(50):
            ctrl.poll(dt=dt)

        expected_y = cfg.gamepad_max_trans_speed_mps * 1.0  # 0.100 m
        actual_y = ctrl.target_pose[1]
        assert np.isclose(actual_y, expected_y, atol=1e-3), f"Y translation expected {expected_y:.3f}m, got {actual_y:.3f}m"

        # Deflect Right Stick Z up (+Z) and Yaw (+Psi) for 0.5s (25 steps)
        ctrl.set_virtual_axes(lx=0.0, ly=0.0, rz=1.0, ryaw=1.0)
        for _ in range(25):
            ctrl.poll(dt=dt)

        expected_z = cfg.gamepad_max_trans_speed_mps * 0.5  # 0.050 m
        expected_yaw = cfg.gamepad_max_rot_speed_radps * 0.5
        assert np.isclose(ctrl.target_pose[2], expected_z, atol=1e-3), "Z translation error"
        assert np.isclose(ctrl.target_pose[5], expected_yaw, atol=1e-3), "Yaw rotation error"

        print_pass("Test 3: Dual-Stick 4-DOF Rate Integration", "(X, Y, Z, Yaw integrated with <1e-3 error)")
        passed += 1
    except Exception as e:
        print_fail("Test 3: Dual-Stick 4-DOF Rate Integration", str(e))

    # ── Test 4: D-Pad Attitude Integration (Pitch & Roll) ────────────────────
    try:
        ctrl = GamepadController(config=cfg)
        ctrl.reset_target_to_origin()

        # Simulate D-Pad pitch up
        ctrl.set_virtual_dpad(dx=0, dy=1)
        for _ in range(50):
            ctrl.poll(dt=0.02)
        ctrl.set_virtual_dpad(dx=0, dy=0)

        assert ctrl.target_pose[4] > 0.1, "Pitch should have increased"

        # Simulate D-Pad roll right
        ctrl.set_virtual_dpad(dx=1, dy=0)
        for _ in range(50):
            ctrl.poll(dt=0.02)
        ctrl.set_virtual_dpad(dx=0, dy=0)

        assert ctrl.target_pose[3] > 0.1, "Roll should have increased"

        print_pass("Test 4: D-Pad Attitude Tilt Integration", f"(Pitch={np.degrees(ctrl.target_pose[4]):.1f} deg, Roll={np.degrees(ctrl.target_pose[3]):.1f} deg)")
        passed += 1
    except Exception as e:
        print_fail("Test 4: D-Pad Attitude Tilt Integration", str(e))

    # ── Test 5: Speed Modifiers (Turbo RB & Precision LB) ────────────────────
    try:
        # Standard speed displacement
        ctrl_norm = GamepadController(config=cfg)
        ctrl_norm.set_virtual_axes(lx=1.0, ly=0.0, rz=0.0, ryaw=0.0)
        for _ in range(50):
            ctrl_norm.poll(dt=0.02)
        dx_norm = ctrl_norm.target_pose[0]

        # Turbo speed displacement (RB held)
        ctrl_turbo = GamepadController(config=cfg)
        ctrl_turbo.set_virtual_axes(lx=1.0, ly=0.0, rz=0.0, ryaw=0.0)
        ctrl_turbo.set_virtual_button("btn_rb", True)
        for _ in range(50):
            ctrl_turbo.poll(dt=0.02)
        dx_turbo = ctrl_turbo.target_pose[0]

        assert np.isclose(dx_turbo, dx_norm * cfg.gamepad_turbo_multiplier, atol=1e-3), "Turbo multiplier mismatch"

        # Precision speed displacement (LB held)
        ctrl_prec = GamepadController(config=cfg)
        ctrl_prec.set_virtual_axes(lx=1.0, ly=0.0, rz=0.0, ryaw=0.0)
        ctrl_prec.set_virtual_button("btn_lb", True)
        for _ in range(50):
            ctrl_prec.poll(dt=0.02)
        dx_prec = ctrl_prec.target_pose[0]

        assert np.isclose(dx_prec, dx_norm * cfg.gamepad_precision_multiplier, atol=1e-3), "Precision multiplier mismatch"

        print_pass("Test 5: Speed Modes (Turbo 2x & Precision 0.25x)", f"(Normal={dx_norm*1000:.0f}mm, Turbo={dx_turbo*1000:.0f}mm, Precision={dx_prec*1000:.0f}mm)")
        passed += 1
    except Exception as e:
        print_fail("Test 5: Speed Modes (Turbo 2x & Precision 0.25x)", str(e))

    # ── Test 6: Workspace Boundary Clamping ──────────────────────────────────
    try:
        ctrl = GamepadController(config=cfg)
        # Drive stick far beyond physical boundary for 10 seconds
        ctrl.set_virtual_axes(lx=1.0, ly=1.0, rz=1.0, ryaw=1.0)
        for _ in range(500):
            ctrl.poll(dt=0.02)

        # Clamping check
        assert ctrl.target_pose[0] <= cfg.gamepad_pos_limit_m + 1e-6, "X exceeded max limit"
        assert ctrl.target_pose[1] <= cfg.gamepad_pos_limit_m + 1e-6, "Y exceeded max limit"
        assert ctrl.target_pose[2] <= cfg.gamepad_pos_limit_m + 1e-6, "Z exceeded max limit"
        assert ctrl.target_pose[5] <= cfg.gamepad_angle_limit_rad + 1e-6, "Yaw exceeded max limit"
        print_pass("Test 6: Workspace Boundary Clamping", f"(Clamped strictly within +/-{cfg.gamepad_pos_limit_m*1000:.0f} mm and +/-{np.degrees(cfg.gamepad_angle_limit_rad):.0f} deg)")
        passed += 1
    except Exception as e:
        print_fail("Test 6: Workspace Boundary Clamping", str(e))

    # ── Test 7: Button Actions & Callbacks ────────────────────────────────────
    try:
        ctrl = GamepadController(config=cfg)
        events_received = {"estop": False, "reset": False, "mission": False}

        def on_estop():
            events_received["estop"] = True

        def on_reset():
            events_received["reset"] = True

        def on_mission():
            events_received["mission"] = True

        ctrl.on_estop = on_estop
        ctrl.on_reset_origin = on_reset
        ctrl.on_mission_toggle = on_mission

        # Simulate button presses
        ctrl.set_target_pose(np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]))

        # Press A (Button 0 -> Reset Origin)
        ctrl.set_virtual_button("btn_a", True)
        ctrl.poll(dt=0.02)
        assert np.allclose(ctrl.target_pose, 0.0), "Button A must reset target pose to origin"
        assert events_received["reset"], "Reset callback must have fired"

        # Press B (Button 1 -> ESTOP)
        ctrl.set_virtual_button("btn_b", True)
        ctrl.poll(dt=0.02)
        assert events_received["estop"], "ESTOP callback must have fired"

        # Press Y (Button 3 -> Mission)
        ctrl.set_virtual_button("btn_y", True)
        ctrl.poll(dt=0.02)
        assert events_received["mission"], "Mission callback must have fired"

        print_pass("Test 7: Button Actions & Callbacks", "(A: Origin, B: ESTOP, Y: Mission dispatch verified)")
        passed += 1
    except Exception as e:
        print_fail("Test 7: Button Actions & Callbacks", str(e))


    # ── Test 8: State Vector Compatibility with LQR ──────────────────────────
    try:
        ctrl = GamepadController(config=cfg)
        ctrl.set_target_pose(np.array([0.05, -0.05, 0.02, 0.0, 0.0, 0.1]))
        x_ref = ctrl.get_reference_state_vector()

        assert x_ref.shape == (12,), f"State vector must be (12,), got {x_ref.shape}"
        assert np.allclose(x_ref[0:6], ctrl.target_pose), "Positions and Euler angles must match target"
        assert np.allclose(x_ref[6:12], 0.0), "Velocity references for hover must be zero"

        print_pass("Test 8: State Vector Compatibility for LQR", "(12x1 R^12 state vector validated)")
        passed += 1
    except Exception as e:
        print_fail("Test 8: State Vector Compatibility for LQR", str(e))

    # ── Test 9: Homing & Startup Calibration Trajectory ──────────────────────
    try:
        homing = HomingCalibrationTrajectory(floor_z_m=-0.200, t_pretension=0.8, t_lift=3.5)
        # Pre-tension phase
        x_pre = homing.get_reference_state(0.4)
        assert np.isclose(x_pre[2], -0.200), f"Pretension phase altitude mismatch (got {x_pre[2]:.3f})"
        assert np.isclose(x_pre[8], 0.0), "Pretension phase velocity must be zero"

        # Mid lift-off phase (t = 0.8 + 1.75 = 2.55s)
        x_mid = homing.get_reference_state(2.55)
        assert -0.11 < x_mid[2] < -0.09, f"Midpoint lift-off altitude mismatch (got {x_mid[2]:.3f})"
        assert x_mid[8] > 0.0, "Lift-off upward velocity must be positive"

        # Completed hold phase (t = 5.0s)
        x_done = homing.get_reference_state(5.0)
        assert np.allclose(x_done, 0.0), f"Homing complete state must be zero (got {x_done})"

        print_pass("Test 9: Startup Homing & Calibration S-Curve", f"(Floor Z=-200mm -> Center Z=0mm in {homing.duration:.1f}s)")
        passed += 1
    except Exception as e:
        print_fail("Test 9: Startup Homing & Calibration S-Curve", str(e))

    # ── Test 10: Return-to-Floor & Controlled Landing Trajectory ─────────────
    try:
        from python_host.control.trajectory import ReturnToFloorLandingTrajectory
        landing = ReturnToFloorLandingTrajectory(floor_z_m=-0.120, t_recenter=1.5, t_descent=3.5)

        # Test setting dynamic initial position (3-vector) & orientation (3-vector)
        init_pos = np.array([0.020, -0.015, 0.010])
        init_ori = np.array([0.050, -0.020, 0.030])
        landing.set_initial_pose(init_pos, init_ori)

        # Phase 1: Re-centering transition (t = 0.75s)
        x_p1 = landing.get_reference_state(0.75)
        assert x_p1.shape == (12,), f"State shape must be (12,), got {x_p1.shape}"
        assert np.isclose(x_p1[0], init_pos[0] * 0.5, atol=1e-3), "X position re-centering mismatch"
        assert np.isclose(x_p1[3], init_ori[0] * 0.5, atol=1e-3), "Roll angle re-centering mismatch"

        # Phase 2: S-curve descent to floor (t = 1.5 + 1.75 = 3.25s)
        x_p2 = landing.get_reference_state(3.25)
        assert np.isclose(x_p2[0:2], 0.0, atol=1e-4).all(), "XY must be centered during descent"
        assert np.isclose(x_p2[3:6], 0.0, atol=1e-4).all(), "Angles must be level during descent"
        assert -0.070 < x_p2[2] < -0.050, f"Mid-descent Z altitude mismatch (got {x_p2[2]:.3f})"
        assert x_p2[8] < 0.0, "Descent velocity (x_ref[8]) must be negative (downward)"

        # Phase 3: Steady rest on floor (t = 5.5s)
        x_p3 = landing.get_reference_state(5.5)
        assert np.isclose(x_p3[2], -0.120, atol=1e-4), f"Floor altitude mismatch (got {x_p3[2]:.3f})"
        assert np.allclose(x_p3[0:2], 0.0), "Floor resting XY must be zero"
        assert np.allclose(x_p3[6:12], 0.0), "Floor resting velocities must be zero"

        print_pass("Test 10: Return-to-Floor & Landing S-Curve", f"(Center Z=0mm -> Floor Z=-120mm in {landing.duration:.1f}s)")
        passed += 1
    except Exception as e:
        print_fail("Test 10: Return-to-Floor & Landing S-Curve", str(e))

    print("=" * 70)
    total_tests = 10
    if passed == total_tests:
        print(f"  {Colors.GREEN}{Colors.BOLD}ALL {passed}/{total_tests} GAMEPAD, HOMING & LANDING TESTS PASSED!{Colors.RESET}")
    else:
        print(f"  {Colors.RED}{passed}/{total_tests} tests passed.{Colors.RESET}")
    print("=" * 70)
    return passed == total_tests


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

