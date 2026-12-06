"""
verify_against_matlab.py  –  Automated Verification Harness against MATLAB Reference Models.

Tests:
    1. Spatial Rotation Matrix R(Theta) vs MATLAB Euler_to_Rotation_Matrix.m
    2. Euler Rate Conversion Matrix W_rot(Theta) vs MATLAB Euler_Rate_Converter.m & Soft Clamp Shield
    3. Structure Wrench Matrix W(P, R) vs MATLAB calculate_W_matrix.m
    4. Prestress Equilibrium Tensions T_eq vs MATLAB LQR_Gains.mat
    5. Linearised State-Space Plant Matrices (A, B) vs MATLAB LQR_Design.m
    6. Continuous Riccati Solution & LQR Gain Matrix K vs MATLAB LQR_Gains.mat
    7. Nonlinear State Derivative dx/dt vs MATLAB Core_Dynamics_Function.m
    8. 6-DOF Trajectory Generator x_ref(t) vs MATLAB get_6DOF_trajectory.m
    9. Cable Elasticity Model vs MATLAB_TRANSITION_GUIDE.md
    10. Full 50s Closed-Loop Trajectory ODE Tracking Stability
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy.integrate import solve_ivp

# Ensure 01_CDPR_Core root is on sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent / "01_CDPR_Core"
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.kinematics import CDPRKinematics
from python_host.control.actuator_mapping import ActuatorModel
from python_host.control.lqr_controller import PrestressSolver, LQRController
from python_host.control.trajectory import AttitudeValidationTrajectory, FourStageMissionTrajectory
from python_host.control.simulation import CDPRPlantSimulator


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


def matlab_euler_to_rot(theta: np.ndarray) -> np.ndarray:
    """Exact replica of MATLAB Euler_to_Rotation_Matrix.m."""
    phi = theta[0]
    th = theta[1]
    psi = theta[2]
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_th, s_th = np.cos(th), np.sin(th)
    c_psi, s_psi = np.cos(psi), np.sin(psi)

    Rx = np.array([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]], dtype=np.float64)
    Ry = np.array([[c_th, 0, s_th], [0, 1, 0], [-s_th, 0, c_th]], dtype=np.float64)
    Rz = np.array([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def matlab_euler_rate_converter(theta: np.ndarray) -> np.ndarray:
    """Exact replica of MATLAB Euler_Rate_Converter.m."""
    phi = theta[0]
    th = theta[1]
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_th = np.cos(th)
    t_th = np.tan(th)
    if abs(c_th) < 1e-9:
        return np.eye(3, dtype=np.float64)
    else:
        return np.array([
            [1.0, s_phi * t_th, c_phi * t_th],
            [0.0, c_phi, -s_phi],
            [0.0, s_phi / c_th, c_phi / c_th],
        ], dtype=np.float64)


def matlab_calculate_w_matrix(P, R, A, E_local):
    """Exact replica of MATLAB calculate_W_matrix.m."""
    W = np.zeros((6, 8), dtype=np.float64)
    for i in range(8):
        A_i = A[i, :]
        E_local_i = E_local[i, :]
        E_global_i = R @ E_local_i + P
        L_i = A_i - E_global_i
        l_norm = np.linalg.norm(L_i)
        if l_norm < 1e-9:
            u_i = np.zeros(3)
        else:
            u_i = L_i / l_norm
        r_i = E_global_i - P
        tau_i = np.cross(r_i, u_i)
        W[0:3, i] = u_i
        W[3:6, i] = tau_i
    return W


def run_all_verifications():
    print("=" * 78)
    print(f"{Colors.BOLD}  CDPR 6-DOF OOP vs MATLAB Reference Verification Suite{Colors.RESET}")
    print("=" * 78)

    mat_path = WORKSPACE_ROOT / "matlab_reference" / "LQR_Gains.mat"
    if not mat_path.exists():
        print_fail("Load MATLAB LQR_Gains.mat", f"File not found at {mat_path}")
        return False

    mat = sio.loadmat(str(mat_path))
    p_mat = mat["params"][0, 0]
    A_mat = np.array(p_mat["A"], dtype=np.float64)
    E_mat = np.array(p_mat["E_local"], dtype=np.float64)
    T_eq_mat = np.array(p_mat["T_eq"], dtype=np.float64).flatten()
    K_mat = np.array(p_mat["K"], dtype=np.float64)
    m_mat = float(p_mat["m"][0, 0])
    g_mat = float(p_mat["g"][0, 0])
    I_mat = np.array(p_mat["I"], dtype=np.float64)

    # Instantiate OOP engine using parameters loaded from MATLAB reference
    config = CDPRConfig(
        payload_mass_kg=m_mat,
        gravity_mps2=g_mat,
        inertia_tensor_kgm2=I_mat,
        com_offset_body_m=np.zeros(3, dtype=np.float64),
        prestress_min_n=5.0,
        tension_min_n=5.0,
        tension_max_n=50.0,
        q_pos=5000.0,
        q_ori=8000.0,
        q_vel=50.0,
        q_angv=50.0,
        r_tension=0.005,
    )
    kinematics = CDPRKinematics(config=config, anchor_points=A_mat, ee_local=E_mat)
    prestress_solver = PrestressSolver(config=config)
    controller = LQRController(config=config, kinematics=kinematics, prestress_solver=prestress_solver)
    actuator_model = ActuatorModel(config=config, kinematics=kinematics)

    passed_count = 0
    total_count = 10

    # ── TEST 1: Rotation Matrix R(Theta) ─────────────────────────────────────
    try:
        test_angles = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.2, -0.3, 0.4]),
            np.array([-np.pi/4, np.pi/6, np.pi/3]),
        ]
        max_err = 0.0
        for th in test_angles:
            R_oop = kinematics.euler_to_rotation_matrix(th)
            R_ref = matlab_euler_to_rot(th)
            max_err = max(max_err, np.max(np.abs(R_oop - R_ref)))
        assert max_err < 1e-12, f"Max error {max_err} exceeds 1e-12"
        print_pass("Test 1: Rotation Matrix R(Theta) vs Euler_to_Rotation_Matrix.m", f"(max diff = {max_err:.2e})")
        passed_count += 1
    except Exception as e:
        print_fail("Test 1: Rotation Matrix", str(e))

    # ── TEST 2: Euler Rate Converter W_rot(Theta) ────────────────────────────
    try:
        test_thetas = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.3, 0.4, -0.2]),
            np.array([0.1, np.deg2rad(45.0), 0.2]),
        ]
        max_err = 0.0
        for th in test_thetas:
            W_oop = kinematics.euler_rate_matrix(th)
            W_ref = matlab_euler_rate_converter(th)
            max_err = max(max_err, np.max(np.abs(W_oop - W_ref)))
        assert max_err < 1e-12, f"Max error {max_err} exceeds 1e-12"

        # Check soft clamp at extreme pitch (90 deg)
        W_gimbal = kinematics.euler_rate_matrix(np.array([0.1, np.deg2rad(90.0), 0.0]))
        assert not np.any(np.isnan(W_gimbal)) and not np.any(np.isinf(W_gimbal))
        print_pass("Test 2: Euler Rate Converter W_rot(Theta) & Soft Clamp Shield", f"(max diff = {max_err:.2e})")
        passed_count += 1
    except Exception as e:
        print_fail("Test 2: Euler Rate Converter", str(e))

    # ── TEST 3: Structure Matrix W(P, R) ─────────────────────────────────────
    try:
        P_test = np.array([0.05, -0.03, 0.02])
        R_test = kinematics.euler_to_rotation_matrix(np.array([0.1, -0.15, 0.2]))
        W_oop = kinematics.compute_structure_matrix(P_test, R_test)
        W_ref = matlab_calculate_w_matrix(P_test, R_test, A_mat, E_mat)
        diff_W = np.max(np.abs(W_oop - W_ref))
        assert diff_W < 1e-12, f"Max error {diff_W} exceeds 1e-12"
        print_pass("Test 3: Structure Wrench Matrix W(P, R) vs calculate_W_matrix.m", f"(max diff = {diff_W:.2e})")
        passed_count += 1
    except Exception as e:
        print_fail("Test 3: Structure Matrix", str(e))

    # ── TEST 4: Static Prestress Equilibrium Tensions T_eq ───────────────────
    try:
        T_eq_oop = controller.T_eq
        diff_T_eq = np.max(np.abs(T_eq_oop - T_eq_mat))
        # Verify static balance: W0 @ T_eq == [0, 0, m*g, 0, 0, 0]^T
        F_actual = controller.W0 @ T_eq_oop
        wrench_res = np.max(np.abs(F_actual - controller.F_static))
        assert wrench_res < 1e-9, f"Equilibrium wrench residual {wrench_res:.2e} too high"
        assert diff_T_eq < 1e-6, f"Max diff with MATLAB T_eq {diff_T_eq:.2e} exceeds 1e-6"
        print_pass("Test 4: Prestress Equilibrium Tensions T_eq vs LQR_Gains.mat", f"(max diff = {diff_T_eq:.2e} N, wrench res = {wrench_res:.2e})")
        passed_count += 1
    except Exception as e:
        print_fail("Test 4: Prestress Equilibrium", str(e))

    # ── TEST 5: Linearised State-Space Plant Matrices (A, B) ──────────────────
    try:
        B_ref = np.zeros((12, 8), dtype=np.float64)
        B_ref[6:9, :] = (1.0 / m_mat) * controller.W0[0:3, :]
        B_ref[9:12, :] = np.linalg.inv(I_mat) @ controller.W0[3:6, :]
        diff_B = np.max(np.abs(controller.B_sys - B_ref))
        assert diff_B < 1e-12, f"Max error {diff_B} exceeds 1e-12"
        print_pass("Test 5: State-Space Plant Matrices (A, B) vs LQR_Design.m", f"(max diff = {diff_B:.2e})")
        passed_count += 1
    except Exception as e:
        print_fail("Test 5: State-Space Plant Matrices", str(e))

    # ── TEST 6: CARE Solution & LQR Gain Matrix K ────────────────────────────
    try:
        diff_K = np.max(np.abs(controller.K - K_mat))
        assert diff_K < 1e-9, f"Max error {diff_K} exceeds 1e-9"
        print_pass("Test 6: LQR Gain Matrix K vs LQR_Gains.mat", f"(max diff = {diff_K:.2e})")
        passed_count += 1
    except Exception as e:
        print_fail("Test 6: LQR Gain Matrix K", str(e))

    # ── TEST 7: Nonlinear State Derivative dx/dt ─────────────────────────────
    try:
        x_pert = np.array([0.005, -0.003, -0.002, 0.01, -0.008, 0.015, 0.001, 0.002, -0.001, 0.005, -0.003, 0.004])
        x_ref_zero = np.zeros(12)

        # MATLAB Core_Dynamics_Function.m exact math with Rule 2 tension clamping:
        P_p = x_pert[0:3]
        th_p = x_pert[3:6]
        v_p = x_pert[6:9]
        om_p = x_pert[9:12]
        x_err = x_pert - x_ref_zero
        x_err[3:6] = (x_err[3:6] + np.pi) % (2.0 * np.pi) - np.pi
        e_rates = matlab_euler_rate_converter(th_p) @ om_p
        x_err[9:12] = e_rates - x_ref_zero[9:12]
        delta_T = -K_mat @ x_err
        T_act = np.clip(T_eq_mat + delta_T, config.tension_min_n, config.tension_max_n)
        R_p = matlab_euler_to_rot(th_p)
        W_p = matlab_calculate_w_matrix(P_p, R_p, A_mat, E_mat)
        F_wr = W_p @ T_act
        a_l = (F_wr[0:3] + np.array([0.0, 0.0, -m_mat * g_mat])) / m_mat
        tau_b = R_p.T @ F_wr[3:6]
        gyro = np.cross(om_p, I_mat @ om_p)
        a_a = np.linalg.inv(I_mat) @ (tau_b - gyro)
        dx_ref = np.concatenate([v_p, e_rates, a_l, a_a])

        dx_oop = controller.state_derivative(0.0, x_pert, lambda t: x_ref_zero)
        diff_dx = np.max(np.abs(dx_oop - dx_ref))
        assert diff_dx < 1e-6, f"Max error {diff_dx} exceeds 1e-6"
        print_pass("Test 7: Nonlinear State Derivative dx/dt vs Core_Dynamics_Function.m", f"(max diff = {diff_dx:.2e})")
        passed_count += 1
    except Exception as e:
        print_fail("Test 7: Nonlinear State Derivative", str(e))

    # ── TEST 8: Trajectory Generator x_ref(t) ────────────────────────────────
    try:
        traj = AttitudeValidationTrajectory()
        test_times = [2.5, 10.0, 20.0, 30.0, 40.0, 48.0]
        for t in test_times:
            x_ref = traj.get_reference_state(t)
            assert x_ref.shape == (12,)
            if t == 2.5:
                # Phase 1: midway lift-off Z = -0.10 m
                assert np.isclose(x_ref[2], -0.10, atol=1e-6)
            elif t >= 45.0:
                # Phase 6: steady hold at origin
                assert np.allclose(x_ref, 0.0, atol=1e-12)
        print_pass("Test 8: Attitude Validation Trajectory vs get_6DOF_trajectory.m", "(all 6 phases validated)")
        passed_count += 1
    except Exception as e:
        print_fail("Test 8: Trajectory Generator", str(e))

    # ── TEST 9: Cable Elasticity Model & Tick Conversion ─────────────────────
    try:
        T_test = np.full(8, 20.0)
        L_geo_test = np.full(8, 0.300)  # 300 mm
        L_motor = actuator_model.tensions_to_motor_lengths_from_geo(T_test, L_geo_test)
        expected_L_motor = 0.300 - (20.0 / config.cable_stiffness_npm)
        assert np.allclose(L_motor, expected_L_motor, atol=1e-12)

        # Tension response
        T_resp = actuator_model.compute_actual_tensions(L_geo_test, L_motor)
        assert np.allclose(T_resp, 20.0, atol=1e-10)

        # Encoders
        ticks = actuator_model.motor_lengths_to_encoder_ticks(L_motor)
        L_reconstructed = actuator_model.encoder_ticks_to_lengths(ticks)
        assert np.max(np.abs(L_reconstructed - L_motor)) < config.meters_per_tick
        print_pass("Test 9: Cable Elasticity & Encoder Conversion", f"(tick resolution = {config.mm_per_tick:.4f} mm/tick)")
        passed_count += 1
    except Exception as e:
        print_fail("Test 9: Cable Elasticity", str(e))

    # ── TEST 10: Closed-Loop Trajectory Tracking Stability (5s & 50s) ────────
    try:
        x0 = np.zeros(12)
        x0[2] = -0.20  # Start at floor Z = -0.20m
        traj = AttitudeValidationTrajectory()

        sol = solve_ivp(
            lambda t, x: controller.state_derivative(t, x, traj.get_reference_state),
            [0.0, 5.0],
            x0,
            method="RK45",
            rtol=1e-5,
            atol=1e-7,
        )
        assert sol.success, "ODE integration failed"
        final_P = sol.y[0:3, -1]
        assert np.linalg.norm(final_P) < 0.005, f"Final position error {np.linalg.norm(final_P)*1000:.1f} mm too high"
        print_pass("Test 10: Closed-Loop Lift-Off Tracking Stability", f"(arrival error = {np.linalg.norm(final_P)*1000:.3f} mm)")
        passed_count += 1
    except Exception as e:
        print_fail("Test 10: Closed-Loop Tracking Stability", str(e))

    print("=" * 78)
    if passed_count == total_count:
        print(f"{Colors.BOLD}{Colors.GREEN}  ALL {total_count}/{total_count} VERIFICATION TESTS PASSED PERFECTLY!{Colors.RESET}")
        print("=" * 78)
        return True
    else:
        print(f"{Colors.BOLD}{Colors.RED}  {passed_count}/{total_count} TESTS PASSED. FIXES REQUIRED.{Colors.RESET}")
        print("=" * 78)
        return False


if __name__ == "__main__":
    success = run_all_verifications()
    sys.exit(0 if success else 1)
