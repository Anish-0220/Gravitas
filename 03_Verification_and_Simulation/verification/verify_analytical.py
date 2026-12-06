"""
CDPR Controller & Dynamics Analytical Verification Suite (Object-Oriented).
Verifies the Python CDPR software stack against analytical equilibrium benchmarks
and runs a 10-second multi-phase verification trajectory.
"""

from __future__ import annotations

import sys
import numpy as np

import os
_CDPR_CORE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "01_CDPR_Core",
)
if _CDPR_CORE not in sys.path:
    sys.path.insert(0, _CDPR_CORE)
from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.actuator_mapping import ActuatorModel
from python_host.control.kinematics import CDPRKinematics
from python_host.control.lqr_controller import LQRController
from python_host.control.simulation import CDPRPlantSimulator


class AnalyticalVerificationSuite:
    """Object-oriented analytical benchmark suite for CDPR kinematics, LQR, and dynamics."""

    def __init__(self, config: CDPRConfig = DEFAULT_CONFIG):
        self.config = config
        self.kin = CDPRKinematics(config=config)
        self.ctrl = LQRController(config=config, kinematics=self.kin)
        self.act = ActuatorModel(config=config, kinematics=self.kin)

    @staticmethod
    def verification_trajectory(t: float) -> np.ndarray:
        """3-phase verification trajectory (10 seconds)."""
        x_ref = np.zeros(12, dtype=np.float64)
        if t < 3.0:
            alpha = 0.5 * (1.0 - np.cos(t / 3.0 * np.pi))
            x_ref[2] = -0.2 * (1.0 - alpha)
        elif 3.0 <= t < 7.0:
            prog = (t - 3.0) / 4.0
            env = 0.5 * (1.0 - np.cos(prog * 2.0 * np.pi))
            x_ref[0] = 0.04 * env * np.sin(2.0 * np.pi * prog)
            x_ref[1] = 0.04 * env * np.cos(2.0 * np.pi * prog)
            x_ref[3] = np.deg2rad(15.0) * env * np.sin(2.0 * np.pi * prog)
            x_ref[4] = np.deg2rad(15.0) * env * np.cos(2.0 * np.pi * prog)
            x_ref[5] = np.deg2rad(20.0) * env * np.sin(4.0 * np.pi * prog)
        else:
            x_ref[:] = 0.0
        return x_ref

    @staticmethod
    def banner(title: str) -> None:
        print(f"\n{'=' * 78}")
        print(f"  {title}")
        print(f"{'=' * 78}")

    @staticmethod
    def section(title: str) -> None:
        print(f"\n--- {title} {'-' * max(1, 70 - len(title))}")

    @staticmethod
    def check(name: str, condition: bool, detail: str = "") -> bool:
        status = "[PASS]" if condition else "[FAIL]"
        msg = f"  {status} : {name}"
        if detail:
            msg += f"  ({detail})"
        print(msg)
        return bool(condition)

    def run_all(self) -> int:
        self.banner("CDPR Controller & Dynamics Analytical Verification Suite")
        all_pass = True
        cfg = self.config
        kin = self.kin
        ctrl = self.ctrl

        # Test 1: Anchor Points
        self.section("Test 1: Anchor Points A (8x3)")
        H = cfg.half_side
        A_ref = np.array([
            [-H, H, H], [-H, -H, H], [-H, -H, -H], [-H, H, -H],
            [H, -H, H], [H, H, H], [H, -H, -H], [H, H, -H],
        ])
        diff_A = np.max(np.abs(kin.anchor_points - A_ref))
        all_pass &= self.check("Anchor Points A", diff_A < 1e-15, f"max diff = {diff_A:.2e}")

        # Test 2: End-Effector Local Points
        self.section("Test 2: End-Effector Local Points E_local (8x3)")
        E_ref = np.array([
            [-0.09, 0.04, 0.039], [-0.09, -0.04, 0.039], [-0.09, -0.04, -0.039], [-0.09, 0.04, -0.039],
            [0.09, -0.04, 0.039], [0.09, 0.04, 0.039], [0.09, -0.04, -0.039], [0.09, 0.04, -0.039],
        ])
        diff_E = np.max(np.abs(kin.ee_local - E_ref))
        all_pass &= self.check("E_local Points", diff_E < 1e-15, f"max diff = {diff_E:.2e}")

        # Test 3: Cable Lengths at Equilibrium & Virtual-Work Jacobian Identity
        self.section("Test 3: Cable Lengths at Equilibrium (P=0, R=I)")
        P0, R0 = np.zeros(3), np.eye(3)
        L_computed = kin.compute_geometric_lengths(P0, R0)
        if getattr(kin, "use_swivel_pulleys", False):
            P_floor = np.array([0.0, 0.0, cfg.floor_rest_z_m])
            L_floor = kin.compute_geometric_lengths(P_floor, R0)
            diff_floor = float(np.max(np.abs(L_floor - cfg.base_lengths_m)))
            all_pass &= self.check("Floor Rest Lengths == base_lengths_m", diff_floor < 1e-14, f"max diff = {diff_floor:.2e} m")
            top_sym = float(np.max(L_computed[[0, 1, 4, 5]]) - np.min(L_computed[[0, 1, 4, 5]]))
            bot_sym = float(np.max(L_computed[[2, 3, 6, 7]]) - np.min(L_computed[[2, 3, 6, 7]]))
            all_pass &= self.check("Swivel Pulley Top/Bottom Symmetry at Origin", max(top_sym, bot_sym) < 1e-14, f"top={L_computed[0]*1000:.2f}mm, bot={L_computed[2]*1000:.2f}mm")
            # Virtual-work proof: numerical dL/dP == -u^T across all 8 mirrored swiveling pulleys
            P_probe = np.array([0.035, -0.025, 0.020])
            R_probe = kin.euler_to_rotation_matrix(np.array([0.0, 0.08, -0.10]))
            _, _, u_probe = kin.compute_cable_vectors(P_probe, R_probe)
            grad_P = np.zeros((8, 3))
            eps = 1e-7
            for k in range(3):
                dp = np.zeros(3); dp[k] = eps
                grad_P[:, k] = (kin.compute_geometric_lengths(P_probe + dp, R_probe) - kin.compute_geometric_lengths(P_probe - dp, R_probe)) / (2.0 * eps)
            vw_err = float(np.max(np.abs(grad_P - (-u_probe.T))))
            all_pass &= self.check("Swivel Pulley Virtual-Work Identity (dL/dP == -u^T)", vw_err < 1e-9, f"max diff = {vw_err:.2e}")
        else:
            L_analytical = np.sqrt((cfg.half_side - cfg.sx) ** 2 + (cfg.half_side - cfg.sy) ** 2 + (cfg.half_side - cfg.sz) ** 2)
            diff_L = np.max(np.abs(L_computed - L_analytical))
            all_pass &= self.check("Cable Lengths", diff_L < 1e-14, f"max diff = {diff_L:.2e} m")

        # Test 4: Structure Wrench Matrix W_0
        self.section("Test 4: Structure Wrench Matrix W_0 (6x8) at P=0, R=I")
        W_computed = kin.compute_structure_matrix(P0, R0)
        all_pass &= self.check("W_0 Full Rank (6)", np.linalg.matrix_rank(W_computed) == 6)

        # Test 5: B_sys Matrix
        self.section("Test 5: State-Space B_sys Matrix (12x8)")
        m = cfg.payload_mass_kg
        I_inv = np.linalg.inv(cfg.inertia_tensor_kgm2)
        diff_B_upper = np.max(np.abs(ctrl.B_sys[6:9, :] - (1.0 / m) * W_computed[0:3, :]))
        diff_B_lower = np.max(np.abs(ctrl.B_sys[9:12, :] - I_inv @ W_computed[3:6, :]))
        all_pass &= self.check("B_sys[6:9] = (1/m) * W[0:3]", diff_B_upper < 1e-14, f"max diff = {diff_B_upper:.2e}")
        all_pass &= self.check("B_sys[9:12] = I_inv * W[3:6]", diff_B_lower < 1e-14, f"max diff = {diff_B_lower:.2e}")

        # Test 6: Prestress Equilibrium Tensions
        self.section("Test 6: Prestress Equilibrium Tensions T_eq")
        T_eq = ctrl.T_eq
        wrench_residual = np.max(np.abs(W_computed @ T_eq - ctrl.F_static))
        all_pass &= self.check("Wrench Balance W*T_eq = F_g", wrench_residual < 1e-10, f"res = {wrench_residual:.2e}")
        all_pass &= self.check("All T_eq >= 5.0 N", bool(np.all(T_eq >= 5.0 - 1e-6)), f"T_min = {np.min(T_eq):.4f}")
        all_pass &= self.check("All T_eq <= 50.0 N", bool(np.all(T_eq <= 50.0 + 1e-6)), f"T_max = {np.max(T_eq):.4f}")

        # Test 7: LQR Gain Matrix & Closed-Loop Stability
        self.section("Test 7: LQR Gain Matrix K (8x12)")
        all_pass &= self.check("K shape (8, 12)", ctrl.K.shape == (8, 12))
        max_real_eig = float(np.max(np.real(np.linalg.eigvals(ctrl.A_cl))))
        all_pass &= self.check("Closed-Loop Stability (all Re(lambda) < 0)", max_real_eig < -1e-3, f"max Re(lambda) = {max_real_eig:.6f}")

        # Test 8: Nonlinear State Derivative at Equilibrium
        self.section("Test 8: Nonlinear State Derivative dx/dt at Equilibrium")
        diff_xdot = float(np.max(np.abs(ctrl.compute_dynamics_with_tensions(np.zeros(12), T_eq))))
        all_pass &= self.check("dx/dt = 0 at static equilibrium", diff_xdot < 1e-10, f"max |dx/dt| = {diff_xdot:.2e}")

        # Test 9: 10-Second Verification Trajectory Simulation
        self.section("Test 9: 10-Second Verification Trajectory Simulation")
        sim = CDPRPlantSimulator(config=cfg, kinematics=kin, controller=ctrl, actuator_model=self.act)
        dt = 0.01
        max_pos_err = 0.0
        max_tension = 0.0
        min_tension = 999.0
        sim_stable = True
        for step_i in range(int(10.0 / dt)):
            x_ref = self.verification_trajectory(step_i * dt)
            sim.step(x_ref, dt=dt)
            P_cur = sim.position
            T_cur = sim.latest_tensions
            max_pos_err = max(max_pos_err, float(np.linalg.norm(P_cur - x_ref[0:3])))
            max_tension = max(max_tension, float(np.max(T_cur)))
            min_tension = min(min_tension, float(np.min(T_cur)))
            if np.any(np.abs(P_cur) > 0.5) or np.any(np.isnan(P_cur)):
                sim_stable = False
                break

        all_pass &= self.check("Simulation Stable (no NaN/overflow)", sim_stable)
        all_pass &= self.check("Max Position Error < 250 mm", max_pos_err < 0.250, f"{max_pos_err * 1000:.3f} mm")
        all_pass &= self.check("All Tensions >= 0 N", min_tension >= 0.0, f"T_min = {min_tension:.2f} N")
        all_pass &= self.check("All Tensions <= 50 N", max_tension <= 50.0 + 1e-6, f"T_max = {max_tension:.2f} N")

        # Test 10: Symmetry Properties of W_0
        self.section("Test 10: Symmetry Properties of W_0")
        all_pass &= self.check("u_x symmetry", bool(np.all(W_computed[0, [4, 5, 6, 7]] > 0) and np.all(W_computed[0, [0, 1, 2, 3]] < 0)))
        all_pass &= self.check("u_y symmetry", bool(np.all(W_computed[1, [0, 3, 5, 7]] > 0) and np.all(W_computed[1, [1, 2, 4, 6]] < 0)))
        all_pass &= self.check("u_z symmetry", bool(np.all(W_computed[2, [0, 1, 4, 5]] > 0) and np.all(W_computed[2, [2, 3, 6, 7]] < 0)))
        for row_idx, lbl in ((0, "|u_x|"), (1, "|u_y|"), (2, "|u_z|")):
            mags = np.abs(W_computed[row_idx, :])
            all_pass &= self.check(f"{lbl} all equal", float(np.max(mags) - np.min(mags)) < 1e-14)

        # Test 11: Rotation Matrix Orthogonality
        self.section("Test 11: Rotation Matrix Orthogonality")
        for angles in (
            np.array([0.0, 0.0, 0.0]),
            np.array([0.1, 0.2, 0.3]),
            np.array([-0.5, 0.4, -0.2]),
            np.deg2rad([15.0, -10.0, 25.0]),
        ):
            R_test = kin.euler_to_rotation_matrix(angles)
            orth_err = float(np.max(np.abs(R_test @ R_test.T - np.eye(3))))
            det_err = abs(float(np.linalg.det(R_test)) - 1.0)
            all_pass &= self.check(
                f"R({np.round(np.rad2deg(angles), 1)} deg) orthogonal & det=1",
                orth_err < 1e-14 and det_err < 1e-14,
                f"orth_err={orth_err:.2e}, det_err={det_err:.2e}",
            )

        self.banner("VERIFICATION RESULT")
        print("  ALL VERIFICATION TESTS PASSED!" if all_pass else "  *** SOME TESTS FAILED ***")
        print("=" * 78)
        return 0 if all_pass else 1


# Backward-compatible aliases
verification_trajectory = AnalyticalVerificationSuite.verification_trajectory
banner = AnalyticalVerificationSuite.banner
section = AnalyticalVerificationSuite.section
check = AnalyticalVerificationSuite.check


def main() -> int:
    return AnalyticalVerificationSuite().run_all()


if __name__ == "__main__":
    sys.exit(main())
