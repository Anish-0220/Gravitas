"""
lqr_controller.py  –  Object-Oriented LQR Controller & Prestress Solver for the CDPR.

Provides:
    • PrestressSolver  --  Solves static equilibrium cable tensions via minimum-norm
                          bounded Quadratic Programming (matching MATLAB lsqlin).
    • LQRController    --  Linearises 6-DOF plant, solves Continuous Algebraic
                          Riccati Equation (CARE), executes active tension feedback
                          control, and models full nonlinear rigid-body dynamics.

All calculations use SI units: meters (m), radians (rad), seconds (s),
Newtons (N), and Newton-meters (N·m).
"""

from __future__ import annotations

from typing import Optional, Tuple, List
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize, lsq_linear

from python_host.config import (
    CDPRConfig, DEFAULT_CONFIG,
    ANCHOR_POINTS, E_LOCAL, PAYLOAD_MASS, GRAVITY,
    INERTIA_TENSOR, NUM_CABLES,
    Q_POS, Q_ORI, Q_VEL, Q_ANGV, R_TENSION,
    T_MIN, T_MAX,
)
from python_host.control.kinematics import (
    CDPRKinematics, euler_to_rotation_matrix,
    euler_rate_matrix, compute_structure_matrix,
)


class PrestressSolver:
    """
    Solves static equilibrium cable prestress tensions subject to Skelton stability bounds.

    Optimization Formulation (matches MATLAB LQR_Design.m):
        min  0.5 * ||T||_2^2
        s.t. W(P, R) · T = F_wrench_static
             T_min <= T_i <= T_max  for i = 1..8
    """

    def __init__(self, config: Optional[CDPRConfig] = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.t_min = getattr(self.config, "prestress_min_n", self.config.tension_min_n)
        self.t_max = self.config.tension_max_n

    def solve(
        self,
        W: np.ndarray,
        F_static: np.ndarray,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> np.ndarray:
        """
        Solve for minimum-norm equilibrium cable tensions.

        Parameters
        ----------
        W        : (6, 8) structure wrench matrix
        F_static : (6,) required static balancing wrench [0, 0, m*g, 0, 0, 0]^T
        t_min    : minimum tension bound (defaults to config.tension_min_n)
        t_max    : maximum tension bound (defaults to config.tension_max_n)

        Returns
        -------
        T_eq     : (8,) optimal equilibrium cable tensions [N]
        """
        lb = t_min if t_min is not None else self.t_min
        ub = t_max if t_max is not None else self.t_max

        # Initial guess (uniform baseline tension)
        T0 = np.full(W.shape[1], (lb + ub) / 4.0, dtype=np.float64)
        bounds = [(lb, ub) for _ in range(W.shape[1])]

        def objective(T: np.ndarray) -> float:
            return float(0.5 * np.sum(T**2))

        def obj_grad(T: np.ndarray) -> np.ndarray:
            return T

        constraints = {
            "type": "eq",
            "fun": lambda T: W @ T - F_static,
            "jac": lambda T: W,
        }

        res = minimize(
            objective,
            x0=T0,
            jac=obj_grad,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-12, "disp": False, "maxiter": 200},
        )

        if res.success:
            return res.x

        # Fallback to bounded linear least squares
        res_lsq = lsq_linear(W, F_static, bounds=(lb, ub), tol=1e-10)
        return res_lsq.x

    def check_feasibility(
        self,
        tensions: np.ndarray,
        t_min: Optional[float] = None,
    ) -> Tuple[bool, List[int]]:
        """
        Verify that all cables maintain tension above minimum threshold.
        """
        threshold = t_min if t_min is not None else self.t_min
        slack_indices = [i for i, t in enumerate(tensions) if t < threshold]
        return len(slack_indices) == 0, slack_indices


class LQRController:
    """
    12-State Optimal LQR Tracking Controller for 8-Cable 6-DOF CDPR.

    State Vector:
        x = [P (3), Θ (3), v (3), ω_body (3)] ∈ ℝ¹²
    State-Space Formulation:
        A_sys (12x12), B_sys (12x8) linearised at hover equilibrium (P=0, R=I)
    Control Law:
        T_cmd = clip(T_eq − K · e(x, x_ref), T_min, T_max)
    """

    def __init__(
        self,
        config: Optional[CDPRConfig] = None,
        kinematics: Optional[CDPRKinematics] = None,
        prestress_solver: Optional[PrestressSolver] = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.kinematics = kinematics or CDPRKinematics(config=self.config)
        self.prestress_solver = prestress_solver or PrestressSolver(config=self.config)

        self.num_cables = self.config.num_cables
        self.mass = self.config.payload_mass_kg
        self.gravity = self.config.gravity_mps2
        self.inertia = self.config.inertia_tensor_kgm2
        self.inertia_inv = np.linalg.inv(self.inertia)

        # ── 1. Weighting Matrices Q (12x12) and R (8x8) ──────────────────────
        self.Q = np.diag(np.concatenate([
            self.config.q_pos  * np.ones(3),   # Position error (x, y, z)
            self.config.q_ori  * np.ones(3),   # Orientation error (roll, pitch, yaw)
            self.config.q_vel  * np.ones(3),   # Linear velocity error (vx, vy, vz)
            self.config.q_angv * np.ones(3),   # Angular velocity error (p, q, r)
        ]))
        self.R_mat = self.config.r_tension * np.eye(self.num_cables)

        # ── 2. Linearisation Point & Structure Matrix W0 (6x8) ───────────────
        self.P_eq = np.zeros(3, dtype=np.float64)
        self.R_eq = np.eye(3, dtype=np.float64)
        self.W0 = self.kinematics.compute_structure_matrix(self.P_eq, self.R_eq)

        # ── 3. Static Equilibrium Prestress Tensions T_eq ────────────────────
        # F_static balances gravity + CoM-offset torque:
        #   Force:  [0, 0, m*g]  (upward to counteract gravity)
        #   Torque: -d x [0, 0, -m*g] = [m*g*dy, -m*g*dx, 0]
        # This produces asymmetric T_eq when the CoM is off-centre.
        self.com_offset = self.config.com_offset_body_m
        mg = self.mass * self.gravity
        d = self.com_offset
        self.F_static = np.array([
            0.0, 0.0, mg,
            mg * d[1],    # Torque about X from CoM Y-offset
            -mg * d[0],   # Torque about Y from CoM X-offset
            0.0
        ], dtype=np.float64)
        self.T_eq = self.prestress_solver.solve(self.W0, self.F_static)

        # ── 4. Continuous-Time State Space Matrices A (12x12), B (12x8) ──────
        self.A_sys = np.zeros((12, 12), dtype=np.float64)
        self.A_sys[0:3, 6:9]   = np.eye(3)  # d(Position)/dt = Velocity
        self.A_sys[3:6, 9:12]  = np.eye(3)  # d(Euler)/dt = Euler Rates

        self.B_sys = np.zeros((12, self.num_cables), dtype=np.float64)
        self.B_sys[6:9, :]  = (1.0 / self.mass) * self.W0[0:3, :]
        self.B_sys[9:12, :] = self.inertia_inv @ self.W0[3:6, :]

        # ── 5. Continuous Algebraic Riccati Equation (CARE) -> Gain K ────────
        self.S_riccati = solve_continuous_are(self.A_sys, self.B_sys, self.Q, self.R_mat)
        self.K = np.linalg.inv(self.R_mat) @ self.B_sys.T @ self.S_riccati  # (8, 12)

        # Closed-loop state matrix: A_cl = A - B * K
        self.A_cl = self.A_sys - self.B_sys @ self.K

        # Cached pose-dependent static equilibrium prestress for swivel-pulley hardware poses
        self._cached_eq_pose: Optional[np.ndarray] = None
        self._cached_T_eq: np.ndarray = self.T_eq.copy()

    # ─────────────────────────────────────────────────────────────────────────
    #  Runtime Control Law Execution
    # ─────────────────────────────────────────────────────────────────────────

    def compute_tensions(
        self,
        x_actual: np.ndarray,
        x_desired: np.ndarray,
    ) -> np.ndarray:
        """
        Compute clamped active tension commands.

        Parameters
        ----------
        x_actual  : (12,) actual state  [P (m), Theta (rad), v (m/s), omega_body (rad/s)]
        x_desired : (12,) target state  [P (m), Theta (rad), v (m/s), euler_rates (rad/s)]

        Returns
        -------
        T_cmd     : (8,) commanded cable tensions [N]
        """
        error = np.array(x_actual - x_desired, dtype=np.float64)

        # 1. Euler angle error wrapping: [-pi, +pi] (Rule 5)
        error[3:6] = (error[3:6] + np.pi) % (2.0 * np.pi) - np.pi

        # 2. Frame alignment conversion (Rule 5 & Mistake CTRL-01):
        # K matrix was designed assuming states 9:12 are Euler Rates,
        # but the physics state tracks Body Rates (omega).
        # We must convert omega to Euler Rates: euler_rates = W_rot(theta) @ omega
        W_rot = self.kinematics.euler_rate_matrix(x_actual[3:6])
        euler_rates_actual = W_rot @ x_actual[9:12]
        error[9:12] = euler_rates_actual - x_desired[9:12]

        # 3. LQR feedback around pose-dependent static equilibrium prestress T_eq(P_ref, R_ref)
        delta_T = -self.K @ error  # (8,)
        T_base = self.T_eq
        if getattr(self.kinematics, "use_swivel_pulleys", False):
            P_ref = np.asarray(x_desired[0:3], dtype=np.float64)
            th_ref = np.asarray(x_desired[3:6], dtype=np.float64).copy()
            th_ref[0] = 0.0  # Roll is singular on the 80 x 78 mm frame
            if float(np.linalg.norm(P_ref)) > 0.002 or float(np.linalg.norm(th_ref)) > 0.005:
                pose_key = np.concatenate([P_ref, th_ref])
                if (
                    self._cached_eq_pose is None
                    or float(np.linalg.norm(P_ref - self._cached_eq_pose[0:3])) > 0.002
                    or float(np.linalg.norm(th_ref - self._cached_eq_pose[3:6])) > 0.008
                ):
                    R_ref = self.kinematics.euler_to_rotation_matrix(th_ref)
                    self._cached_T_eq = self.recompute_equilibrium_at(P_ref, R_ref)
                    self._cached_eq_pose = pose_key
                T_base = self._cached_T_eq
        T_cmd = T_base + delta_T

        # 4. Skelton Prestress Clamping [T_min, T_max] (Rule 2)
        T_cmd = np.clip(T_cmd, self.config.tension_min_n, self.config.tension_max_n)
        return T_cmd

    def linearised_state_derivative(
        self,
        x: np.ndarray,
        x_desired: np.ndarray,
    ) -> np.ndarray:
        """
        Compute state derivative dx/dt via linearised closed-loop dynamics:
            dx/dt = A_cl · (x − x_desired)
        """
        error = x - x_desired
        error[3:6] = (error[3:6] + np.pi) % (2.0 * np.pi) - np.pi
        return self.A_cl @ error

    def state_derivative(
        self,
        t: float,
        x: np.ndarray,
        x_ref_func,
    ) -> np.ndarray:
        """
        Compute full nonlinear rigid-body state derivative.
        Matches MATLAB Core_Dynamics_Function.m exactly:
            - Translation: a_lin = (W_force · T + F_gravity) / m
            - Rotation:    a_ang = I⁻¹ · (Rᵀ · W_torque · T − ω × (I · ω))
            - Kinematics:  d(Theta)/dt = W_rot · ω

        Parameters
        ----------
        t          : current time (s)
        x          : (12,) state vector [P, Theta, v, omega]
        x_ref_func : callable returning x_ref(t) in ℝ¹²

        Returns
        -------
        x_dot      : (12,) state derivative [v, euler_rates, a_lin, a_ang]
        """
        P = x[0:3]
        theta = x[3:6]
        v = x[6:9]
        omega = x[9:12]

        # Reference & error calculation
        x_ref = x_ref_func(t) if callable(x_ref_func) else x_ref_func
        T_cmd = self.compute_tensions(x, x_ref)

        # Forward kinematics & structure matrix
        R = self.kinematics.euler_to_rotation_matrix(theta)
        W = self.kinematics.compute_structure_matrix(P, R)

        # Applied wrench on payload (about geometric centre)
        F_wrench = W @ T_cmd  # (6,)

        # 1. Translational dynamics
        F_gravity = np.array([0.0, 0.0, -self.mass * self.gravity], dtype=np.float64)
        a_lin = (F_wrench[0:3] + F_gravity) / self.mass

        # 2. Rotational dynamics (Euler's equations of motion in body frame)
        # Include gravity torque from CoM offset: tau_grav = R @ d_com x [0, 0, -m*g]
        d_world = R @ self.com_offset
        tau_gravity_world = np.cross(d_world, F_gravity)
        tau_body = R.T @ (F_wrench[3:6] + tau_gravity_world)
        gyro = np.cross(omega, self.inertia @ omega)
        a_ang = self.inertia_inv @ (tau_body - gyro)

        # 3. Kinematic rate conversion
        W_rot = self.kinematics.euler_rate_matrix(theta)
        euler_rates = W_rot @ omega

        x_dot = np.zeros(12, dtype=np.float64)
        x_dot[0:3]  = v
        x_dot[3:6]  = euler_rates
        x_dot[6:9]  = a_lin
        x_dot[9:12] = a_ang
        return x_dot

    def compute_dynamics_with_tensions(
        self,
        x: np.ndarray,
        tensions: np.ndarray,
    ) -> np.ndarray:
        """
        Compute nonlinear rigid-body dynamics given explicit cable tensions.
        """
        P = x[0:3]
        theta = x[3:6]
        v = x[6:9]
        omega = x[9:12]

        R = self.kinematics.euler_to_rotation_matrix(theta)
        W = self.kinematics.compute_structure_matrix(P, R)
        F_wrench = W @ tensions

        F_gravity = np.array([0.0, 0.0, -self.mass * self.gravity], dtype=np.float64)
        a_lin = (F_wrench[0:3] + F_gravity) / self.mass

        # Include gravity torque from CoM offset
        d_world = R @ self.com_offset
        tau_gravity_world = np.cross(d_world, F_gravity)
        tau_body = R.T @ (F_wrench[3:6] + tau_gravity_world)
        gyro = np.cross(omega, self.inertia @ omega)
        a_ang = self.inertia_inv @ (tau_body - gyro)

        W_rot = self.kinematics.euler_rate_matrix(theta)
        euler_rates = W_rot @ omega

        x_dot = np.zeros(12, dtype=np.float64)
        x_dot[0:3]  = v
        x_dot[3:6]  = euler_rates
        x_dot[6:9]  = a_lin
        x_dot[9:12] = a_ang
        return x_dot

    def recompute_equilibrium_at(self, P: np.ndarray, R: np.ndarray) -> np.ndarray:
        """
        Recompute static equilibrium prestress tensions at an arbitrary 6-DOF pose,
        accounting for attitude-rotated CoM gravity torque.
        """
        W = self.kinematics.compute_structure_matrix(P, R)
        mg = self.mass * self.gravity
        d_world = R @ self.com_offset
        F_grav_world = np.array([0.0, 0.0, -mg], dtype=np.float64)
        tau_grav_world = np.cross(d_world, F_grav_world)
        F_req = np.array([
            0.0, 0.0, mg,
            -tau_grav_world[0],
            -tau_grav_world[1],
            -tau_grav_world[2],
        ], dtype=np.float64)
        return self.prestress_solver.solve(W, F_req)

    def check_all_cables_positive(self, tensions: np.ndarray) -> Tuple[bool, List[int]]:
        """
        Verify that all cables maintain positive tension above T_MIN.
        """
        return self.prestress_solver.check_feasibility(tensions, self.config.tension_min_n)
