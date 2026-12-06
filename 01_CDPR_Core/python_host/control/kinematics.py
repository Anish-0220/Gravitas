"""
kinematics.py  –  Object-Oriented Kinematics Engine for the 8-Cable 6-DOF CDPR.

Provides:
    • CDPRKinematics  --  Encapsulated class for spatial transformations,
                          forward/inverse kinematics, cable vector calculations,
                          and structure (wrench) matrix computation.
    • Standalone wrapper functions for functional and backward-compatible usage.

All positions in meters (m), angles in radians (rad), forces in Newtons (N),
and torques in Newton-meters (N·m).
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

from python_host.config import CDPRConfig, DEFAULT_CONFIG, ANCHOR_POINTS, E_LOCAL


class CDPRKinematics:
    """
    Spatial kinematics engine for an 8-cable, 6-DOF Cable-Driven Parallel Robot.

    Parameters
    ----------
    config : CDPRConfig, optional
        Robot configuration object. If None, uses DEFAULT_CONFIG.
    anchor_points : np.ndarray, optional
        Custom (8, 3) anchor coordinates in world frame [m].
    ee_local : np.ndarray, optional
        Custom (8, 3) attachment coordinates in body frame [m].
    """

    def __init__(
        self,
        config: Optional[CDPRConfig] = None,
        anchor_points: Optional[np.ndarray] = None,
        ee_local: Optional[np.ndarray] = None,
        use_swivel_pulleys: Optional[bool] = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        custom_anchors = anchor_points is not None
        self.anchor_points = (
            np.asarray(anchor_points, dtype=np.float64)
            if custom_anchors
            else self.config.generate_anchor_points()
        )
        self.ee_local = (
            np.asarray(ee_local, dtype=np.float64)
            if ee_local is not None
            else self.config.generate_ee_local_points()
        )
        self.num_cables = self.config.num_cables

        # Enable 1-DOF swiveling + finite-radius mirrored exit-pulley kinematics unless explicit
        # custom point-anchors were supplied (e.g. MATLAB point-anchor benchmark verification).
        if use_swivel_pulleys is not None:
            self.use_swivel_pulleys = bool(use_swivel_pulleys)
        elif custom_anchors:
            self.use_swivel_pulleys = False
        else:
            self.use_swivel_pulleys = bool(getattr(self.config, "use_swivel_pulleys", False))

        self.swivel_arm_m = float(getattr(self.config, "swivel_arm_length_m", 0.085))
        self.pulley_radius_m = float(getattr(self.config, "pulley_radius_m", 0.0215))
        self.pulley_mirrored = bool(getattr(self.config, "pulley_mirrored_top_bottom", True))
        self._sz_signs = np.where(self.anchor_points[:, 2] >= 0.0, 1.0, -1.0)
        if hasattr(self.config, "generate_swivel_axes"):
            self.swivel_axes = self.config.generate_swivel_axes()
        else:
            xy_s = self.config.half_side + self.swivel_arm_m / np.sqrt(2.0)
            zc = self.config.half_side + self.pulley_radius_m
            self.swivel_axes = np.column_stack([
                np.sign(self.anchor_points[:, 0]) * xy_s,
                np.sign(self.anchor_points[:, 1]) * xy_s,
                self._sz_signs * zc,
            ])

        self._floor_raw_pulley_lengths = np.zeros(self.num_cables, dtype=np.float64)
        if self.use_swivel_pulleys:
            p_floor = np.array([0.0, 0.0, self.config.floor_rest_z_m], dtype=np.float64)
            e_floor = self.ee_local.T + p_floor.reshape(3, 1)
            _, l_raw_floor, _, _ = self._compute_swivel_pulley_raw(e_floor)
            self._floor_raw_pulley_lengths = l_raw_floor

    # ─────────────────────────────────────────────────────────────────────────
    #  Spatial Rotations & Angular Rate Conversions
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def euler_to_rotation_matrix(theta: np.ndarray) -> np.ndarray:
        """
        Convert ZYX Euler angles [φ (roll), θ (pitch), ψ (yaw)] to 3x3 rotation matrix.
        R = Rz(ψ) · Ry(θ) · Rx(φ)

        Matches MATLAB Euler_to_Rotation_Matrix.m:
            Rx = [1 0 0; 0 c_phi -s_phi; 0 s_phi c_phi];
            Ry = [c_th 0 s_th; 0 1 0; -s_th 0 c_th];
            Rz = [c_psi -s_psi 0; s_psi c_psi 0; 0 0 1];
            R  = Rz * Ry * Rx;
        """
        phi, th, psi = float(theta[0]), float(theta[1]), float(theta[2])

        c_phi, s_phi = np.cos(phi), np.sin(phi)
        c_th,  s_th  = np.cos(th),  np.sin(th)
        c_psi, s_psi = np.cos(psi), np.sin(psi)

        R = np.array([
            [c_psi * c_th,   c_psi * s_th * s_phi - s_psi * c_phi,   c_psi * s_th * c_phi + s_psi * s_phi],
            [s_psi * c_th,   s_psi * s_th * s_phi + c_psi * c_phi,   s_psi * s_th * c_phi - c_psi * s_phi],
            [       -s_th,                          c_th * s_phi,                           c_th * c_phi],
        ], dtype=np.float64)
        return R

    @staticmethod
    def rotation_matrix_to_euler(R: np.ndarray) -> np.ndarray:
        """
        Extract ZYX Euler angles [roll, pitch, yaw] from a 3x3 rotation matrix.
        """
        R = np.asarray(R, dtype=np.float64)
        pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))

        if np.abs(np.cos(pitch)) > 1e-6:
            roll = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            # Gimbal lock fallback
            roll = 0.0
            yaw = np.arctan2(-R[0, 1], R[1, 1])

        return np.array([roll, pitch, yaw], dtype=np.float64)

    @staticmethod
    def euler_rate_matrix(theta: np.ndarray) -> np.ndarray:
        """
        Compute transformation matrix W_rot such that θ_dot = W_rot · ω_body.

        Rule 7 & Mistake CTRL-02:
        Uses the MATLAB 'Soft Clamp Shield': pitch θ is clamped to ±89°
        for the trigonometric rate calculations only, preventing division-by-zero
        without introducing a step discontinuity into the state vector.

        Matches MATLAB Euler_Rate_Converter.m:
            W_rot = [1, s_phi*t_th, c_phi*t_th; 0, c_phi, -s_phi; 0, s_phi/c_th, c_phi/c_th]
        """
        phi = float(theta[0])
        th  = float(theta[1])

        # Soft clamp shield: limit pitch to ±89°
        limit = np.deg2rad(89.0)
        th_safe = float(np.clip(th, -limit, limit))

        c_phi, s_phi = np.cos(phi), np.sin(phi)
        c_th = np.cos(th_safe)
        t_th = np.tan(th_safe)

        W_rot = np.array([
            [1.0, s_phi * t_th,   c_phi * t_th],
            [0.0, c_phi,         -s_phi],
            [0.0, s_phi / c_th,   c_phi / c_th],
        ], dtype=np.float64)
        return W_rot

    # ─────────────────────────────────────────────────────────────────────────
    #  Cable Geometry & Structure Matrix
    # ─────────────────────────────────────────────────────────────────────────

    def compute_global_attachment_points(
        self,
        P: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """
        Compute global coordinates of the 8 end-effector cable attachment points.

        Parameters
        ----------
        P : (3,) or (3,1) position vector in meters
        R : (3,3) rotation matrix

        Returns
        -------
        E_global : (3, 8) global attachment points [m]
        """
        P_col = np.asarray(P, dtype=np.float64).reshape(3, 1)
        E_global = (R @ self.ee_local.T) + P_col  # (3, 8)
        return E_global

    def _compute_swivel_pulley_raw(
        self,
        E_global: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Closed-form 3D kinematics for the 8 swiveling + finite-radius mirrored exit pulleys.

        For each corner i = 0..7:
          - Vertical swivel axis at (xs_i, ys_i) rotates freely in azimuth to face E_global[:, i].
          - Exit sheave of radius r_p sits at horizontal arm R_arm from the swivel axis and vertical
            axle height zc_i = +/-(H + r_p) (mirrored top vs bottom).
          - Solves the exact circle-to-point tangent in the instantaneous radial-vertical pulley plane,
            satisfying the virtual-work identity grad_E(L_raw) == -u to machine precision (J = -W^T).

        Returns
        -------
        L_vecs : (3, 8) free-span tangent vectors (B_exit - E_global) [m]
        L_raw  : (8,)   free-span length minus unwrapped sheave arc (L_free - r_p * alpha) [m]
        u      : (3, 8) unit pulling direction vectors from E_global toward B_exit
        B_exit : (3, 8) 3D world coordinates of the instantaneous rope tangent exit points [m]
        """
        xs = self.swivel_axes[:, 0]
        ys = self.swivel_axes[:, 1]
        zc = self.swivel_axes[:, 2]
        sz_s = self._sz_signs if self.pulley_mirrored else np.ones_like(self._sz_signs)
        r_arm = self.swivel_arm_m
        r_p = self.pulley_radius_m

        dx = E_global[0, :] - xs
        dy = E_global[1, :] - ys
        rho_e = np.maximum(1e-9, np.hypot(dx, dy))
        ux_h = dx / rho_e
        uy_h = dy / rho_e

        drho = rho_e - r_arm
        dz_m = -sz_s * (E_global[2, :] - zc)
        d2 = np.maximum(r_p * r_p + 1e-10, drho * drho + dz_m * dz_m)
        l_free = np.sqrt(np.maximum(1e-12, d2 - r_p * r_p))

        cos_a = (l_free * drho + r_p * dz_m) / d2
        sin_a = (l_free * dz_m - r_p * drho) / d2
        alpha = np.arctan2(sin_a, cos_a)

        rho_b = r_arm - r_p * sin_a
        z_m_b = r_p * cos_a
        B_exit = np.vstack([
            xs + rho_b * ux_h,
            ys + rho_b * uy_h,
            zc - sz_s * z_m_b,
        ])

        L_vecs = B_exit - E_global
        v_norms = np.linalg.norm(L_vecs, axis=0)
        safe_v = np.where(v_norms < 1e-12, 1.0, v_norms)
        u = np.where(v_norms[np.newaxis, :] < 1e-12, 0.0, L_vecs / safe_v[np.newaxis, :])
        L_raw = l_free - r_p * alpha
        return L_vecs, L_raw, u, B_exit

    def compute_exit_tangent_points(
        self,
        P: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """
        Return the (8, 3) world coordinates of the instantaneous cable exit tangent points B_i.
        Falls back to fixed anchor_points when use_swivel_pulleys is False.
        """
        if not self.use_swivel_pulleys:
            return self.anchor_points.copy()
        P_col = np.asarray(P, dtype=np.float64).reshape(3, 1)
        E_global = (R @ self.ee_local.T) + P_col
        _, _, _, B_exit = self._compute_swivel_pulley_raw(E_global)
        return B_exit.T

    def compute_cable_vectors(
        self,
        P: np.ndarray,
        R: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute cable vectors, lengths, and pulling unit vectors.

        When use_swivel_pulleys is True, returns the exact swiveling-pulley tangent vectors,
        floor-calibrated unwrapped cable lengths (matching STM32 base_lengths_m at floor rest),
        and exact tangent unit pulling vectors u.
        """
        P_col = np.asarray(P, dtype=np.float64).reshape(3, 1)
        E_global = (R @ self.ee_local.T) + P_col                 # (3, 8)
        if self.use_swivel_pulleys:
            L_vecs, l_raw, u, _ = self._compute_swivel_pulley_raw(E_global)
            l_cal = self.config.base_lengths_m + (l_raw - self._floor_raw_pulley_lengths)
            return L_vecs, l_cal, u

        L_vecs = self.anchor_points.T - E_global                 # (3, 8)
        l_norms = np.linalg.norm(L_vecs, axis=0)                 # (8,)

        # Safe normalisation preventing divide-by-zero
        safe_norms = np.where(l_norms < 1e-12, 1.0, l_norms)
        u = np.where(
            l_norms[np.newaxis, :] < 1e-12,
            0.0,
            L_vecs / safe_norms[np.newaxis, :]
        )                                                        # (3, 8)
        return L_vecs, l_norms, u

    def compute_structure_matrix(
        self,
        P: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """
        Build the 6x8 Structure (Wrench) Matrix W(P, R).

        W = [ u_1   u_2   ...  u_8  ]   (top 3 rows: unit force directions)
            [ tau_1 tau_2 ... tau_8 ]   (bottom 3 rows: torque arms r_i x u_i)

        Wrench equation: F_wrench = W(P, R) · T
        """
        P_col = np.asarray(P, dtype=np.float64).reshape(3, 1)
        E_global = (R @ self.ee_local.T) + P_col                  # (3, 8)
        if self.use_swivel_pulleys:
            _, _, u, _ = self._compute_swivel_pulley_raw(E_global)
        else:
            L_vecs = self.anchor_points.T - E_global              # (3, 8)
            l_norms = np.linalg.norm(L_vecs, axis=0, keepdims=True)
            safe_norms = np.where(l_norms < 1e-12, 1.0, l_norms)
            u = np.where(l_norms < 1e-12, 0.0, L_vecs / safe_norms)

        r = E_global - P_col                                     # (3, 8) lever arms
        tau = np.cross(r, u, axis=0)                             # (3, 8) torques

        W = np.vstack((u, tau))                                  # (6, 8)
        return W

    def compute_geometric_lengths(
        self,
        P: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the 8 scalar geometric cable lengths L_geo in meters.
        """
        _, l_norms, _ = self.compute_cable_vectors(P, R)
        return l_norms

    def inverse_kinematics(
        self,
        P: np.ndarray,
        theta: np.ndarray,
    ) -> np.ndarray:
        """
        Inverse kinematics: mapping 6-DOF pose (P, theta) -> 8 cable lengths L_geo (m).
        """
        R = self.euler_to_rotation_matrix(theta)
        return self.compute_geometric_lengths(P, R)

    def kinematics_jacobian(
        self,
        P: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the 8x6 kinematic Jacobian J = -W^T relating platform twist to cable velocity:
            L_dot = J · [v; omega] = -W^T · [v; omega]
        """
        W = self.compute_structure_matrix(P, R)
        return -W.T


# ═══════════════════════════════════════════════════════════════════════════════
#  Default Engine Singleton & Backward Compatible Module-Level Functions
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULT_KINEMATICS = CDPRKinematics()

euler_to_rotation_matrix = CDPRKinematics.euler_to_rotation_matrix
rotation_matrix_to_euler = CDPRKinematics.rotation_matrix_to_euler
euler_rate_matrix        = CDPRKinematics.euler_rate_matrix


def compute_cable_vectors(
    P: np.ndarray,
    R: np.ndarray,
    A: np.ndarray = ANCHOR_POINTS,
    E_local: np.ndarray = E_LOCAL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Module-level wrapper for compute_cable_vectors."""
    engine = CDPRKinematics(anchor_points=A, ee_local=E_local)
    return engine.compute_cable_vectors(P, R)


def compute_structure_matrix(
    P: np.ndarray,
    R: np.ndarray,
    A: np.ndarray = ANCHOR_POINTS,
    E_local: np.ndarray = E_LOCAL,
) -> np.ndarray:
    """Module-level wrapper for compute_structure_matrix."""
    engine = CDPRKinematics(anchor_points=A, ee_local=E_local)
    return engine.compute_structure_matrix(P, R)


def compute_geometric_lengths(
    P: np.ndarray,
    R: np.ndarray,
    A: np.ndarray = ANCHOR_POINTS,
    E_local: np.ndarray = E_LOCAL,
) -> np.ndarray:
    """Module-level wrapper for compute_geometric_lengths."""
    engine = CDPRKinematics(anchor_points=A, ee_local=E_local)
    return engine.compute_geometric_lengths(P, R)
