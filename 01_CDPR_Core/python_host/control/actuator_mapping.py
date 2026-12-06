"""
actuator_mapping.py  –  Object-Oriented Actuator & Elasticity Model for the CDPR.

Provides:
    • ActuatorModel  --  Encapsulates cable elasticity compensation,
                         encoder tick conversion, motor velocity rate limiting,
                         and tension-to-displacement transformations.
    • Standalone wrapper functions for functional and backward-compatible usage.

Cable elasticity formula:
    L_motor_i = L_geo_i − (T_desired_i / k_cable)

Where:
    L_geo_i     : Straight-line geometric cable distance between anchor A_i
                  and platform attachment point E_global_i [m]
    T_desired_i : Commanded cable tension bounded to [T_min, T_max] [N]
    k_cable     : Longitudinal cable axial stiffness [N/m]
    L_motor_i   : Physical cable length deployed by the motor spool [m]
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from python_host.config import (
    CDPRConfig, DEFAULT_CONFIG,
    CABLE_STIFFNESS, T_MIN, T_MAX, SPOOL_RADIUS, ENCODER_CPR, MOTOR_RPM,
)
from python_host.control.kinematics import (
    CDPRKinematics, euler_to_rotation_matrix, compute_geometric_lengths,
)


class ActuatorModel:
    """
    Actuator and cable elasticity model for an 8-cable CDPR.

    Parameters
    ----------
    config : CDPRConfig, optional
        Robot configuration. If None, uses DEFAULT_CONFIG.
    kinematics : CDPRKinematics, optional
        Kinematics engine. If None, instantiates with config.
    """

    def __init__(
        self,
        config: Optional[CDPRConfig] = None,
        kinematics: Optional[CDPRKinematics] = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.kinematics = kinematics or CDPRKinematics(config=self.config)

        self.k_cable = self.config.cable_stiffness_npm
        self.spool_radius = self.config.spool_radius_m
        self.encoder_cpr = self.config.encoder_cpr
        self.t_min = self.config.tension_min_n
        self.t_max = self.config.tension_max_n
        self.max_speed_mps = self.config.max_cable_speed_mps

    # ─────────────────────────────────────────────────────────────────────────
    #  Elasticity & Length Transformations
    # ─────────────────────────────────────────────────────────────────────────

    def tensions_to_motor_lengths_from_geo(
        self,
        T_desired: np.ndarray,
        L_geo: np.ndarray,
    ) -> np.ndarray:
        """
        Convert geometric cable lengths and desired tensions to motor spool lengths.

        Parameters
        ----------
        T_desired : (8,) desired cable tensions [N]
        L_geo     : (8,) geometric straight-line cable lengths [m]

        Returns
        -------
        L_motor   : (8,) commanded motor spool lengths [m]
        """
        T_clamped = np.clip(T_desired, self.t_min, self.t_max)
        if np.isinf(self.k_cable):
            L_motor = L_geo.copy()
        else:
            L_motor = L_geo - (T_clamped / self.k_cable)
        return L_motor

    def tensions_to_motor_lengths(
        self,
        T_desired: np.ndarray,
        P: np.ndarray,
        R: np.ndarray,
    ) -> np.ndarray:
        """
        Compute motor spool lengths for a given pose (P, R) and desired tensions.

        Includes kinematic foreshortening and anti-droop pitch compensation for
        longitudinal (X) and lateral (Y) translations so that trailing top cables
        (e.g. M5 and M6 during -X motion) do not pay out excess quadratic slack
        or allow the overhanging nose of the platform to droop/tilt.

        Parameters
        ----------
        T_desired : (8,) desired cable tensions [N]
        P         : (3,) platform position [m]
        R         : (3, 3) platform rotation matrix

        Returns
        -------
        L_motor   : (8,) commanded motor spool lengths [m]
        """
        # 1. Bound horizontal and in-flight vertical translation for cable length geometry
        # to the physical non-singular pulling workspace, and zero Roll (which is singular
        # due to the 80x78 mm EE cross-section and otherwise over-pulls M3/M4).
        # Allow +X forward travel up to +85 mm so terminal docking never freezes at +55 mm.
        P_eff = np.asarray(P, dtype=np.float64).copy()
        max_x_neg_m = 0.105
        max_x_pos_m = 0.115
        max_y_m = 0.080
        P_eff[0] = float(np.clip(P_eff[0], -max_x_neg_m, max_x_pos_m))
        P_eff[1] = float(np.clip(P_eff[1], -max_y_m, max_y_m))
        # Continuous vertical workspace bound from floor_rest_z_m (-121 mm) to +65 mm:
        # eliminates the former step jump at Z = -95 mm where clamping Z to -65 mm above -95 mm
        # created a 30 mm dead-zone and a 30-38 mm motor target step oscillation (233702.csv).
        P_eff[2] = float(np.clip(P_eff[2], self.config.floor_rest_z_m, 0.065))

        euler_eff = self.kinematics.rotation_matrix_to_euler(R)
        if abs(float(euler_eff[0])) > 1e-6:
            euler_eff[0] = 0.0
            R_eff = self.kinematics.euler_to_rotation_matrix(euler_eff)
        else:
            R_eff = R

        # Exact 1-DOF Swivel + 43 mm Mirrored Exit-Pulley Path with In-Flight Anti-Droop Trim:
        # compute_geometric_lengths incorporates the exact 85 mm swivel swing + 21.5 mm mirrored
        # sheave tangent unwrap anchored to base_lengths_m at floor rest (Z = -121 mm).
        # In flight (lift_frac > 0), moving toward -X cantilevers the +X front overhang (Jetson +
        # 90 mm docking collar + right-side USB cable) ahead of the steep -X cables (M1..M4) while
        # +X cables (M5..M8) pay out ~2x more rope than M1..M4 retract, which previously caused
        # ~8 deg of nose-down pitch tilt toward M7 and M8 at X = -100 mm (flight_20261128_161621).
        if getattr(self.kinematics, "use_swivel_pulleys", False):
            P_sw = np.asarray(P, dtype=np.float64).copy()
            P_sw[0] = float(np.clip(P_sw[0], -0.115, 0.115))
            P_sw[1] = float(np.clip(P_sw[1], -0.085, 0.085))
            P_sw[2] = float(np.clip(P_sw[2], self.config.floor_rest_z_m, 0.075))

            floor_z = float(self.config.floor_rest_z_m)
            lift_span = max(0.05, abs(floor_z))
            lift_frac = float(np.clip((P_sw[2] - floor_z) / lift_span, 0.0, 1.0))

            x_sw = float(P_sw[0])
            y_sw = float(P_sw[1])
            euler_sw = euler_eff.copy()
            euler_sw[0] = 0.0
            if x_sw < -1e-5 and lift_frac > 0.0:
                # Nose-up (-Pitch) pre-compensation against -X cantilevered nose droop toward M7/M8:
                # -1.5 deg at -25 mm, -3.4 deg at -50 mm, -6.0 deg at -80 mm, -8.0 deg at -100 mm.
                pitch_comp_deg = (55.0 * x_sw - 250.0 * (x_sw ** 2)) * lift_frac
                euler_sw[1] = float(euler_sw[1] + np.deg2rad(pitch_comp_deg))
            R_sw = self.kinematics.euler_to_rotation_matrix(euler_sw)

            L_cal = self.kinematics.compute_geometric_lengths(P_sw, R_sw)

            # Differential trailing-cable excess-payout suppression along X and Y (zero at floor rest)
            if abs(x_sw) > 1e-5 and lift_frac > 0.0:
                P_x0 = P_sw.copy()
                P_x0[0] = 0.0
                L_raw_x = self.kinematics.compute_geometric_lengths(P_sw, R_eff)
                L_raw_x0 = self.kinematics.compute_geometric_lengths(P_x0, R_eff)
                dL_x = L_raw_x - L_raw_x0
                e_x = self.kinematics.ee_local[:, 0]
                e_z = self.kinematics.ee_local[:, 2]
                pull_x = (e_x * x_sw) > 0.0
                trail_x = ~pull_x
                dL_pull_mag = float(np.mean(np.abs(dL_x[pull_x])))
                for i in range(self.config.num_cables):
                    if trail_x[i] and dL_x[i] > 0.0:
                        excess_x = max(0.0, float(dL_x[i]) - dL_pull_mag)
                        if x_sw < 0.0:
                            # For -X: hold top-front M5, M6 taut against droop; keep bottom-front M7, M8 eased
                            k_tr = 0.35 if e_z[i] > 0.0 else 0.12
                        else:
                            # For +X: hold bottom-back M3, M4 gently taut so bottom front rim never leads
                            k_tr = 0.12 if e_z[i] > 0.0 else 0.22
                        L_cal[i] -= k_tr * excess_x * lift_frac

            if abs(y_sw) > 1e-5 and lift_frac > 0.0:
                P_y0 = P_sw.copy()
                P_y0[1] = 0.0
                L_raw_y = self.kinematics.compute_geometric_lengths(P_sw, R_eff)
                L_raw_y0 = self.kinematics.compute_geometric_lengths(P_y0, R_eff)
                dL_y = L_raw_y - L_raw_y0
                e_y = self.kinematics.ee_local[:, 1]
                pull_y = (e_y * y_sw) > 0.0
                trail_y = ~pull_y
                dL_y_pull_mag = float(np.mean(np.abs(dL_y[pull_y])))
                for i in range(self.config.num_cables):
                    if trail_y[i] and dL_y[i] > 0.0:
                        excess_y = max(0.0, float(dL_y[i]) - dL_y_pull_mag)
                        L_cal[i] -= 0.25 * excess_y * lift_frac

            T_clamped = np.clip(T_desired, self.t_min, self.t_max)
            if np.isinf(self.k_cable):
                L_motor = L_cal.copy()
            else:
                # Relative spring deflection above minimum floor preload so floor rest == base_lengths_m
                L_motor = L_cal - ((T_clamped - self.t_min) / self.k_cable)
            return np.clip(L_motor, 0.106, 0.295)

        L_geo_raw = self.kinematics.compute_geometric_lengths(P_eff, R_eff)
        x_eff = float(P_eff[0])
        y_eff = float(P_eff[1])

        # 2. Longitudinal (X) foreshortening & anti-droop pitch compensation:
        # Suppresses excess quadratic payout on trailing cables and keeps the front docking
        # face vertical (preventing both nose-down droop at -X and bottom-rim-first nose-up
        # tilt at +X where steep top-front cables M5/M6 otherwise lift the nose).
        if abs(x_eff) > 1e-5:
            P_x0 = P_eff.copy()
            P_x0[0] = 0.0
            L_geo_x0 = self.kinematics.compute_geometric_lengths(P_x0, R_eff)
            dL_x = L_geo_raw - L_geo_x0

            e_x = self.kinematics.ee_local[:, 0]
            e_z = self.kinematics.ee_local[:, 2]
            pull_mask = (e_x * x_eff) > 0.0
            trail_mask = ~pull_mask
            dL_pull_mag = float(np.mean(np.abs(dL_x[pull_mask])))

            dL_x_comp = dL_x.copy()
            for i in range(self.config.num_cables):
                if trail_mask[i] and dL_x[i] > 0.0:
                    excess_payout = max(0.0, float(dL_x[i]) - dL_pull_mag)
                    dL_x_comp[i] = float(dL_x[i]) - 0.50 * excess_payout
                    if x_eff < 0.0:
                        if e_z[i] > 0.0:
                            # Top trailing cables (M5, M6 for -X): hold taut against nose-down droop toward M7/M8
                            dL_x_comp[i] -= 0.028 * abs(x_eff)
                        else:
                            # Bottom trailing cables (M7, M8 for -X): slight release so bottom-front never pulls nose down
                            dL_x_comp[i] += 0.015 * abs(x_eff)
                    else:
                        if e_z[i] > 0.0:
                            # Top trailing cables (M1, M2 for +X): slight release so top rim reaches port flush
                            dL_x_comp[i] += 0.010 * abs(x_eff)
                        else:
                            # Bottom trailing cables (M3, M4 for +X): hold taut so bottom rim does not lead by 5 mm
                            dL_x_comp[i] -= 0.020 * abs(x_eff)
                elif pull_mask[i] and dL_x[i] < 0.0:
                    if x_eff < 0.0:
                        if e_z[i] > 0.0:
                            dL_x_comp[i] -= 0.065 * abs(x_eff)
                        else:
                            dL_x_comp[i] -= 0.025 * abs(x_eff)
                    else:
                        if e_z[i] > 0.0:
                            dL_x_comp[i] -= 0.035 * abs(x_eff)
                        else:
                            dL_x_comp[i] -= 0.040 * abs(x_eff)

            L_geo = L_geo_x0 + dL_x_comp
        else:
            L_geo = L_geo_raw.copy()

        # 3. Lateral (Y) foreshortening & excess-payout suppression:
        # When moving to Y = -76 mm, pure Euclidean geometry makes trailing +Y cables (M6, M4, M1, M8)
        # pay out 25-35 mm more cable than pulling -Y cables (M2, M3, M5, M7) retract, dumping slack
        # onto M6 and M4. Suppress excess trailing payout along Y symmetrically.
        if abs(y_eff) > 1e-5:
            P_xy0 = P_eff.copy()
            P_xy0[1] = 0.0
            L_geo_y_full = self.kinematics.compute_geometric_lengths(P_eff, R_eff)
            L_geo_y0 = self.kinematics.compute_geometric_lengths(P_xy0, R_eff)
            dL_y = L_geo_y_full - L_geo_y0

            e_y = self.kinematics.ee_local[:, 1]
            pull_y = (e_y * y_eff) > 0.0
            trail_y = ~pull_y
            dL_y_pull_mag = float(np.mean(np.abs(dL_y[pull_y])))

            for i in range(self.config.num_cables):
                if trail_y[i] and dL_y[i] > 0.0:
                    excess_y = max(0.0, float(dL_y[i]) - dL_y_pull_mag)
                    L_geo[i] -= (0.55 * excess_y + 0.015 * abs(y_eff))

        L_motor = self.tensions_to_motor_lengths_from_geo(T_desired, L_geo)

        # 4. Continuous drum anti-jamming & anti-over-spooling envelope across all Z:
        # Smooth soft-knee compression above 265 mm (top cables) and 236 mm (bottom cables, keeping
        # M3/M4/M7/M8 strictly <= 248 mm below the STM32's 255 mm bottom-cable cutoff at high +Z)
        # and hard lower bound 112 mm prevent upper/lower cables from over-retracting or locking.
        above_ceil = np.maximum(0.0, L_motor - 0.265)
        L_motor = np.where(L_motor > 0.265, 0.265 + 0.35 * above_ceil, L_motor)
        for bi in (2, 3, 6, 7):
            if float(L_motor[bi]) > 0.236:
                L_motor[bi] = min(0.248, 0.236 + 0.30 * (float(L_motor[bi]) - 0.236))
        L_motor = np.clip(L_motor, 0.112, 0.282)

        return L_motor

    def compute_target_cable_lengths(
        self,
        T_desired: np.ndarray,
        P: np.ndarray,
        theta: np.ndarray,
    ) -> np.ndarray:
        """
        Compute target cable lengths [m] for a given 6-DOF pose (P, theta).
        """
        R = self.kinematics.euler_to_rotation_matrix(theta)
        return self.tensions_to_motor_lengths(T_desired, P, R)

    # ─────────────────────────────────────────────────────────────────────────
    #  Encoder Conversion Methods
    # ─────────────────────────────────────────────────────────────────────────

    def motor_lengths_to_encoder_ticks(self, L_motor: np.ndarray) -> np.ndarray:
        """
        Convert motor cable lengths [m] to optical encoder tick counts.
        """
        return np.round(L_motor / self.config.meters_per_tick).astype(np.int32)

    def encoder_ticks_to_lengths(self, ticks: np.ndarray) -> np.ndarray:
        """
        Convert raw optical encoder tick counts to deployed cable lengths [m].
        """
        return np.asarray(ticks, dtype=np.float64) * self.config.meters_per_tick

    # ─────────────────────────────────────────────────────────────────────────
    #  Tension Response & Rate Limiting
    # ─────────────────────────────────────────────────────────────────────────

    def compute_actual_tensions(
        self,
        L_geo: np.ndarray,
        L_motor: np.ndarray,
    ) -> np.ndarray:
        """
        Physics tension response: T_actual = max(0, k_cable * (L_geo - L_motor)).
        Cables transmit tension only (tensile force >= 0).
        """
        if np.isinf(self.k_cable):
            return np.zeros_like(L_geo)
        T_actual = self.k_cable * (L_geo - L_motor)
        return np.maximum(0.0, T_actual)

    def rate_limit_lengths(
        self,
        current_lengths: np.ndarray,
        target_lengths: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """
        Apply motor speed rate-limiting to cable lengths based on rated motor RPM.

        Parameters
        ----------
        current_lengths : (8,) current deployed cable lengths [m]
        target_lengths  : (8,) desired target cable lengths [m]
        dt              : time step (s)

        Returns
        -------
        next_lengths    : (8,) rate-limited cable lengths [m]
        """
        max_delta = self.max_speed_mps * dt
        delta = target_lengths - current_lengths
        delta_clamped = np.clip(delta, -max_delta, max_delta)
        return current_lengths + delta_clamped


# ═══════════════════════════════════════════════════════════════════════════════
#  Default Model Singleton & Backward Compatible Module-Level Functions
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULT_ACTUATOR_MODEL = ActuatorModel()


def tensions_to_motor_lengths(
    T_desired: np.ndarray,
    P: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    """Module-level wrapper for tensions_to_motor_lengths."""
    return _DEFAULT_ACTUATOR_MODEL.tensions_to_motor_lengths(T_desired, P, R)


def motor_lengths_to_encoder_ticks(L_motor: np.ndarray) -> np.ndarray:
    """Module-level wrapper for motor_lengths_to_encoder_ticks."""
    return _DEFAULT_ACTUATOR_MODEL.motor_lengths_to_encoder_ticks(L_motor)


def encoder_ticks_to_lengths(ticks: np.ndarray) -> np.ndarray:
    """Module-level wrapper for encoder_ticks_to_lengths."""
    return _DEFAULT_ACTUATOR_MODEL.encoder_ticks_to_lengths(ticks)


def compute_actual_tensions(
    L_geo: np.ndarray,
    L_motor: np.ndarray,
) -> np.ndarray:
    """Module-level wrapper for compute_actual_tensions."""
    return _DEFAULT_ACTUATOR_MODEL.compute_actual_tensions(L_geo, L_motor)


def compute_target_cable_lengths(
    T_desired: np.ndarray,
    P: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """Module-level wrapper for compute_target_cable_lengths."""
    return _DEFAULT_ACTUATOR_MODEL.compute_target_cable_lengths(T_desired, P, theta)
