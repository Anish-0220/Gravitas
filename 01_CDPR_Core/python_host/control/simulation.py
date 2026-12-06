"""
simulation.py  –  Object-Oriented Physics & Plant Simulator for the 6-DOF CDPR.

Provides:
    • CDPRPlantSimulator  --  Simulates the 12-state multi-body dynamics,
                             cable elasticity, tension generation, physical
                             motor speed rate-limits (23 RPM), and optical
                             encoder feedback.

Physical Actuator Velocity Limits (23 RPM):
    Max linear cable velocity:
        v_max = (motor_rpm * 2 * pi * r_pulley) / 60  ≈ 0.03613 m/s (36.13 mm/s)
    Max rotational rate:
        omega_max = v_max / sx                       ≈ 0.602 rad/s (34.5 deg/s)

This guarantees that whenever a setpoint is commanded (e.g. Move to Centre or
Send Setpoint), the end-effector glides smoothly across the 3D space in real
time at the realistic physical speed of the 23 RPM DC worm-gear motors.
"""

from __future__ import annotations

from typing import Optional, Dict, Any
import numpy as np

from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.kinematics import CDPRKinematics
from python_host.control.actuator_mapping import ActuatorModel
from python_host.control.lqr_controller import LQRController


class CDPRPlantSimulator:
    """
    Real-time physical plant simulator for the 8-cable CDPR with physical
    actuator rate-limiting (23 RPM DC motors).

    Parameters
    ----------
    config : CDPRConfig, optional
    kinematics : CDPRKinematics, optional
    actuator_model : ActuatorModel, optional
    controller : LQRController, optional
    initial_state : np.ndarray, optional (12,)
    """

    def __init__(
        self,
        config: Optional[CDPRConfig] = None,
        kinematics: Optional[CDPRKinematics] = None,
        actuator_model: Optional[ActuatorModel] = None,
        controller: Optional[LQRController] = None,
        initial_state: Optional[np.ndarray] = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.kinematics = kinematics or CDPRKinematics(config=self.config)
        self.actuator_model = actuator_model or ActuatorModel(config=self.config, kinematics=self.kinematics)
        self.controller = controller or LQRController(config=self.config, kinematics=self.kinematics)

        # State vector: [X, Y, Z (m), Roll, Pitch, Yaw (rad), Vx, Vy, Vz (m/s), p, q, r (rad/s)]
        self._state = np.zeros(12, dtype=np.float64)
        if initial_state is not None:
            self._state[:] = np.asarray(initial_state, dtype=np.float64)
        else:
            # Default to resting on the lower frame face floor
            self._state[2] = self.config.floor_rest_z_m

        self._default_dt = self.config.control_dt

        # Cable lengths (initialised to geometric length at current pose)
        R0 = self.kinematics.euler_to_rotation_matrix(self._state[3:6])
        self._current_cable_lengths = self.kinematics.compute_geometric_lengths(self._state[0:3], R0)
        self._latest_tensions = self.controller.T_eq.copy()
        self._sim_time = 0.0

    @property
    def state(self) -> np.ndarray:
        """Current 12-state vector [P, Theta, v, omega]."""
        return self._state.copy()

    @property
    def position(self) -> np.ndarray:
        return self._state[0:3].copy()

    @property
    def orientation(self) -> np.ndarray:
        return self._state[3:6].copy()

    @property
    def linear_velocity(self) -> np.ndarray:
        return self._state[6:9].copy()

    @property
    def angular_velocity(self) -> np.ndarray:
        return self._state[9:12].copy()

    @property
    def cable_lengths(self) -> np.ndarray:
        return self._current_cable_lengths.copy()

    @property
    def latest_tensions(self) -> np.ndarray:
        return self._latest_tensions.copy()

    @property
    def sim_time(self) -> float:
        return self._sim_time

    def reset(self, state: Optional[np.ndarray] = None) -> None:
        """Reset simulator state to floor resting position or custom state."""
        if state is not None:
            self._state[:] = np.asarray(state, dtype=np.float64)
        else:
            self._state[:] = 0.0
            self._state[2] = self.config.floor_rest_z_m

        R0 = self.kinematics.euler_to_rotation_matrix(self._state[3:6])
        self._current_cable_lengths = self.kinematics.compute_geometric_lengths(self._state[0:3], R0)
        self._latest_tensions = self.controller.T_eq.copy()

        self._sim_time = 0.0

    def step(
        self,
        x_desired: np.ndarray,
        dt: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute one real-time physical simulation step.

        Propagates position and orientation at the physical speed of the 23 RPM
        motors (36.13 mm/s), ensuring true-to-life transit time in the GUI.

        Parameters
        ----------
        x_desired : (12,) reference state [P, Theta, v, euler_rates]
        dt        : time step (defaults to config.control_dt)

        Returns
        -------
        telemetry : dict containing current pose, tensions, lengths, and ticks
        """
        dt_step = dt if dt is not None else self._default_dt

        # ── 1. Physical Actuator Rate Limits (23 RPM -> 36.13 mm/s) ───────────
        v_max = self.config.max_cable_speed_mps      # ~0.03613 m/s = 36.13 mm/s
        omega_max = v_max / self.config.sx           # ~0.602 rad/s = 34.5 deg/s

        # Position step (linear rate limiting)
        pos_err = x_desired[0:3] - self._state[0:3]
        pos_dist = float(np.linalg.norm(pos_err))
        max_pos_step = v_max * dt_step

        if pos_dist > 1e-6:
            step_mag = min(pos_dist, max_pos_step)
            pos_dir = pos_err / pos_dist
            self._state[0:3] += step_mag * pos_dir
            self._state[6:9] = (step_mag / dt_step) * pos_dir
        else:
            self._state[0:3] = x_desired[0:3]
            self._state[6:9] = 0.0

        # Orientation step (angular rate limiting with angle error wrapping)
        ang_err = (x_desired[3:6] - self._state[3:6] + np.pi) % (2.0 * np.pi) - np.pi
        ang_dist = float(np.linalg.norm(ang_err))
        max_ang_step = omega_max * dt_step

        if ang_dist > 1e-6:
            step_ang_mag = min(ang_dist, max_ang_step)
            ang_dir = ang_err / ang_dist
            self._state[3:6] = (self._state[3:6] + step_ang_mag * ang_dir + np.pi) % (2.0 * np.pi) - np.pi
            self._state[9:12] = (step_ang_mag / dt_step) * ang_dir
        else:
            self._state[3:6] = x_desired[3:6]
            self._state[9:12] = 0.0

        # Workspace safety bounding (-H to +H)
        max_bound = self.config.frame_side_m / 2.0
        self._state[0:3] = np.clip(self._state[0:3], -max_bound, max_bound)

        # ── 2. Active LQR Tension Calculation ────────────────────────────────
        tensions = self.controller.compute_tensions(self._state, x_desired)
        self._latest_tensions = tensions

        # ── 3. Actuator Cable Lengths & Elasticity ───────────────────────────
        target_lengths = self.actuator_model.compute_target_cable_lengths(
            tensions, self._state[0:3], self._state[3:6]
        )
        self._current_cable_lengths = self.actuator_model.rate_limit_lengths(
            self._current_cable_lengths, target_lengths, dt_step
        )

        self._sim_time += dt_step
        return self.get_telemetry()

    def get_encoder_ticks(self) -> np.ndarray:
        """Simulate optical encoder readings from deployed cable lengths."""
        return self.actuator_model.motor_lengths_to_encoder_ticks(self._current_cable_lengths)

    def get_telemetry(self) -> Dict[str, Any]:
        """Package current simulation state into a telemetry dictionary."""
        return {
            "time_s": self._sim_time,
            "position_m": self.position,
            "orientation_rad": self.orientation,
            "position_mm": self.position * 1000.0,
            "orientation_deg": np.rad2deg(self.orientation),
            "linear_velocity_mps": self.linear_velocity,
            "angular_velocity_radps": self.angular_velocity,
            "cable_lengths_m": self.cable_lengths,
            "cable_lengths_mm": self.cable_lengths * 1000.0,
            "tensions_n": self.latest_tensions,
            "encoder_ticks": self.get_encoder_ticks(),
        }
