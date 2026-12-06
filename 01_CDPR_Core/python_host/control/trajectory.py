"""
trajectory.py  –  Object-Oriented 6-DOF Trajectory Generation Hierarchy for the CDPR.

Provides:
    • BaseTrajectory (Abstract Base Class)
    • HoverTrajectory (Static 6-DOF Setpoint)
    • AttitudeValidationTrajectory (Matches MATLAB get_6DOF_trajectory.m)
    • FourStageMissionTrajectory (Matches MATLAB_TRANSITION_GUIDE.md 4-Stage Mission)
    • PointToPointTrajectory (Smooth Cosine / Quintic Blend between Poses)
    • TrajectoryManager (Runtime trajectory selector and evaluator)

All output state vectors are (12,) in SI units:
    x_ref = [X, Y, Z, φ (roll), θ (pitch), ψ (yaw),
             dX, dY, dZ, dφ (roll_rate), dθ (pitch_rate), dψ (yaw_rate)]
Units: [m, rad, m/s, rad/s]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Dict
import numpy as np

from python_host.config import DEFAULT_CONFIG


class BaseTrajectory(ABC):
    """
    Abstract Base Class for all CDPR 6-DOF trajectories.
    """

    def __init__(self, name: str, duration: float = 0.0, description: str = "") -> None:
        self.name = name
        self.duration = duration
        self.description = description

    @abstractmethod
    def get_reference_state(self, t: float) -> np.ndarray:
        """
        Evaluate reference state x_ref(t) in ℝ¹² at time t (seconds).

        Returns
        -------
        x_ref : (12,) array containing [P (m), theta (rad), v (m/s), euler_rates (rad/s)]
        """
        pass

    def __call__(self, t: float) -> np.ndarray:
        return self.get_reference_state(t)


class HoverTrajectory(BaseTrajectory):
    """
    Holds a constant 6-DOF position and attitude setpoint with zero velocities.
    """

    def __init__(
        self,
        target_pose: Optional[np.ndarray] = None,
        name: str = "Hover Setpoint",
    ) -> None:
        super().__init__(name=name, duration=float("inf"), description="Static 6-DOF Hover")
        self._target_pose = np.zeros(6, dtype=np.float64)
        if target_pose is not None:
            self.set_target(target_pose)

    def set_target(self, target_pose: np.ndarray) -> None:
        """Set target pose [X, Y, Z (m), Roll, Pitch, Yaw (rad)]."""
        self._target_pose = np.asarray(target_pose, dtype=np.float64).flatten()[:6]

    @property
    def target_pose(self) -> np.ndarray:
        return self._target_pose.copy()

    def get_reference_state(self, t: float) -> np.ndarray:
        x_ref = np.zeros(12, dtype=np.float64)
        x_ref[0:6] = self._target_pose
        return x_ref


class AttitudeValidationTrajectory(BaseTrajectory):
    """
    Attitude Validation Trajectory for CDPR (50-second benchmark).
    Matches MATLAB get_6DOF_trajectory.m exactly:
        Phase 1 (0 to 5s)   : Lift-off from Z = -0.20 m to 0.0 m
        Phase 2 (5 to 15s)  : Pure Roll oscillation (±20°)
        Phase 3 (15 to 25s) : Pure Pitch oscillation (±20°)
        Phase 4 (25 to 35s) : Pure Yaw oscillation (±30°)
        Phase 5 (35 to 45s) : Coupled 3-axis oscillation (Roll ±15°, Pitch ±15°, Yaw ±25°)
        Phase 6 (45s onward): Steady hold at origin [0, 0, 0, 0, 0, 0]
    """

    def __init__(self) -> None:
        super().__init__(
            name="Attitude Validation (MATLAB 50s)",
            duration=50.0,
            description="6-Phase Roll/Pitch/Yaw limit stress test matching get_6DOF_trajectory.m",
        )

    def get_reference_state(self, t: float) -> np.ndarray:
        x_traj = np.zeros(12, dtype=np.float64)

        # ── PHASE 1: LIFT OFF (0 to 5s) ──────────────────────────────────────
        if t < 5.0:
            progress = t / 5.0
            alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
            x_traj[2] = (1.0 - alpha) * (-0.20) + alpha * (0.0)

        # ── PHASE 2: PURE ROLL (5 to 15s) ────────────────────────────────────
        elif 5.0 <= t < 15.0:
            t_loc = t - 5.0
            progress = t_loc / 10.0
            envelope = 0.5 * (1.0 - np.cos(progress * 2.0 * np.pi))
            x_traj[3] = np.deg2rad(20.0) * envelope * np.sin(2.0 * np.pi * progress)

        # ── PHASE 3: PURE PITCH (15 to 25s) ──────────────────────────────────
        elif 15.0 <= t < 25.0:
            t_loc = t - 15.0
            progress = t_loc / 10.0
            envelope = 0.5 * (1.0 - np.cos(progress * 2.0 * np.pi))
            x_traj[4] = np.deg2rad(20.0) * envelope * np.sin(2.0 * np.pi * progress)

        # ── PHASE 4: PURE YAW (25 to 35s) ────────────────────────────────────
        elif 25.0 <= t < 35.0:
            t_loc = t - 25.0
            progress = t_loc / 10.0
            envelope = 0.5 * (1.0 - np.cos(progress * 2.0 * np.pi))
            x_traj[5] = np.deg2rad(30.0) * envelope * np.sin(2.0 * np.pi * progress)

        # ── PHASE 5: COUPLED ROTATION (35 to 45s) ────────────────────────────
        elif 35.0 <= t < 45.0:
            t_loc = t - 35.0
            progress = t_loc / 10.0
            envelope = 0.5 * (1.0 - np.cos(progress * 2.0 * np.pi))
            x_traj[3] = np.deg2rad(15.0) * envelope * np.sin(2.0 * np.pi * progress)
            x_traj[4] = np.deg2rad(15.0) * envelope * np.cos(2.0 * np.pi * progress)
            x_traj[5] = np.deg2rad(25.0) * envelope * np.sin(4.0 * np.pi * progress)

        # ── PHASE 6: STEADY HOLD (45s onward) ────────────────────────────────
        else:
            x_traj[0:12] = 0.0

        return x_traj


class FourStageMissionTrajectory(BaseTrajectory):
    """
    4-Stage Mission Profile Trajectory (60 seconds).
    Matches MATLAB_TRANSITION_GUIDE.md §3.2 (converted to SI meters):
        Phase 1 (0 to 5s)   : Lift-off from (0, 0, -0.10 m) to (0, 0, 0 m)
        Phase 2 (5 to 15s)  : 6-DOF Spiral (0.06 m amplitude) with attitude banking
        Phase 3 (15 to 20s) : Smooth cosine return to origin (0, 0, 0 m)
        Phase 4 (20 to 60s) : Pure 3-axis rotation demo (±14° roll/pitch, ±23° yaw)
    """

    def __init__(self) -> None:
        super().__init__(
            name="4-Stage Mission Profile (60s)",
            duration=60.0,
            description="Comprehensive 6-DOF spiral, translational & rotational mission profile",
        )

    def get_reference_state(self, t: float) -> np.ndarray:
        x_traj = np.zeros(12, dtype=np.float64)

        # ── Phase 1: Lift Off (0 to 5s) ──────────────────────────────────────
        if t < 5.0:
            progress = t / 5.0
            alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
            start_pos = np.array([0.0, 0.0, -0.100])  # -100 mm
            end_pos   = np.array([0.0, 0.0,  0.000])  # 0 mm
            x_traj[0:3] = (1.0 - alpha) * start_pos + alpha * end_pos

        # ── Phase 2: 6-DOF Spiral (5 to 15s) ─────────────────────────────────
        elif 5.0 <= t < 15.0:
            t_local = t - 5.0
            ramp = min(1.0, t_local)
            omega = 1.0
            amp = 0.060 * ramp  # 60 mm amplitude

            x_traj[0] = amp * np.sin(omega * t_local)          # X (m)
            x_traj[1] = amp * np.cos(omega * t_local)          # Y (m)
            x_traj[2] = 0.040 * ramp * np.sin(2.0 * t_local)   # Z (m)

            x_traj[3] = 0.20 * ramp * np.sin(1.5 * t_local)    # Roll (rad)
            x_traj[4] = 0.20 * ramp * np.cos(1.5 * t_local)    # Pitch (rad)
            x_traj[5] = 0.30 * ramp * np.sin(0.5 * t_local)    # Yaw (rad)

        # ── Phase 3: Return to Center (15 to 20s) ────────────────────────────
        elif 15.0 <= t < 20.0:
            t_local = t - 15.0
            progress = t_local / 5.0
            alpha = 0.5 * (1.0 - np.cos(progress * np.pi))

            t_end_p2 = 10.0
            last_pos = np.array([
                0.060 * np.sin(1.0 * t_end_p2),
                0.060 * np.cos(1.0 * t_end_p2),
                0.040 * np.sin(2.0 * t_end_p2),
            ])
            x_traj[0:3] = (1.0 - alpha) * last_pos + alpha * np.zeros(3)

        # ── Phase 4: Pure Rotation Demo (20 to 60s) ──────────────────────────
        else:
            t_local = t - 20.0
            x_traj[0:3] = 0.0
            x_traj[3] = 0.25 * np.sin(2.0 * t_local)  # Roll (±14 deg)
            x_traj[4] = 0.25 * np.cos(2.0 * t_local)  # Pitch (±14 deg)
            x_traj[5] = 0.40 * np.sin(t_local)        # Yaw (±23 deg)

        return x_traj


class PointToPointTrajectory(BaseTrajectory):
    """
    Smooth cosine-interpolated point-to-point transition between start and goal poses.
    """

    def __init__(
        self,
        start_pose: np.ndarray,
        goal_pose: np.ndarray,
        duration: float = 5.0,
    ) -> None:
        super().__init__(
            name="Point-to-Point Blend",
            duration=max(0.1, duration),
            description=f"Smooth {duration:.1f}s transition between 6-DOF setpoints",
        )
        self.start_pose = np.asarray(start_pose, dtype=np.float64).flatten()[:6]
        self.goal_pose = np.asarray(goal_pose, dtype=np.float64).flatten()[:6]

    def get_reference_state(self, t: float) -> np.ndarray:
        x_ref = np.zeros(12, dtype=np.float64)
        if t <= 0.0:
            x_ref[0:6] = self.start_pose
        elif t >= self.duration:
            x_ref[0:6] = self.goal_pose
        else:
            progress = t / self.duration
            alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
            d_alpha = 0.5 * np.pi / self.duration * np.sin(progress * np.pi)

            # Interpolate pose
            x_ref[0:6] = (1.0 - alpha) * self.start_pose + alpha * self.goal_pose
            # Derivative (velocities)
            x_ref[6:12] = d_alpha * (self.goal_pose - self.start_pose)

        return x_ref


class HomingCalibrationTrajectory(BaseTrajectory):
    """
    Automatic Startup Calibration, Lift-Off Homing, and Post-Docking Undock-to-Centre Trajectory.
    
    Modes:
      A. Floor Startup Lift-Off (default, _retract_mode = False):
         Phase 1 (0 to t_pretension): Pre-tensions cables at floor resting altitude (Z = floor_z_m).
         Phase 2 (t_pretension to t_pretension + t_lift): Smooth S-curve cosine lift-off to origin (Z = 0.0 m).
         Phase 3 (thereafter): Steady hold at origin [0, 0, 0, 0, 0, 0] with zero velocity.
      B. Post-Docking / In-Flight Retract-to-Centre (_retract_mode = True):
         Phase 1 (0 to t_retract): Move straight back along -X first (holding Y, Z and leveling RPY to 0)
                                   so the 40 mm docking petals clear the target docking port without collision.
         Phase 2 (t_retract to t_retract + t_center): Smooth S-curve from retracted pose to centre [0, 0, 0, 0, 0, 0].
         Phase 3 (thereafter): Steady hold at origin [0, 0, 0, 0, 0, 0].
    """

    def __init__(
        self,
        floor_z_m: float = DEFAULT_CONFIG.floor_rest_z_m,
        t_pretension: float = 1.0,
        t_lift: float = 6.0,
    ) -> None:
        duration = t_pretension + t_lift
        super().__init__(
            name="Hardware Startup Homing & Calibration",
            duration=duration,
            description=f"Smooth lift-off from floor (Z={floor_z_m*1000:.0f}mm) or -X undock retract to center (0,0,0)",
        )
        self.floor_z_m = floor_z_m
        self.t_pretension = t_pretension
        self.t_lift = t_lift
        self._retract_mode: bool = False
        self._initial_pose = np.zeros(6, dtype=np.float64)
        self._retract_x_m: float = -0.030
        self.t_retract: float = 2.4
        self.t_center: float = 3.4

    def clear_retract_mode(self) -> None:
        """Reset to standard floor-to-centre startup calibration lift-off."""
        self._retract_mode = False
        self.duration = self.t_pretension + self.t_lift

    def set_retract_to_center_pose(self, pos: np.ndarray, ori: Optional[np.ndarray] = None) -> None:
        """
        Configure 2-stage post-docking undock & return-to-centre from current in-flight pose:
          1. Back straight out in -X by 55 mm (to [-48, -20] mm) while holding Y, Z and leveling RPY -> 0.
          2. Smoothly move from [x_retract, y_start, z_start, 0, 0, 0] to centre [0, 0, 0, 0, 0, 0].
        """
        self._initial_pose = np.zeros(6, dtype=np.float64)
        pos_arr = np.asarray(pos, dtype=np.float64).flatten()
        if len(pos_arr) >= 6:
            self._initial_pose[:] = pos_arr[:6]
        elif len(pos_arr) >= 3:
            self._initial_pose[0:3] = pos_arr[:3]
            if ori is not None:
                ori_arr = np.asarray(ori, dtype=np.float64).flatten()
                self._initial_pose[3:6] = ori_arr[:3]
        x0 = float(self._initial_pose[0])
        self._retract_x_m = float(np.clip(x0 - 0.055, -0.048, -0.020)) if x0 > -0.015 else x0
        self.t_retract = 2.4 if x0 > -0.015 else 0.6
        self.t_center = 3.4
        self._retract_mode = True
        self.duration = self.t_retract + self.t_center

    def get_reference_state(self, t: float) -> np.ndarray:
        x_ref = np.zeros(12, dtype=np.float64)

        if self._retract_mode:
            p0 = self._initial_pose
            mid_pose = np.array([self._retract_x_m, p0[1], p0[2], 0.0, 0.0, 0.0], dtype=np.float64)
            if t < self.t_retract and self.t_retract > 0:
                # Stage 1: Move straight back in -X to clear the docking port while holding Y, Z and leveling RPY
                progress = t / self.t_retract
                alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
                d_alpha = 0.5 * (np.pi / self.t_retract) * np.sin(progress * np.pi)
                x_ref[0:6] = (1.0 - alpha) * p0 + alpha * mid_pose
                x_ref[6:12] = d_alpha * (mid_pose - p0)
            elif t < (self.t_retract + self.t_center) and self.t_center > 0:
                # Stage 2: Smoothly move from retracted -X pose to centre [0, 0, 0, 0, 0, 0]
                t_c = t - self.t_retract
                progress = t_c / self.t_center
                alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
                d_alpha = 0.5 * (np.pi / self.t_center) * np.sin(progress * np.pi)
                x_ref[0:6] = (1.0 - alpha) * mid_pose
                x_ref[6:12] = -d_alpha * mid_pose
            else:
                x_ref[0:12] = 0.0
            return x_ref

        if t < self.t_pretension:
            # Hold at floor resting altitude while cables tension
            x_ref[2] = self.floor_z_m
        elif t < (self.t_pretension + self.t_lift):
            # Smooth S-curve cosine lift-off
            t_lift_elapsed = t - self.t_pretension
            progress = t_lift_elapsed / self.t_lift
            alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
            d_alpha = 0.5 * (np.pi / self.t_lift) * np.sin(progress * np.pi)

            # Position
            x_ref[2] = (1.0 - alpha) * self.floor_z_m + alpha * 0.0
            # Velocity
            x_ref[8] = d_alpha * (0.0 - self.floor_z_m)
        else:
            # Steady hold at center
            x_ref[0:12] = 0.0

        return x_ref


class ReturnToFloorLandingTrajectory(BaseTrajectory):
    """
    Automatic Return-to-Floor and Controlled Landing Trajectory.
    
    Stages:
        Phase 1 (0 to t_recenter): Smooth transition from any off-center pose [x,y,z,roll,pitch,yaw] to origin [0,0,0,0,0,0].
        Phase 2 (t_recenter to t_recenter + t_descent): Smooth S-curve cosine descent from Z = 0.0m to Z = floor_z_m.
        Phase 3 (t_recenter + t_descent to duration): Steady hold at ground floor allowing motors to settle to resting lengths.
    """

    def __init__(
        self,
        floor_z_m: float = DEFAULT_CONFIG.floor_rest_z_m,
        t_recenter: float = 3.0,
        t_descent: float = 7.5,
        t_hold: float = 2.5,
        initial_pose: Optional[np.ndarray] = None,
    ) -> None:
        duration = t_recenter + t_descent + t_hold
        super().__init__(
            name="Return to Floor & Landing",
            duration=duration,
            description=f"Smooth landing descent to floor (Z={floor_z_m*1000:.0f}mm, {duration:.1f}s)",
        )
        self.floor_z_m = floor_z_m
        self.t_recenter = t_recenter
        self.t_descent = t_descent
        self.t_hold = t_hold
        self._initial_pose = np.zeros(6, dtype=np.float64)
        if initial_pose is not None:
            self.set_initial_pose(initial_pose)

    def set_initial_pose(self, pos: np.ndarray, ori: Optional[np.ndarray] = None) -> None:
        """Update initial starting pose for seamless transition from active position."""
        self._initial_pose = np.zeros(6, dtype=np.float64)
        pos_arr = np.asarray(pos, dtype=np.float64).flatten()
        if len(pos_arr) >= 6:
            self._initial_pose[:] = pos_arr[:6]
        elif len(pos_arr) >= 3:
            self._initial_pose[0:3] = pos_arr[:3]
            if ori is not None:
                ori_arr = np.asarray(ori, dtype=np.float64).flatten()
                self._initial_pose[3:6] = ori_arr[:3]
        elif len(pos_arr) > 0:
            self._initial_pose[0:len(pos_arr)] = pos_arr

    def get_reference_state(self, t: float) -> np.ndarray:
        x_ref = np.zeros(12, dtype=np.float64)

        if t < self.t_recenter and self.t_recenter > 0:
            p0 = self._initial_pose
            if float(p0[0]) > -0.010 and self.t_recenter >= 2.0:
                # If landing is triggered while docked/forward in +X, retract straight back in -X
                # during the first 45% of t_recenter while holding Y, Z so petals clear the port.
                t_ret = 0.45 * self.t_recenter
                t_cen = self.t_recenter - t_ret
                x_back = float(np.clip(p0[0] - 0.055, -0.045, -0.020))
                mid_p = np.array([x_back, p0[1], p0[2], 0.0, 0.0, 0.0], dtype=np.float64)
                if t < t_ret:
                    prog = t / t_ret
                    alpha = 0.5 * (1.0 - np.cos(prog * np.pi))
                    d_alpha = 0.5 * (np.pi / t_ret) * np.sin(prog * np.pi)
                    x_ref[0:6] = (1.0 - alpha) * p0 + alpha * mid_p
                    x_ref[6:12] = d_alpha * (mid_p - p0)
                else:
                    prog = (t - t_ret) / t_cen
                    alpha = 0.5 * (1.0 - np.cos(prog * np.pi))
                    d_alpha = 0.5 * (np.pi / t_cen) * np.sin(prog * np.pi)
                    x_ref[0:6] = (1.0 - alpha) * mid_p
                    x_ref[6:12] = -d_alpha * mid_p
            else:
                # Phase 1: Smoothly blend from initial pose to origin [0,0,0,0,0,0]
                progress = t / self.t_recenter
                alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
                d_alpha = 0.5 * (np.pi / self.t_recenter) * np.sin(progress * np.pi)

                x_ref[0:6] = (1.0 - alpha) * self._initial_pose
                x_ref[6:12] = -d_alpha * self._initial_pose
        elif t < (self.t_recenter + self.t_descent):
            # Phase 2: Smooth S-curve cosine descent from Z=0 to Z=floor_z_m
            t_desc_elapsed = t - self.t_recenter
            progress = t_desc_elapsed / self.t_descent if self.t_descent > 0 else 1.0
            alpha = 0.5 * (1.0 - np.cos(progress * np.pi))
            d_alpha = 0.5 * (np.pi / self.t_descent) * np.sin(progress * np.pi) if self.t_descent > 0 else 0.0

            # Position
            x_ref[2] = (1.0 - alpha) * 0.0 + alpha * self.floor_z_m
            # Velocity
            x_ref[8] = d_alpha * (self.floor_z_m - 0.0)
        else:
            # Phase 3: Steady hold at floor resting altitude while cable errors zero out
            x_ref[2] = self.floor_z_m

        return x_ref


class TrajectoryManager:
    """
    Manages active trajectory selection, execution state, and evaluation.
    """

    def __init__(self) -> None:
        self._trajectories: Dict[str, BaseTrajectory] = {
            "hover": HoverTrajectory(),
            "homing": HomingCalibrationTrajectory(),
            "landing": ReturnToFloorLandingTrajectory(),
            "attitude_validation": AttitudeValidationTrajectory(),
            "four_stage_mission": FourStageMissionTrajectory(),
        }
        self._active_key = "hover"
        self._start_time: Optional[float] = None
        self._is_running = False

    def get_trajectory(self, key: str) -> Optional[BaseTrajectory]:
        return self._trajectories.get(key)


    @property
    def active_trajectory(self) -> BaseTrajectory:
        return self._trajectories[self._active_key]

    @property
    def is_running(self) -> bool:
        return self._is_running

    def register_trajectory(self, key: str, trajectory: BaseTrajectory) -> None:
        self._trajectories[key] = trajectory

    def select_trajectory(self, key: str) -> None:
        if key not in self._trajectories:
            raise KeyError(f"Trajectory '{key}' not registered. Available: {list(self._trajectories.keys())}")
        self._active_key = key
        self._is_running = False
        self._start_time = None

    def start(self, current_time: float) -> None:
        self._start_time = current_time
        self._is_running = True

    def stop(self) -> None:
        self._is_running = False
        self._start_time = None

    def evaluate(self, current_time: float) -> np.ndarray:
        """
        Evaluate the active trajectory at the current timestamp.
        """
        if not self._is_running or self._start_time is None:
            return self.active_trajectory.get_reference_state(0.0)

        elapsed = current_time - self._start_time
        return self.active_trajectory.get_reference_state(elapsed)
