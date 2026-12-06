"""
main.py  –  Object-Oriented Application Orchestrator for the 8-Cable 6-DOF CDPR.

Architecture:
    • CDPRApplication  --  Root application lifecycle coordinator.
    • ControlThread    --  Real-time 50 Hz control & simulation thread (QThread).
"""

from __future__ import annotations

import sys
import time
from typing import Optional
import numpy as np
from PyQt5 import QtWidgets, QtCore

from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.kinematics import CDPRKinematics
from python_host.control.actuator_mapping import ActuatorModel
from python_host.control.lqr_controller import LQRController
from python_host.control.trajectory import TrajectoryManager
from python_host.control.simulation import CDPRPlantSimulator
from python_host.control.gamepad_controller import GamepadController, GamepadState
from python_host.control.ibvs_bridge_adapter import IBVSBridgeAdapter, DockingState
from python_host.comms.serial_interface import SerialInterface, BaseSerialInterface
from python_host.gui.dashboard import Dashboard
from python_host.diagnostics.flight_recorder import FlightDataRecorder


class ControlThread(QtCore.QThread):
    """
    Real-time 50 Hz LQR Control, Gamepad Polling, and Dynamic Simulation Worker Thread.
    """

    pose_signal = QtCore.pyqtSignal(np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict)
    gamepad_signal = QtCore.pyqtSignal(object, np.ndarray)
    docking_signal = QtCore.pyqtSignal(dict)
    log_signal = QtCore.pyqtSignal(list)

    def __init__(
        self,
        config: CDPRConfig,
        controller: LQRController,
        actuator_model: ActuatorModel,
        gamepad: GamepadController,
        serial_if: BaseSerialInterface,
        dashboard: Dashboard,
    ) -> None:
        super().__init__()
        self.config = config
        self.controller = controller
        self.actuator_model = actuator_model
        self.gamepad = gamepad
        self.serial_if = serial_if
        self.dashboard = dashboard
        self.simulator = CDPRPlantSimulator(
            config=self.config,
            controller=self.controller,
            actuator_model=self.actuator_model,
        )

        self._running = True
        self._estop = False
        self._autonomous_mission = False
        self._is_homing = False
        self._is_landing = False
        self._is_docking = False
        self._is_docked_halted = False
        self._is_blocked_halted = False
        self._blocked_settle_count: int = 0
        self._is_calibrated = False
        self._mission_start_time = 0.0

        # IBVS Vision Docking Bridge (lazy-initialized on first docking request)
        self._ibvs_bridge: Optional[IBVSBridgeAdapter] = None
        self._docking_cycle_counter: int = 0

        # Flight Data Recorder for CSV debugging logs
        self._recorder = FlightDataRecorder(log_dir="logs")

        # Ideal physical base resting lengths for Motors 1..8 (payload resting on ground, 320mm frame):
        # Top Motors (M1, M2, M5, M6 / idx 0, 1, 4, 5): 279.04mm (0.27904m)
        # Bottom Motors (M3, M4, M7, M8 / idx 2, 3, 6, 7): 138.92mm (0.13892m)
        self._base_lengths_m = self.config.base_lengths_m.copy()
        self._measured_lengths = self._base_lengths_m.copy()
        self._last_sent_lengths = self._base_lengths_m.copy()   # Last cable-length command (IBVS winch-lag guard)
        self._motor_stalled = np.zeros(self.config.num_cables, dtype=bool)
        self._motor_encoder_fault = np.zeros(self.config.num_cables, dtype=bool)
        self._prev_measured_lengths = self._base_lengths_m.copy()
        self._motor_pull_anchor_meas_m = self._base_lengths_m.copy()
        self._motor_pull_sign = np.zeros(self.config.num_cables, dtype=np.int8)
        self._motor_stalled_target_m = self._base_lengths_m.copy()
        self._motor_stall_ref_meas_m = self._base_lengths_m.copy()
        self._motor_no_motion_time_s = np.zeros(self.config.num_cables, dtype=np.float64)

        self._wire_gamepad_callbacks()

    def _wire_gamepad_callbacks(self) -> None:
        """Bind physical controller button events to system actions."""
        self.gamepad.on_estop = self.trigger_estop
        self.gamepad.on_clear_estop = self.clear_estop
        self.gamepad.on_reset_origin = self._on_gamepad_reset_origin
        self.gamepad.on_mission_toggle = self._on_gamepad_mission_toggle

    def _on_gamepad_reset_origin(self) -> None:
        self.clear_estop()
        self.stop_mission()
        self._is_calibrated = True
        self.dashboard.status_updated.emit("Origin Reset (Gamepad Button A) — Holding Centre…")

    def _on_gamepad_mission_toggle(self) -> None:
        if self._autonomous_mission:
            if self._is_docking:
                self.stop_docking()
            else:
                self.stop_mission()
                self._is_homing = False
                self._is_landing = False
                self.dashboard.mission_panel.btn_mission.setText("🚀 Execute Mission")
                self.dashboard.mission_panel.btn_calibrate.setText("🏠 Lift to Centre (Calibrate)")
                self.dashboard.system_panel.btn_calibrate.setText("🏠 Lift to Centre")
                self.dashboard.mission_panel.btn_land.setText("🛬 Return to Floor & Land")
                self.dashboard.system_panel.btn_land.setText("🛬 Land on Floor")
                self.dashboard.mission_panel.status_label.setText("STOPPED")
                self.dashboard.status_updated.emit("Mission Paused (Gamepad Button Y)")
        else:
            mode_key = self.dashboard.mission_panel.combo.currentData()
            if mode_key == "ibvs_docking":
                self.start_docking()
                return
            was_in_flight = (
                self._is_docking
                or self._is_docked_halted
                or self._is_blocked_halted
                or self._is_calibrated
                or float(self.simulator.position[2]) > self.config.floor_rest_z_m + 0.015
                or float(np.linalg.norm(self.simulator.position[:2])) > 0.005
            )
            self.dashboard.trajectory_manager.select_trajectory(mode_key)
            self._is_homing = (mode_key == "homing")
            self._is_landing = (mode_key == "landing")
            if self._is_homing:
                homing_traj = self.dashboard.trajectory_manager.active_trajectory
                if was_in_flight and hasattr(homing_traj, "set_retract_to_center_pose"):
                    homing_traj.set_retract_to_center_pose(
                        self.simulator.position, self.simulator.orientation
                    )
                else:
                    if hasattr(homing_traj, "clear_retract_mode"):
                        homing_traj.clear_retract_mode()
                    self.simulator.reset()
            elif self._is_landing:
                landing_traj = self.dashboard.trajectory_manager.get_trajectory("landing")
                if landing_traj and hasattr(landing_traj, "set_initial_pose"):
                    landing_traj.set_initial_pose(self.simulator.position, self.simulator.orientation)
            self.clear_estop()
            self.start_mission()
            self.dashboard.mission_panel.btn_mission.setText("⏹ Stop Mission")
            if self._is_homing:
                self.dashboard.mission_panel.btn_calibrate.setText("⏹ Stop Lift")
                self.dashboard.system_panel.btn_calibrate.setText("⏹ Stop Lift")
            elif self._is_landing:
                self.dashboard.mission_panel.btn_land.setText("⏹ Stop Landing")
                self.dashboard.system_panel.btn_land.setText("⏹ Stop Landing")
            self.dashboard.mission_panel.status_label.setText("CALIBRATING…" if self._is_homing else ("LANDING…" if self._is_landing else "EXECUTING…"))
            self.dashboard.status_updated.emit("Mission Started (Gamepad Button Y)")

    def start_homing(self) -> None:
        """Execute manual or automated startup calibration and lift-off homing routine."""
        if self._autonomous_mission and self._is_homing:
            # Stop if already calibrating
            self.stop_mission()
            self.dashboard.mission_panel.btn_calibrate.setText("🏠 Lift to Centre (Calibrate)")
            self.dashboard.system_panel.btn_calibrate.setText("🏠 Lift to Centre")
            self.dashboard.mission_panel.status_label.setText("READY")
            self.dashboard.status_updated.emit("Lift-Off Sequence Stopped")
            return

        was_in_flight = (
            self._is_docking
            or self._is_docked_halted
            or self._is_blocked_halted
            or self._is_calibrated
            or float(self.simulator.position[2]) > self.config.floor_rest_z_m + 0.015
            or float(np.linalg.norm(self.simulator.position[:2])) > 0.005
        )
        self.dashboard.trajectory_manager.select_trajectory("homing")
        homing_traj = self.dashboard.trajectory_manager.active_trajectory
        self._is_homing = True
        self._is_landing = False
        self._is_docking = False
        self._is_docked_halted = False
        self._is_blocked_halted = False
        self._blocked_settle_count = 0
        if self._ibvs_bridge is not None:
            self._ibvs_bridge.reset_to_idle()
            self.docking_signal.emit(self._ibvs_bridge.get_telemetry_dict())
        self.clear_estop()
        if was_in_flight and hasattr(homing_traj, "set_retract_to_center_pose"):
            homing_traj.set_retract_to_center_pose(
                self.simulator.position, self.simulator.orientation
            )
            status_msg = "🔄 Undocking (-X Retract) & Returning to Centre…"
        else:
            if hasattr(homing_traj, "clear_retract_mode"):
                homing_traj.clear_retract_mode()
            # Ensure plant simulator starts cleanly from the floor resting pose with zero attitude & rate
            self.simulator.reset()
            status_msg = "🔄 Calibrating & Homing: Lifting Off to Centre…"
        self.start_mission()
        self.dashboard.mission_panel.btn_calibrate.setText("⏹ Stop Lift")
        self.dashboard.system_panel.btn_calibrate.setText("⏹ Stop Lift")
        self.dashboard.mission_panel.status_label.setText("CALIBRATING…")
        self.dashboard.status_updated.emit(status_msg)

    def start_landing(self) -> None:
        """Execute automated return-to-center and landing descent to floor."""
        if self._autonomous_mission and self._is_landing:
            # Stop if already landing
            self.stop_mission()
            self.dashboard.mission_panel.btn_land.setText("🛬 Return to Floor & Land")
            self.dashboard.system_panel.btn_land.setText("🛬 Land on Floor")
            self.dashboard.mission_panel.status_label.setText("READY")
            self.dashboard.status_updated.emit("Landing Sequence Stopped")
            return

        landing_traj = self.dashboard.trajectory_manager.get_trajectory("landing")
        if landing_traj and hasattr(landing_traj, "set_initial_pose"):
            landing_traj.set_initial_pose(self.simulator.position, self.simulator.orientation)

        self.dashboard.trajectory_manager.select_trajectory("landing")
        self._is_landing = True
        self._is_homing = False
        self._is_docking = False
        if self._ibvs_bridge is not None:
            self._ibvs_bridge.reset_to_idle()
            self.docking_signal.emit(self._ibvs_bridge.get_telemetry_dict())
        self.clear_estop()
        self.start_mission()
        self.dashboard.mission_panel.btn_land.setText("⏹ Stop Landing")
        self.dashboard.system_panel.btn_land.setText("⏹ Stop Landing")
        self.dashboard.mission_panel.status_label.setText("LANDING…")
        self.dashboard.status_updated.emit("🛬 Returning to Centre & Landing on Floor…")

    def stop(self) -> None:
        self._running = False
        if self._ibvs_bridge:
            self._ibvs_bridge.stop()

    def trigger_estop(self) -> None:
        self._estop = True
        self._autonomous_mission = False
        self._is_homing = False
        self._is_landing = False
        self._is_docking = False
        # Save flight log on emergency stop
        if self._recorder.is_recording:
            self._recorder.stop()

    def clear_estop(self) -> None:
        self._estop = False
        self._is_docked_halted = False
        self._is_blocked_halted = False
        self._blocked_settle_count = 0
        for i in range(self.config.num_cables):
            meas_i = float(self._measured_lengths[i])
            if 0.100 <= meas_i <= 0.315:
                self._motor_encoder_fault[i] = False
            self._motor_stalled[i] = False
            self._motor_pull_sign[i] = 0
            self._motor_no_motion_time_s[i] = 0.0
            self._motor_stall_ref_meas_m[i] = meas_i
            self._motor_pull_anchor_meas_m[i] = meas_i
        self._prev_measured_lengths[:] = self._measured_lengths

    def _apply_motor_stall_protection(
        self, target_lengths: np.ndarray, measured_lengths: np.ndarray, dt: float
    ) -> np.ndarray:
        """
        Protect physical winches against hardware encoder runaways AND endless motor spinning on
        physical workspace/obstruction stalls:
          1. Hardware Encoder Glitch Cutoff (`_motor_encoder_fault`):
             Trips when an encoder jumps > 25.0 mm in a single 20 ms step against the pull
             direction (> 1250 mm/s vs 24 mm/s motor speed) or reads > 315.0 mm.
          2. Sustained Stall Cutoff (`_motor_stalled`, active outside Homing/Landing):
             If any motor has |target - measured| > 10.0 mm continuously for >= 2.0 s while its
             encoder advances < 1.0 mm toward the target (physical hard limit, jammed spool, or
             dead encoder), freeze safe_targets[i] = meas_i so the STM32 immediately drops that
             motor to 0 PWM instead of spinning endlessly. Automatically unlatches as soon as the
             reference returns within 4.0 mm of meas_i or reverses direction.
        """
        safe_targets = np.asarray(target_lengths, dtype=np.float64).copy()
        meas = np.asarray(measured_lengths, dtype=np.float64)
        max_phys_m = 0.315
        check_sustained_stall = not (self._is_homing or self._is_landing)

        for i in range(self.config.num_cables):
            raw_target_i = float(safe_targets[i])
            meas_i = float(meas[i])
            prev_meas_i = float(self._prev_measured_lengths[i])
            self._prev_measured_lengths[i] = meas_i

            step_jump_m = meas_i - prev_meas_i

            # 1. Hardware LPTIM/TIM counter glitch cutoff
            if (raw_target_i < meas_i - 0.005) and (step_jump_m > 0.025 or meas_i > max_phys_m):
                self._motor_encoder_fault[i] = True
                self._motor_stalled[i] = True
                self._motor_pull_sign[i] = -1
                self._motor_stalled_target_m[i] = raw_target_i
                safe_targets[i] = meas_i
                continue

            if self._motor_encoder_fault[i]:
                if (0.100 <= meas_i <= max_phys_m - 0.010) and (raw_target_i >= meas_i - 0.001):
                    self._motor_encoder_fault[i] = False
                    self._motor_stalled[i] = False
                    self._motor_pull_sign[i] = 0
                    self._motor_no_motion_time_s[i] = 0.0
                    self._motor_pull_anchor_meas_m[i] = meas_i
                else:
                    safe_targets[i] = meas_i
                    continue

            # 2. Sustained stall cutoff (ONLY for stationary manual setpoints; NEVER cut a cable
            # to 0 PWM mid-flight during Homing, Landing, or IBVS Docking, where dropping one top
            # cable freewheels the platform and collapses tension across opposing winches — e.g. M6
            # in 191224.csv / 191635.csv). In IBVS Docking, _update_cable_lag_guard already paces
            # the reference pose while keeping all 8 winches actively energized.
            check_sustained_stall = not (self._is_homing or self._is_landing or self._is_docking)
            if not check_sustained_stall:
                self._motor_stalled[i] = False
                self._motor_pull_sign[i] = 0
                self._motor_no_motion_time_s[i] = 0.0
                self._motor_pull_anchor_meas_m[i] = meas_i
                continue

            err_i = raw_target_i - meas_i
            if self._motor_stalled[i]:
                # Auto-release when target moves >= 2.5 mm (new trajectory command), returns near
                # measured length, or reverses pull direction — never stay latched dead across moves.
                target_changed = abs(raw_target_i - float(self._motor_stalled_target_m[i])) >= 0.0025
                if target_changed or abs(err_i) <= 0.004 or (err_i * float(self._motor_pull_sign[i]) < 0.0):
                    self._motor_stalled[i] = False
                    self._motor_pull_sign[i] = 0
                    self._motor_no_motion_time_s[i] = 0.0
                    self._motor_pull_anchor_meas_m[i] = meas_i
                else:
                    safe_targets[i] = meas_i
                    continue

            if abs(err_i) > 0.022:
                sgn = 1 if err_i > 0.0 else -1
                if int(self._motor_pull_sign[i]) != sgn:
                    self._motor_pull_sign[i] = sgn
                    self._motor_pull_anchor_meas_m[i] = meas_i
                    self._motor_no_motion_time_s[i] = max(dt, 0.0)
                else:
                    progress_m = (meas_i - float(self._motor_pull_anchor_meas_m[i])) * sgn
                    if progress_m >= 0.001:
                        self._motor_pull_anchor_meas_m[i] = meas_i
                        self._motor_no_motion_time_s[i] = 0.0
                    else:
                        self._motor_no_motion_time_s[i] += max(dt, 0.0)
                        if self._motor_no_motion_time_s[i] >= 3.5 - 1e-9:
                            self._motor_stalled[i] = True
                            self._motor_stalled_target_m[i] = raw_target_i
                            self._motor_stall_ref_meas_m[i] = meas_i
                            safe_targets[i] = meas_i
                            print(
                                f"[StallProtect] M{i + 1} stalled at stationary manual target ({err_i * 1000.0:+.1f} mm "
                                f"for {self._motor_no_motion_time_s[i]:.1f}s) -> holding {meas_i * 1000.0:.1f} mm until next command"
                            )
            else:
                self._motor_pull_sign[i] = 0
                self._motor_no_motion_time_s[i] = 0.0
                self._motor_pull_anchor_meas_m[i] = meas_i

        if self._is_homing or self._is_landing:
            return safe_targets

        # Coordinated retraction-gated payout pacing: prevent paying-out cables
        # (e.g. M6, M4, M2, M5) from spooling out loose slack ahead of pulling cables
        # while retracting winches are still catching up.
        retract_lag_m = 0.0
        for i in range(8):
            if not self._motor_stalled[i] and safe_targets[i] < meas[i]:
                retract_lag_m = max(retract_lag_m, float(meas[i] - safe_targets[i]))
        if retract_lag_m > 0.006:
            max_payout_lead_m = 0.010
            for j in range(8):
                if not self._motor_stalled[j] and safe_targets[j] > meas[j] + max_payout_lead_m:
                    safe_targets[j] = float(meas[j]) + max_payout_lead_m
        return safe_targets

    def start_mission(self) -> None:
        self._autonomous_mission = True
        self._is_docked_halted = False
        self._is_blocked_halted = False
        self._blocked_settle_count = 0
        self._mission_start_time = time.perf_counter()
        # Start flight recording for this run
        if not self._recorder.is_recording:
            filepath = self._recorder.start()
            self.dashboard.status_updated.emit(f"📹 Recording flight data → {filepath}")

    def stop_mission(self) -> None:
        self._autonomous_mission = False
        self._is_homing = False
        self._is_landing = False
        self._is_docking = False
        # Stop flight recording
        if self._recorder.is_recording:
            self._recorder.stop()
            self.dashboard.status_updated.emit(f"📹 Flight log saved ({self._recorder.row_count} rows): {self._recorder.filepath}")

    def start_docking(self) -> None:
        """Initialize IBVS vision docking mode on the CDPR end-effector."""
        if self._autonomous_mission and self._is_docking:
            # Stop if already docking
            self.stop_docking()
            return

        # Initialize bridge adapter if not already created
        if self._ibvs_bridge is None:
            self._ibvs_bridge = IBVSBridgeAdapter(
                config=self.config,
                kinematics=CDPRKinematics(config=self.config),
            )

        if not self._ibvs_bridge.running:
            if not self._ibvs_bridge.start():
                self.dashboard.status_updated.emit("⚠ Failed to start IBVS Vision Bridge")
                return

        # Initialize docking reference from current plant pose
        self._ibvs_bridge.init_docking(
            start_pos=self.simulator.position,
            start_ori=self.simulator.orientation,
        )

        self._is_docking = True
        self._is_docked_halted = False
        self._is_homing = False
        self._is_landing = False
        self._docking_cycle_counter = 0
        self.clear_estop()
        self.start_mission()
        init_lbl = "🎯 ACQUIRING…" if self._ibvs_bridge.docking_state == DockingState.ACQUIRING else "⏸ WAITING FOR TARGET…"
        self.dashboard.mission_panel.btn_mission.setText("⏹ Stop Docking")
        self.dashboard.mission_panel.status_label.setText(init_lbl)
        self.docking_signal.emit(self._ibvs_bridge.get_telemetry_dict())
        self.dashboard.status_updated.emit(
            "🎯 IBVS Docking Engaged — Target Locked, Stabilizing…"
            if self._ibvs_bridge.docking_state == DockingState.ACQUIRING
            else "🎯 IBVS Docking Engaged — Waiting for target in FOV…"
        )

    def stop_docking(self) -> None:
        """Stop IBVS docking mode and hold current position."""
        # Sync gamepad target pose to current simulated pose so manual loop holds stationary
        self.gamepad.set_target_pose(np.concatenate([self.simulator.position, self.simulator.orientation]))
        self._is_docking = False
        self.stop_mission()
        if self._ibvs_bridge is not None:
            self._ibvs_bridge.reset_to_idle()
            self.docking_signal.emit(self._ibvs_bridge.get_telemetry_dict())
        # Don't stop the bridge entirely — keep it alive for quick re-engagement
        self.dashboard.mission_panel.btn_mission.setText("🚀 Execute Mission")
        self.dashboard.mission_panel.status_label.setText("READY")
        self.dashboard.status_updated.emit("🎯 IBVS Docking Disengaged — Holding Pose")

    def run(self) -> None:
        print(f"[ControlThread] Loop started at {self.config.control_rate_hz} Hz.")
        dt = self.config.control_dt

        while self._running:
            t_start = time.perf_counter()

            try:
                # ── 0. Poll Gamepad Controller at 50 Hz ──────────────────────────
                gp_state = self.gamepad.poll(dt=dt)
                self.gamepad_signal.emit(gp_state, self.gamepad.target_pose)
                if self._is_blocked_halted and (
                    abs(gp_state.left_stick_x) > 0.01
                    or abs(gp_state.left_stick_y) > 0.01
                    or abs(gp_state.right_stick_x) > 0.01
                    or abs(gp_state.right_stick_y) > 0.01
                    or gp_state.dpad_x != 0
                    or gp_state.dpad_y != 0
                ):
                    self._is_blocked_halted = False

                # ── 1. Determine Desired State x_ref ──────────────────────────────
                if self._is_docking and self._autonomous_mission:
                    # ════════════════════════════════════════════════════════════
                    #  IBVS VISION DOCKING MODE
                    #  Integrated Search Pattern & Visual Servoing
                    # ════════════════════════════════════════════════════════════
                    now = time.time()
                    self._docking_cycle_counter += 1

                    # Compute docking reference state, kinematics, and effective twist
                    x_desired, _, twist, docking_state = self._ibvs_bridge.compute_docking_step(
                        current_pos=self.simulator.position,
                        current_ori=self.simulator.orientation,
                        dt=dt,
                        current_time=now,
                        commanded_lengths=self._last_sent_lengths,
                        measured_lengths=self._measured_lengths,
                    )

                    # Step dynamic simulation & LQR controller to track x_desired
                    tlm = self.simulator.step(x_desired, dt=dt)
                    tensions = tlm["tensions_n"]
                    target_lengths = tlm["cable_lengths_m"]

                    # Update docking status on GUI at 5 Hz
                    if self._docking_cycle_counter % 10 == 0:
                        dock_telem = self._ibvs_bridge.get_telemetry_dict()
                        self.docking_signal.emit(dock_telem)

                        # Update mission panel status label
                        state_labels = {
                            "IDLE": "🟢 READY" if dock_telem.get("target_detected", False) else "⚪ IDLE",
                            "SEARCHING": "⏸ TARGET NOT IN FOV",
                            "ACQUIRING": "🎯 ACQUIRING…",
                            "TRACKING": "📡 TRACKING",
                            "DOCKED": "✅ DOCKED",
                            "BLOCKED": "⚠ BLOCKED (HALTED)",
                        }
                        lbl = state_labels.get(docking_state.value, docking_state.value)
                        if docking_state == DockingState.TRACKING and dock_telem.get("dock_verifying", False):
                            v_el = float(dock_telem.get("dock_verify_elapsed_s", 0.0))
                            v_tot = float(dock_telem.get("dock_verify_hold_s", 3.5))
                            lbl = f"⏳ VERIFYING DOCK ({v_el:.1f}/{v_tot:.1f}s)…"
                        elif docking_state == DockingState.TRACKING and dock_telem.get("workspace_limited", False):
                            g_phase = str(dock_telem.get("guidance_phase", ""))
                            lbl = "🔄 RECOVERING…" if "ENVELOPE_RECOVERY" in g_phase else "⚠ WORKSPACE LIMIT"
                        self.dashboard.mission_panel.status_label.setText(lbl)

                    # Send CDPR telemetry back to Jetson at 25 Hz: the FCC needs the host docking
                    # state within ~40 ms to know whether its twist is being executed (observer
                    # anti-windup) and to measure the echoed round-trip time.
                    if self._docking_cycle_counter % 2 == 0:
                        actual_pose = np.zeros(6, dtype=np.float64)
                        actual_pose[:3] = self.simulator.position
                        actual_pose[3:] = np.degrees(self.simulator.orientation)
                        self._ibvs_bridge.send_cdpr_telemetry(
                            actual_pose=actual_pose,
                            cable_tensions_n=tensions,
                            status=docking_state.value,
                            mcu_connected=self.serial_if.is_connected,
                        )

                    # Auto-complete on DOCKED
                    if docking_state == DockingState.DOCKED:
                        # Lock gamepad holding setpoint to exact current coordinates so platform does not snap away
                        self.gamepad.set_target_pose(np.concatenate([self.simulator.position, self.simulator.orientation]))

                        # Immediately notify Jetson FCC that DOCKED is achieved (even on odd cycle count)
                        actual_pose = np.zeros(6, dtype=np.float64)
                        actual_pose[:3] = self.simulator.position
                        actual_pose[3:] = np.degrees(self.simulator.orientation)
                        self._ibvs_bridge.send_cdpr_telemetry(
                            actual_pose=actual_pose,
                            cable_tensions_n=tensions,
                            status="DOCKED",
                            mcu_connected=self.serial_if.is_connected,
                        )

                        # Trigger voice announcement
                        try:
                            from python_host.gui.jetson_tab import play_docked_sound
                            play_docked_sound()
                        except Exception:
                            pass

                        # Immediately command MCU to STOP all winches (freewheel/halt)
                        if self.serial_if.is_connected:
                            self.serial_if.send_raw_command("STOP\n")

                        dock_telem = self._ibvs_bridge.get_telemetry_dict()
                        # Write the final DOCKED confirmation row before stop_mission() closes the CSV
                        if self._recorder.is_recording:
                            fin_ticks = self.serial_if.get_latest_encoder_ticks()
                            if self.serial_if.is_connected and (self.serial_if.is_receiving_data or np.any(fin_ticks != 0)):
                                fin_meas = self._base_lengths_m + (fin_ticks * self.config.meters_per_tick * self.config.encoder_scale_map * self.config.encoder_polarity_map)
                            else:
                                fin_meas = self.simulator.cable_lengths
                            self._recorder.log(
                                mode="IBVS_DOCKING",
                                x_desired=x_desired,
                                sim_position=self.simulator.position,
                                sim_orientation=self.simulator.orientation,
                                tensions=tensions,
                                target_lengths=target_lengths,
                                measured_lengths=fin_meas,
                                ticks=fin_ticks,
                                comms_diag=self.serial_if.get_diagnostics(),
                                ibvs_diag=dock_telem,
                            )

                        self._is_docked_halted = True
                        self.stop_mission()
                        # Emit DOCKED telemetry AFTER stop_mission so GUI badges/status bar lock onto DOCKED
                        self.docking_signal.emit(dock_telem)
                        self.dashboard.status_updated.emit(
                            "✅ IBVS Docking Complete — Physical & Visual Alignment Confirmed! All Motors Halted."
                        )

                    # Auto-halt motors cleanly when AXIS enters BLOCKED outside the mate window
                    elif docking_state == DockingState.TRACKING:
                        fcc_ph = str(self._ibvs_bridge.fcc_guidance_phase or "").split(" ")[0].upper()
                        if (
                            fcc_ph == "BLOCKED"
                            and float(np.linalg.norm(twist[:3])) < 2e-4
                            and float(np.linalg.norm(twist[3:])) < 0.05
                        ):
                            self._blocked_settle_count += 1
                            if self._blocked_settle_count >= 5:
                                if self.serial_if.is_connected:
                                    self.serial_if.send_raw_command("STOP\n")
                                self.gamepad.set_target_pose(
                                    np.concatenate([self.simulator.position, self.simulator.orientation])
                                )
                                self._ibvs_bridge.mark_blocked(
                                    f"AXIS:BLOCKED (Z={self._ibvs_bridge.standoff_z_mm:.1f}mm, lat={self._ibvs_bridge.lateral_mm:.1f}mm)"
                                )
                                dock_telem = self._ibvs_bridge.get_telemetry_dict()
                                if self._recorder.is_recording:
                                    fin_ticks = self.serial_if.get_latest_encoder_ticks()
                                    if self.serial_if.is_connected and (self.serial_if.is_receiving_data or np.any(fin_ticks != 0)):
                                        fin_meas = self._base_lengths_m + (fin_ticks * self.config.meters_per_tick * self.config.encoder_scale_map * self.config.encoder_polarity_map)
                                    else:
                                        fin_meas = self.simulator.cable_lengths
                                    self._recorder.log(
                                        mode="IBVS_DOCKING",
                                        x_desired=x_desired,
                                        sim_position=self.simulator.position,
                                        sim_orientation=self.simulator.orientation,
                                        tensions=tensions,
                                        target_lengths=target_lengths,
                                        measured_lengths=fin_meas,
                                        ticks=fin_ticks,
                                        comms_diag=self.serial_if.get_diagnostics(),
                                        ibvs_diag=dock_telem,
                                    )
                                self._is_docking = False
                                self.stop_mission()
                                self._is_blocked_halted = True
                                self.docking_signal.emit(dock_telem)
                                self.dashboard.mission_panel.btn_mission.setText("🚀 Execute Mission")
                                self.dashboard.mission_panel.status_label.setText("⚠ BLOCKED (HALTED)")
                                self.dashboard.status_updated.emit(
                                    "⚠ IBVS Docking Halted (AXIS:BLOCKED) — Obstruction Reached Outside Mate Band. All Motors Stopped."
                                )
                        else:
                            self._blocked_settle_count = 0

                    # Watchdog failover: if link drops, hold current pose
                    if not self._ibvs_bridge.is_link_healthy() and docking_state == DockingState.TRACKING:
                        self.dashboard.status_updated.emit("⚠ Vision link lost — holding pose")

                    # FCC ESTOP relay
                    if self._ibvs_bridge.is_fcc_estop():
                        self.trigger_estop()
                        self.dashboard.status_updated.emit("⚠ ESTOP from Jetson FCC")

                elif self._autonomous_mission:
                    t_elapsed = time.perf_counter() - self._mission_start_time
                    traj = self.dashboard.trajectory_manager.active_trajectory
                    x_desired = traj.get_reference_state(t_elapsed)

                    if t_elapsed >= traj.duration and traj.duration < float("inf"):
                        if self._is_landing:
                            # Verify physical motor convergence to base resting lengths before completing
                            # Ignore any motor whose encoder slipped/stalled so a single drifted encoder
                            # (e.g. M7 LPTIM1 offset) does not keep the rig energized for 5 extra seconds.
                            cable_errors_mm = np.abs(self._measured_lengths - self._base_lengths_m) * 1000.0
                            active_errs_mm = cable_errors_mm[~self._motor_stalled]
                            max_err_mm = float(np.max(active_errs_mm)) if active_errs_mm.size > 0 else 0.0
                            settled_count = int(np.sum(cable_errors_mm <= 2.5))
                            landing_settled = (
                                (max_err_mm <= 2.5)
                                or (settled_count >= 7 and t_elapsed >= traj.duration + 0.5)
                                or (t_elapsed >= traj.duration + 5.0)
                            )

                            if landing_settled:
                                # Stop motors immediately on MCU so they freewheel and don't spool out slack
                                if self.serial_if.is_connected:
                                    self.serial_if.send_raw_command("STOP")
                                self._autonomous_mission = False
                                self._is_landing = False
                                self._is_calibrated = False
                                self.dashboard.mission_panel.btn_mission.setText("🚀 Execute Mission")
                                self.dashboard.mission_panel.btn_calibrate.setText("🏠 Lift to Centre (Calibrate)")
                                self.dashboard.system_panel.btn_calibrate.setText("🏠 Lift to Centre")
                                self.dashboard.mission_panel.btn_land.setText("🛬 Return to Floor & Land")
                                self.dashboard.system_panel.btn_land.setText("🛬 Land on Floor")
                                self.dashboard.mission_panel.status_label.setText("READY")
                                self.gamepad.reset_target_to_origin()
                                self.dashboard.status_updated.emit(
                                    f"✅ Landing Complete — Platform Safely Rested on Floor (Settle Error: {max_err_mm:.1f}mm)"
                                )
                            else:
                                # Still settling slow 23 RPM motors to ground base lengths
                                self.dashboard.mission_panel.status_label.setText(f"SETTLING ({max_err_mm:.1f}mm)…")
                        else:
                            self._autonomous_mission = False
                            self.dashboard.mission_panel.btn_mission.setText("🚀 Execute Mission")
                            self.dashboard.mission_panel.btn_calibrate.setText("🏠 Lift to Centre (Calibrate)")
                            self.dashboard.system_panel.btn_calibrate.setText("🏠 Lift to Centre")
                            self.dashboard.mission_panel.btn_land.setText("🛬 Return to Floor & Land")
                            self.dashboard.system_panel.btn_land.setText("🛬 Land on Floor")
                            self.dashboard.mission_panel.status_label.setText("READY")
                            if self._is_homing:
                                self._is_homing = False
                                self._is_calibrated = True
                                self.gamepad.reset_target_to_origin()
                                self.dashboard.status_updated.emit("✅ Calibration Complete — Assembly Centred & Ready (🎮 Joystick Active)")
                            else:
                                self.dashboard.status_updated.emit("Mission Completed — Holding Pose")
                elif not self._is_calibrated:
                    # Pre-calibration holding state: Sitting calmly on ground floor
                    x_desired = np.zeros(12, dtype=np.float64)
                    x_desired[2] = self.config.floor_rest_z_m
                else:
                    # Active rate-integrated dual-joystick setpoint
                    x_desired = self.gamepad.get_reference_state_vector()

                # ── 2. Handle ESTOP / Resting State ──────────────────────────────
                if self._is_docking and self._autonomous_mission:
                    # In docking mode, target_lengths already computed above
                    pass
                elif self._estop:
                    tensions = np.full(self.config.num_cables, self.config.tension_min_n, dtype=np.float64)
                    target_lengths = self._base_lengths_m.copy()
                elif not self._is_calibrated and not self._autonomous_mission:
                    # Pre-calibration: Hold ideal ground resting lengths (279.04mm top / 138.92mm bottom)
                    tensions = np.full(self.config.num_cables, self.config.tension_min_n, dtype=np.float64)
                    target_lengths = self._base_lengths_m.copy()
                    tlm = self.simulator.step(x_desired, dt=dt)
                elif self._is_landing and (t_elapsed >= traj.duration):
                    # During landing settling phase: actively command exact base resting lengths to MCU
                    tensions = np.full(self.config.num_cables, self.config.tension_min_n, dtype=np.float64)
                    target_lengths = self._base_lengths_m.copy()
                    tlm = self.simulator.step(x_desired, dt=dt)
                else:
                    # ── 3. Step Dynamic Simulation & LQR Control ─────────────────
                    tlm = self.simulator.step(x_desired, dt=dt)
                    tensions = tlm["tensions_n"]
                    target_lengths = tlm["cable_lengths_m"]

                # ── 4. Transmit to MCU via Serial Bridge ─────────────────────────
                # Only send cable lengths when actively instructed (calibrated or running an autonomous mission).
                # In Standby (pre-calibration) or when DOCKED, do NOT send closed-loop L: commands so motors remain completely motionless.
                if self.serial_if.is_connected and (self._is_calibrated or self._autonomous_mission) and not self._estop and not self._is_docked_halted and not self._is_blocked_halted:
                    has_hw_enc = self.serial_if.is_receiving_data or np.any(self.serial_if.get_latest_encoder_ticks() != 0)
                    cmd_to_mcu = (
                        self._apply_motor_stall_protection(target_lengths, self._measured_lengths, dt)
                        if has_hw_enc else target_lengths
                    )
                    self._last_sent_lengths = np.asarray(cmd_to_mcu, dtype=np.float64).copy()
                    self.serial_if.send_cable_lengths(cmd_to_mcu)
                else:
                    self._last_sent_lengths = np.asarray(target_lengths, dtype=np.float64).copy()

                # ── 5. Retrieve MCU Feedback & Compute Real-Time Cable Lengths ──
                ticks = self.serial_if.get_latest_encoder_ticks()
                if self.serial_if.is_connected and (self.serial_if.is_receiving_data or np.any(ticks != 0)):
                    measured_lengths = self._base_lengths_m + (ticks * self.config.meters_per_tick * self.config.encoder_scale_map * self.config.encoder_polarity_map)
                else:
                    # Fallback to simulated plant cable lengths in simulation mode
                    measured_lengths = self.simulator.cable_lengths

                self._measured_lengths = measured_lengths

                comms_diag = self.serial_if.get_diagnostics()

                # Drain any diagnostic log messages from MCU
                logs = self.serial_if.get_and_clear_logs()
                if logs:
                    self.log_signal.emit(logs)

                # Keep Jetson FCC synchronized at 5 Hz when not actively running the docking loop
                # (e.g. holding DOCKED state after mating, or IDLE/STANDBY during homing/landing)
                if not (self._is_docking and self._autonomous_mission) and self._ibvs_bridge is not None and self._ibvs_bridge.running:
                    self._docking_cycle_counter += 1
                    if self._docking_cycle_counter % 10 == 0:
                        actual_pose = np.zeros(6, dtype=np.float64)
                        actual_pose[:3] = self.simulator.position
                        actual_pose[3:] = np.degrees(self.simulator.orientation)
                        idle_status = (
                            "DOCKED" if self._is_docked_halted
                            else ("BLOCKED" if self._is_blocked_halted else "IDLE")
                        )
                        self._ibvs_bridge.send_cdpr_telemetry(
                            actual_pose=actual_pose,
                            cable_tensions_n=tensions,
                            status=idle_status,
                            mcu_connected=self.serial_if.is_connected,
                        )
                        # Always refresh GUI telemetry at 5 Hz while bridge is running so Jetson tab
                        # shows live Target Lock / Z / IDLE/BLOCKED/DOCKED instead of stale SEARCHING.
                        self.docking_signal.emit(self._ibvs_bridge.get_telemetry_dict())

                # ── 6. Emit GUI Viewport & Actuator Feedback Update Signal ────────
                self.pose_signal.emit(
                    self.simulator.position,
                    self.simulator.orientation,
                    tensions,
                    target_lengths,
                    measured_lengths,
                    ticks,
                    comms_diag,
                )

                # ── 7. Log Flight Data to CSV ─────────────────────────────────
                if self._recorder.is_recording:
                    if self._estop:
                        mode = "ESTOP"
                    elif self._is_homing:
                        mode = "HOMING"
                    elif self._is_landing:
                        mode = "LANDING"
                    elif self._is_docking:
                        mode = "IBVS_DOCKING"
                    elif self._autonomous_mission:
                        mode = "MISSION"
                    elif self._is_calibrated:
                        mode = "CALIBRATED"
                    else:
                        mode = "IDLE"
                    self._recorder.log(
                        mode=mode,
                        x_desired=x_desired,
                        sim_position=self.simulator.position,
                        sim_orientation=self.simulator.orientation,
                        tensions=tensions,
                        target_lengths=target_lengths,
                        measured_lengths=measured_lengths,
                        ticks=ticks,
                        comms_diag=comms_diag,
                        ibvs_diag=self._ibvs_bridge.get_telemetry_dict() if self._ibvs_bridge else None,
                    )
            except Exception as e:
                print(f"[ControlThread] Loop iteration error: {e}")

            # ── 8. Precise Control Loop Timing ───────────────────────────────
            elapsed = time.perf_counter() - t_start
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        print("[ControlThread] Loop terminated.")


class CDPRApplication:
    """
    Top-level application orchestrator wiring models, controllers, comms, and GUI.
    """

    def __init__(self, config: Optional[CDPRConfig] = None) -> None:
        self.config = config or DEFAULT_CONFIG

        print("=" * 70)
        print("  CDPR 6-DOF Object-Oriented Host Application")
        print(f"  Frame Side: {self.config.frame_side_m*1000:.0f} mm | Mass: {self.config.payload_mass_kg:.2f} kg | Cables: {self.config.num_cables}")
        print("=" * 70)

        # 1. Instantiate Core Models & Gamepad Subsystem
        self.kinematics = CDPRKinematics(config=self.config)
        self.actuator_model = ActuatorModel(config=self.config, kinematics=self.kinematics)
        self.controller = LQRController(config=self.config, kinematics=self.kinematics)
        self.gamepad = GamepadController(config=self.config)

        print(f"[CDPRApp] Synthesised LQR Gain Matrix K {self.controller.K.shape}")
        print(f"[CDPRApp] Equilibrium Prestress T_eq: {np.round(self.controller.T_eq, 2)} N")

        # 2. Instantiate Comms
        self.serial_if = SerialInterface(config=self.config)

        # 3. Instantiate Qt GUI
        self.qt_app = QtWidgets.QApplication(sys.argv)
        self.qt_app.setStyle("Fusion")
        self.dashboard = Dashboard(config=self.config)
        self.dashboard.refresh_port_list()

        # 4. Instantiate & Wire Control Worker
        self.ctrl_thread = ControlThread(
            config=self.config,
            controller=self.controller,
            actuator_model=self.actuator_model,
            gamepad=self.gamepad,
            serial_if=self.serial_if,
            dashboard=self.dashboard,
        )
        self.ctrl_thread.pose_signal.connect(self.dashboard.pose_updated)
        self.ctrl_thread.gamepad_signal.connect(self.dashboard.gamepad_updated)
        self.ctrl_thread.docking_signal.connect(self.dashboard._on_docking_update)
        self.ctrl_thread.log_signal.connect(self.dashboard.diag_tab.append_logs)

        self._bind_ui_events()

    def _bind_ui_events(self) -> None:
        """Connect UI user interaction events."""
        def on_connect():
            if self.serial_if.is_connected:
                self.serial_if.stop()
                self.dashboard.status_updated.emit("Disconnected (Simulation Mode)")
            else:
                port = self.dashboard.port_combo.currentText()
                if port and not port.startswith("("):
                    self.serial_if.port = port
                    ok = self.serial_if.start()
                    if ok:
                        # Ensure MCU is in clean Standby / Freewheel mode (no motor spin)
                        self.serial_if.send_raw_command("STOP")
                        self.dashboard.status_updated.emit("🟢 Connected — Standby (Motors Motionless)")
                    else:
                        self.dashboard.status_updated.emit("Connection Failed")
                else:
                    self.dashboard.status_updated.emit("Offline (Simulation Mode)")

        def on_estop():
            self.ctrl_thread.trigger_estop()
            self.dashboard.status_updated.emit("⚠ EMERGENCY STOP ACTIVE")

        def on_send():
            pending = self.dashboard.setpoint_panel.get_pending_setpoint()
            self.dashboard.commit_setpoint()
            self.gamepad.set_target_pose(pending)
            self.ctrl_thread.clear_estop()
            self.ctrl_thread.stop_mission()
            self.ctrl_thread._is_calibrated = True
            self.dashboard.status_updated.emit("Setpoint Committed — Moving…")

        def on_reset():
            self.dashboard.reset_to_centre()
            self.gamepad.reset_target_to_origin()
            self.ctrl_thread.clear_estop()
            self.ctrl_thread.stop_mission()
            self.ctrl_thread._is_calibrated = True
            self.dashboard.status_updated.emit("Reset to Centre — Moving…")

        def on_rescan():
            connected = self.gamepad.refresh_devices()
            if connected:
                self.dashboard.status_updated.emit(f"🎮 Gamepad Connected: {self.gamepad.device_name}")
            else:
                self.dashboard.status_updated.emit("🎮 No Physical Gamepad (Virtual Mode)")

        def on_mission_toggle():
            if self.ctrl_thread._autonomous_mission:
                if self.ctrl_thread._is_docking:
                    self.ctrl_thread.stop_docking()
                else:
                    self.ctrl_thread.stop_mission()
                    self.dashboard.mission_panel.btn_mission.setText("🚀 Execute Mission")
                    self.dashboard.mission_panel.status_label.setText("STOPPED")
            else:
                mode_key = self.dashboard.mission_panel.combo.currentData()
                if mode_key == "ibvs_docking":
                    self.ctrl_thread.start_docking()
                    return
                self.dashboard.trajectory_manager.select_trajectory(mode_key)
                self.ctrl_thread._is_homing = (mode_key == "homing")
                self.ctrl_thread.clear_estop()
                self.ctrl_thread.start_mission()
                self.dashboard.mission_panel.btn_mission.setText("⏹ Stop Mission")
                self.dashboard.mission_panel.status_label.setText("CALIBRATING…" if self.ctrl_thread._is_homing else "EXECUTING…")

        def on_sensitivity_changed(trans_mps: float, rot_radps: float):
            self.gamepad.set_translation_speed(trans_mps)
            self.gamepad.set_rotation_speed(rot_radps)

        self.dashboard.btn_connect.clicked.connect(on_connect)
        self.dashboard.btn_rescan_ports.clicked.connect(self.dashboard.refresh_port_list)
        self.dashboard.btn_estop.clicked.connect(on_estop)
        self.dashboard.btn_send.clicked.connect(on_send)
        self.dashboard.btn_reset.clicked.connect(on_reset)
        self.dashboard.btn_rescan_gamepad.clicked.connect(on_rescan)
        self.dashboard.system_panel.btn_calibrate.clicked.connect(self.ctrl_thread.start_homing)
        self.dashboard.mission_panel.btn_calibrate.clicked.connect(self.ctrl_thread.start_homing)
        self.dashboard.system_panel.btn_land.clicked.connect(self.ctrl_thread.start_landing)
        self.dashboard.mission_panel.btn_land.clicked.connect(self.ctrl_thread.start_landing)
        self.dashboard.homing_requested.connect(self.ctrl_thread.start_homing)
        self.dashboard.landing_requested.connect(self.ctrl_thread.start_landing)
        self.dashboard.sensitivity_changed.connect(on_sensitivity_changed)
        self.dashboard.mission_panel.btn_mission.clicked.connect(on_mission_toggle)
        self.dashboard.raw_command_requested.connect(self.serial_if.send_raw_command)

    def run(self) -> int:
        """Launch GUI and start control loop in holding pose (manual homing on user demand)."""
        self.dashboard.show()
        self.ctrl_thread.start()
        exit_code = self.qt_app.exec_()
        self.shutdown()
        return exit_code

    def shutdown(self) -> None:
        """Clean shutdown of all worker threads and hardware connections."""
        print("[CDPRApp] Initiating shutdown…")
        self.ctrl_thread.stop()
        self.ctrl_thread.wait(2000)
        self.serial_if.stop()
        # Stop IBVS bridge if it was running
        if self.ctrl_thread._ibvs_bridge:
            self.ctrl_thread._ibvs_bridge.stop()
        print("[CDPRApp] Shutdown complete.")


def main():
    app = CDPRApplication()
    sys.exit(app.run())


if __name__ == "__main__":
    main()

