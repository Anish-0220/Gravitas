"""
ibvs_bridge_adapter.py  –  IBVS Vision Bridge Integration for the CDPR Control Loop.

Provides:
    • IBVSBridgeAdapter  --  Wraps the CDPRVisionBridge UDP receiver with a 4-state
                             docking state machine (SEARCHING → ACQUIRING → TRACKING → DOCKED),
                             a slow sinusoidal search/scan pattern generator for target
                             acquisition when the docking port is out of FOV, twist-to-cable-
                             length differential inverse kinematics mapping, and safety
                             watchdog with automatic HOLD_POSE failover.

Architecture:
    Jetson Orin Nano (FCC)  ──UDP:5005──►  IBVSBridgeAdapter  ──►  Cable Length Targets
                             ◄──UDP:5006──  (CDPR Pose Telemetry)

The adapter is instantiated inside ControlThread and queried every 50 Hz control cycle
to produce either:
    1. A search-pattern twist (when target not in FOV), OR
    2. The IBVS guidance twist from the Jetson (when target is detected and tracking).

The twist is then mapped through the existing CDPRKinematics engine into 8-cable length
rate targets, integrated over dt, and sent to the STM32 MCU.
"""

from __future__ import annotations

import sys
import os
import time
import socket
import json
import threading
import math
from enum import Enum
from typing import Optional, Dict, Any, Tuple
import numpy as np

from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.kinematics import CDPRKinematics

try:
    from python_host.gui.jetson_tab import play_docked_sound
except Exception:
    def play_docked_sound():
        pass


class DockingState(Enum):
    """Docking state machine phases."""
    IDLE       = "IDLE"         # Docking not active (standby / calibrated / manual hold)
    SEARCHING  = "SEARCHING"    # Active docking, target not in FOV — holding stationary (zero twist)
    ACQUIRING  = "ACQUIRING"    # Target detected — stabilizing before tracking
    TRACKING   = "TRACKING"     # IBVS/AXIS active — converging to docking alignment
    DOCKED     = "DOCKED"       # Alignment & physical mate achieved — holding pose
    BLOCKED    = "BLOCKED"      # Halted cleanly on physical obstruction outside mate window


class IBVSBridgeAdapter:
    """
    Integrates IBVS vision-guided docking into the CDPR 50 Hz control loop.

    Responsibilities:
        1. Receive 6-DOF twist commands from Jetson via UDP (CDPRVisionBridge protocol)
        2. Manage SEARCHING → ACQUIRING → TRACKING → DOCKED state machine
        3. Generate slow sinusoidal scan pattern when target is out of FOV
        4. Map effective twist to 8-cable length targets via differential IK
        5. Send CDPR actual pose + cable tensions back to Jetson for HUD
        6. Watchdog: auto hold if link drops for > timeout_s
    """

    def __init__(
        self,
        config: Optional[CDPRConfig] = None,
        kinematics: Optional[CDPRKinematics] = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.kinematics = kinematics or CDPRKinematics(config=self.config)

        # UDP socket (shared for RX and TX)
        self.sock: Optional[socket.socket] = None
        self.running: bool = False
        self.lock = threading.Lock()
        self.rx_thread: Optional[threading.Thread] = None

        # --- Received IBVS state ---
        self.last_packet_time: float = 0.0
        self.packet_count: int = 0
        self.last_seq: int = 0
        self.fcc_mode: str = "STANDBY"
        self.fcc_control_type: str = "TWIST"
        self.fcc_estop: bool = False
        self.last_sender_ip: str = self.config.ibvs_fcc_ip

        # 6-DOF Twist from Jetson [vx, vy, vz (m/s), wx, wy, wz (deg/s)]
        self.ibvs_twist = np.zeros(6, dtype=np.float64)

        # Vision tracking status
        self.target_detected: bool = False
        self.confidence: float = 0.0
        self.tracking_error_px: float = 0.0
        self.standoff_z_mm: float = 60.0
        self.docked_flag: bool = False
        self.standoff_in_tol: bool = False
        # Lateral centre-to-centre offset (camera frame, mm): +X right, +Y down
        self.dist_x_mm: float = 0.0
        self.dist_y_mm: float = 0.0
        self.lateral_mm: float = 999.0
        self.hard_stop: bool = False
        self._dock_confirm_count: int = 0
        # Host-side physical hard-stop stall detector (catches mating even when PnP focal bias
        # makes 65 mm hard mate read ~84 mm or when ALIGN_YAW flickers on the FCC)
        self._z_filt_mm: Optional[float] = None
        self._host_fwd_anchor_z_mm: Optional[float] = None
        self._host_stalled_push_m: float = 0.0
        self._host_stall_time_s: float = 0.0
        self._host_yaw_hunt_z_mm: Optional[float] = None
        self._host_yaw_hunt_time_s: float = 0.0
        self._host_yaw_flips: int = 0
        self._host_last_wz_sign: int = 0
        self._host_hard_stop: bool = False
        self._host_hard_stop_z_mm: float = 0.0

        # --- Docking State Machine ---
        self.docking_state: DockingState = DockingState.IDLE
        self.search_start_time: float = 0.0
        self.acquire_start_time: float = 0.0
        self.state_change_time: float = 0.0
        self._target_lost_since: Optional[float] = None
        self._axis_att_entry_lat_mm: Optional[float] = None
        self._axis_att_aborted: bool = False
        self._axis_retry_z_mm: list = []

        # --- Integrated cable length targets and docking poses ---
        self._docking_base_pos = np.zeros(3, dtype=np.float64)
        self._docking_base_ori = np.zeros(3, dtype=np.float64)
        self._target_pos = np.zeros(3, dtype=np.float64)
        self._target_ori = np.zeros(3, dtype=np.float64)
        self._integrated_lengths: Optional[np.ndarray] = None

        # --- 1-DOF Sequential Alignment State ---
        self.guidance_phase: str = "IDLE"
        self.fcc_guidance_phase: str = ""       # Phase reported by the FCC (single guidance authority)
        self.fcc_control_law: str = ""          # Control law reported by the FCC (e.g. "AXIS", "LQG")
        self._in_forward_approach: bool = False

        # Dynamic FCC docking geometry (updated from incoming FCC packets so a re-measured
        # --standoff / --standoff-tol / --lateral-tol on the Jetson is honoured automatically)
        self.standoff_target_mm: float = float(self.config.docked_standoff_distance_m * 1000.0)
        self.standoff_tol_mm: float = float(getattr(self.config, "axis_standoff_tolerance_m", 0.009) * 1000.0)
        self.lateral_tol_mm: float = float(getattr(self.config, "docked_lateral_tolerance_m", 0.007) * 1000.0)

        # Stationary stop-and-monitor docking verification state (3.5 s hold)
        self._dock_verifying: bool = False
        self._dock_verify_elapsed_s: float = 0.0
        self._dock_verify_last_t: Optional[float] = None
        self._dock_verify_anchor_z_mm: Optional[float] = None
        self._dock_verify_dropout_s: float = 0.0

        # --- Tension-aware workspace gate & 1-DOF envelope recovery ---
        self.workspace_limited: bool = False
        self.tension_margin_n: Optional[float] = None
        self._verified_pose: Optional[np.ndarray] = None   # Last evaluated pose that passed wrench check
        self._aruco_anchor_pos = np.zeros(3, dtype=np.float64)
        self._last_seen_z_mm: Optional[float] = None
        self._aruco_lock_pos: Optional[np.ndarray] = None
        self._aruco_lock_z_mm: Optional[float] = None
        self._estimated_mate_x_m: Optional[float] = None   # Live port-depth-compensated mate X coordinate (m)
        self.applied_twist: np.ndarray = np.zeros(6, dtype=np.float64)
        self._recovery_axis: Optional[int] = None          # 0=X, 1=Y, 2=Z during 1-DOF envelope recovery
        self._recovery_dir: float = 0.0
        self._recovery_vel: float = 0.0
        self._handover_ramp: float = 1.0
        self._yaw_clamp_stall_s: float = 0.0               # Saturated ALIGN_YAW deadlock timer (s)
        self._slide_in_vel_mps: float = 0.0                # Slew-limited 1-DOF petal slide-in speed (m/s)

        # --- Winch-lag guard (commanded vs encoder-measured cable length) ---
        self._lag_baseline_m: Optional[np.ndarray] = None  # Per-cable error when TRACKING began (static offsets)
        self._lag_meas_hist: list = []                     # [(t, measured lengths)] over the last 0.3 s
        self.cable_hold: bool = False                      # Reference frozen because a winch stopped following
        self.cable_hold_motor: int = 0                     # 1..8, worst lagging winch (0 = none)
        self.cable_hold_mm: float = 0.0                    # Its lag growth (mm)

        # --- Telemetry TX sequence & handshake echo ---
        self._tx_seq: int = 0
        self.fcc_timestamp_ms: int = 0           # Echoed back so the FCC can measure true RTT

    def init_docking(
        self,
        start_pos: np.ndarray,
        start_ori: np.ndarray,
        current_time: Optional[float] = None,
    ) -> None:
        """
        Initialize docking mode from the robot's current pose.
        Sets up the search baseline coordinates and starts in SEARCHING phase.
        """
        now = current_time if current_time is not None else time.time()
        self._docking_base_pos = np.array(start_pos, dtype=np.float64).copy()
        self._docking_base_ori = np.array(start_ori, dtype=np.float64).copy()
        self._target_pos = self._docking_base_pos.copy()
        self._target_ori = self._docking_base_ori.copy()
        self.search_start_time = now
        self.state_change_time = now
        self._target_lost_since = None
        self._axis_att_entry_lat_mm = None
        self._axis_att_aborted = False
        self._reset_dock_verify()
        if self.is_target_detected(now):
            self.docking_state = DockingState.ACQUIRING
            self.acquire_start_time = now
        else:
            self.docking_state = DockingState.SEARCHING
        self._dock_confirm_count = 0
        self._z_filt_mm = None
        self._host_fwd_anchor_z_mm = None
        self._host_stalled_push_m = 0.0
        self._host_stall_time_s = 0.0
        self._host_yaw_hunt_z_mm = None
        self._host_yaw_hunt_time_s = 0.0
        self._host_yaw_flips = 0
        self._host_last_wz_sign = 0
        self._host_hard_stop = False
        self._host_hard_stop_z_mm = 0.0
        self.applied_twist = np.zeros(6, dtype=np.float64)
        self._recovery_axis = None
        self._recovery_dir = 0.0
        self._recovery_vel = 0.0
        self._handover_ramp = 1.0
        self._yaw_clamp_stall_s = 0.0
        self._slide_in_vel_mps = 0.0
        self._aruco_anchor_pos = self._target_pos.copy()
        self._last_seen_z_mm = None
        self._aruco_lock_pos = None
        self._aruco_lock_z_mm = None
        self._estimated_mate_x_m = None
        self._verified_pose = None
        self.workspace_limited = False
        self._lag_baseline_m = None
        self.cable_hold = False
        self.cable_hold_motor = 0
        self.cable_hold_mm = 0.0

        # Compute initial wrench margin on the tolerance-adjusted pose for diagnostics
        eval_p0, _ = self._effective_workspace_pose(self._target_pos)
        m0 = self._compute_wrench_margin(eval_p0, self._target_ori)
        self.tension_margin_n = m0
        margin_str = f"{m0:+.2f}N" if m0 is not None else "N/A"
        print(
            f"[IBVSBridge] Initialized docking at Pos={np.round(self._docking_base_pos*1000, 1)}mm, "
            f"Att={np.round(np.degrees(self._docking_base_ori), 1)}deg (wrench margin={margin_str})"
        )

    def reset_to_idle(self) -> None:
        """Clear active docking state and set IDLE (never false SEARCHING) when disengaged."""
        with self.lock:
            self.docking_state = DockingState.IDLE
            self.guidance_phase = "IDLE"
            self.applied_twist = np.zeros(6, dtype=np.float64)
            self.workspace_limited = False
            self._dock_confirm_count = 0
            self._target_lost_since = None
            self._axis_att_entry_lat_mm = None
            self._axis_att_aborted = False
            self._reset_dock_verify()
            self._z_filt_mm = None
            self._host_fwd_anchor_z_mm = None
            self._host_stalled_push_m = 0.0
            self._host_stall_time_s = 0.0
            self._host_yaw_hunt_z_mm = None
            self._host_yaw_hunt_time_s = 0.0
            self._host_yaw_flips = 0
            self._host_last_wz_sign = 0
            self._host_hard_stop = False
            self._recovery_axis = None
            self._recovery_vel = 0.0
            self._handover_ramp = 1.0
            self._yaw_clamp_stall_s = 0.0
            self._slide_in_vel_mps = 0.0
            self._last_seen_z_mm = None
            self._aruco_lock_pos = None
            self._aruco_lock_z_mm = None
            self._estimated_mate_x_m = None
            self._verified_pose = None
            self._lag_baseline_m = None
            self.cable_hold = False
            self.cable_hold_motor = 0
            self.cable_hold_mm = 0.0

    def _reset_dock_verify(self) -> None:
        """Clear stationary stop-and-monitor docking verification timers."""
        self._dock_verifying = False
        self._dock_verify_elapsed_s = 0.0
        self._dock_verify_last_t = None
        self._dock_verify_anchor_z_mm = None
        self._dock_verify_dropout_s = 0.0

    def mark_blocked(self, phase_msg: str = "AXIS:BLOCKED") -> None:
        """Latch BLOCKED state (instead of resetting to SEARCHING) when halted by a real obstruction."""
        with self.lock:
            self.docking_state = DockingState.BLOCKED
            self.guidance_phase = phase_msg
            self.applied_twist = np.zeros(6, dtype=np.float64)
            self._reset_dock_verify()

    # ─────────────────────────────────────────────────────────────────────────
    #  Lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def start(self) -> bool:
        """Open UDP socket and start background receiver thread."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("", self.config.ibvs_listen_port))
            self.sock.settimeout(0.2)
            self.running = True

            self.rx_thread = threading.Thread(target=self._rx_worker, daemon=True)
            self.rx_thread.start()

            self.search_start_time = time.time()
            self.state_change_time = time.time()
            self.docking_state = DockingState.IDLE

            print(f"[IBVSBridge] Listening for FCC guidance on UDP :{self.config.ibvs_listen_port}")
            return True
        except Exception as e:
            print(f"[IBVSBridge] Socket init error: {e}")
            return False

    def stop(self):
        """Stop receiver thread and close socket."""
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
        if self.rx_thread and self.rx_thread.is_alive():
            self.rx_thread.join(timeout=1.0)
        print("[IBVSBridge] Stopped.")

    # ─────────────────────────────────────────────────────────────────────────
    #  UDP Receiver (Background Thread)
    # ─────────────────────────────────────────────────────────────────────────

    def _rx_worker(self):
        """Continuous UDP listener matching CDPRVisionBridge JSON protocol."""
        while self.running and self.sock:
            try:
                data, addr = self.sock.recvfrom(4096)
                packet = json.loads(data.decode("utf-8"))
                now = time.time()

                with self.lock:
                    self.last_packet_time = now
                    self.packet_count += 1
                    self.last_seq = packet.get("seq", 0)
                    self.fcc_timestamp_ms = int(packet.get("timestamp_ms", 0))
                    self.fcc_mode = packet.get("mode", "STANDBY")
                    self.fcc_control_type = packet.get("control_type", "TWIST")
                    self.fcc_estop = packet.get("estop", False)

                    if addr and len(addr) > 0:
                        self.last_sender_ip = addr[0]

                    # Extract Twist [vx, vy, vz (m/s), wx, wy, wz (deg/s)]
                    t_dict = packet.get("twist", {})
                    self.ibvs_twist[0] = t_dict.get("vx_mps", 0.0)
                    self.ibvs_twist[1] = t_dict.get("vy_mps", 0.0)
                    self.ibvs_twist[2] = t_dict.get("vz_mps", 0.0)
                    self.ibvs_twist[3] = t_dict.get("wx_degps", 0.0)
                    self.ibvs_twist[4] = t_dict.get("wy_degps", 0.0)
                    self.ibvs_twist[5] = t_dict.get("wz_degps", 0.0)

                    # Extract Vision Status
                    v_dict = packet.get("vision_status", {})
                    self.target_detected = v_dict.get("target_detected", False)
                    self.confidence = v_dict.get("confidence", 0.0)
                    self.tracking_error_px = v_dict.get("tracking_error_px", 0.0)
                    self.standoff_z_mm = v_dict.get("standoff_z_mm", self.standoff_z_mm)
                    self.docked_flag = v_dict.get("docked", False)
                    self.hard_stop = bool(v_dict.get("hard_stop", False))
                    self.standoff_in_tol = v_dict.get("standoff_in_tolerance", False)
                    self.fcc_guidance_phase = str(v_dict.get("guidance_phase", ""))
                    if "control_law" in v_dict:
                        self.fcc_control_law = str(v_dict.get("control_law", "")).upper()
                    # Follow FCC's configured mate standoff and tolerances so a re-measured
                    # --standoff / --standoff-tol / --lateral-tol on the Jetson is honoured.
                    if "standoff_target_mm" in v_dict:
                        v_st = float(v_dict["standoff_target_mm"])
                        if math.isfinite(v_st) and 25.0 <= v_st <= 200.0:
                            self.standoff_target_mm = v_st
                    cfg_st_tol_mm = (
                        float(getattr(self.config, "axis_standoff_tolerance_m", 0.009) * 1000.0)
                        if self._is_axis_controller(self.fcc_guidance_phase)
                        else float(self.config.docked_standoff_tolerance_m * 1000.0)
                    )
                    min_lat_tol_mm = float(getattr(self.config, "docked_lateral_tolerance_m", 0.007) * 1000.0)
                    if "standoff_tol_mm" in v_dict:
                        v_tol = float(v_dict["standoff_tol_mm"])
                        if math.isfinite(v_tol) and 1.0 <= v_tol <= 40.0:
                            # Strictly cap by host config tolerance (+/- 5.0 mm = [68, 78] mm) so an
                            # un-restarted Jetson packet never widens the docking tolerance window.
                            self.standoff_tol_mm = min(v_tol, cfg_st_tol_mm)
                    else:
                        self.standoff_tol_mm = cfg_st_tol_mm
                    if "lateral_tol_mm" in v_dict:
                        v_lat = float(v_dict["lateral_tol_mm"])
                        if math.isfinite(v_lat) and 1.0 <= v_lat <= 25.0:
                            self.lateral_tol_mm = max(v_lat, min_lat_tol_mm)
                    else:
                        self.lateral_tol_mm = max(self.lateral_tol_mm, min_lat_tol_mm)
                    if self.target_detected and ("dist_x_mm" in v_dict or "dist_y_mm" in v_dict):
                        self.dist_x_mm = float(v_dict.get("dist_x_mm", 0.0))
                        self.dist_y_mm = float(v_dict.get("dist_y_mm", 0.0))
                        self.lateral_mm = math.hypot(self.dist_x_mm, self.dist_y_mm)
                        if 30.0 <= float(self.standoff_z_mm) <= 250.0:
                            self._last_seen_z_mm = float(self.standoff_z_mm)
                            self._aruco_anchor_pos = self._target_pos.copy()
                            if self._aruco_lock_z_mm is None:
                                self._aruco_lock_z_mm = float(self.standoff_z_mm)
                                self._aruco_lock_pos = self._target_pos.copy()
                    else:
                        # No metric lateral info -> treat as NOT aligned
                        self.lateral_mm = 999.0

            except socket.timeout:
                continue
            except Exception:
                continue

    # ─────────────────────────────────────────────────────────────────────────
    #  Watchdog & Health
    # ─────────────────────────────────────────────────────────────────────────

    def is_link_healthy(self, current_time: Optional[float] = None) -> bool:
        """True if valid FCC packets received within watchdog timeout."""
        now = current_time if current_time is not None else time.time()
        return (now - self.last_packet_time) < self.config.ibvs_watchdog_timeout_s

    def is_target_detected(self, current_time: Optional[float] = None) -> bool:
        """True if Jetson reports target in FOV and link is healthy."""
        with self.lock:
            return self.target_detected and self.is_link_healthy(current_time)

    def is_fcc_estop(self) -> bool:
        """True if FCC signals emergency stop."""
        with self.lock:
            return self.fcc_estop

    _AXIS_PHASE_KEYS = frozenset({
        "APPROACH", "ALIGN_LATERAL", "FUNNEL",
        "BACK_OFF_RETRY", "BACK_OFF_PETALS",
        "CONTACT", "VERIFYING_DOCK", "BLOCKED", "STANDOFF_FLOOR",
        "HOST_LIMIT", "HOST_WINCH_HOLD",
    })

    def _is_axis_controller(self, fcc_phase: Optional[str] = None) -> bool:
        """True when the Jetson FCC is running the decoupled per-axis controller (AXIS)."""
        if self.fcc_control_law == "AXIS":
            return True
        phase_key = ((fcc_phase if fcc_phase is not None else self.fcc_guidance_phase) or "").split(" ")[0].upper()
        return phase_key in self._AXIS_PHASE_KEYS

    # ─────────────────────────────────────────────────────────────────────────
    #  State Machine Update
    # ─────────────────────────────────────────────────────────────────────────

    def update_state(self, current_time: float) -> DockingState:
        """
        Advance the docking state machine based on current vision status.
        Called once per 50 Hz control cycle.

        State Transitions:
            SEARCHING → ACQUIRING   : target_detected becomes True
            ACQUIRING → TRACKING    : target stable for acquire_stabilize_s
            ACQUIRING → SEARCHING   : target lost during stabilization
            TRACKING  → DOCKED      : IBVS reports docking achieved
            TRACKING  → SEARCHING   : target lost or link down
            DOCKED    → TRACKING    : target still present but docked_flag cleared
            DOCKED    → SEARCHING   : target lost
        """
        detected = self.is_target_detected(current_time)
        link_ok = self.is_link_healthy(current_time)
        grace_s = float(getattr(self.config, "ibvs_target_lost_grace_s", 0.35))
        if detected and link_ok:
            self._target_lost_since = None
        elif self._target_lost_since is None:
            self._target_lost_since = current_time
        lost_confirmed = (not link_ok) or (
            not detected and self._target_lost_since is not None and (current_time - self._target_lost_since) >= grace_s
        )

        if self.docking_state in (DockingState.IDLE, DockingState.BLOCKED):
            return self.docking_state

        if self.docking_state == DockingState.SEARCHING:
            if detected and link_ok:
                self.docking_state = DockingState.ACQUIRING
                self.acquire_start_time = current_time
                self.state_change_time = current_time
                print("[IBVSBridge] Target DETECTED -> ACQUIRING (stabilizing...)")

        elif self.docking_state == DockingState.ACQUIRING:
            if lost_confirmed:
                self.docking_state = DockingState.SEARCHING
                self._docking_base_pos = self._target_pos.copy()
                self._docking_base_ori = self._target_ori.copy()
                self.search_start_time = current_time
                self.state_change_time = current_time
                print("[IBVSBridge] Target LOST during acquisition -> SEARCHING")
            elif detected and (current_time - self.acquire_start_time) >= self.config.ibvs_acquire_stabilize_s:
                self.docking_state = DockingState.TRACKING
                self.state_change_time = current_time
                print("[IBVSBridge] Acquisition stable -> TRACKING (IBVS active)")

        elif self.docking_state == DockingState.TRACKING:
            verify_hold_s = float(getattr(self.config, "ibvs_dock_verify_hold_s", 3.5))
            if lost_confirmed:
                with self.lock:
                    if self._dock_verifying:
                        print(f"[IBVSBridge] Target lost during dock verification ({self._dock_verify_elapsed_s:.2f}s) -> Aborting")
                    self._reset_dock_verify()
                self.docking_state = DockingState.SEARCHING
                self._docking_base_pos = self._target_pos.copy()
                self._docking_base_ori = self._target_ori.copy()
                self.search_start_time = current_time
                self.state_change_time = current_time
                print("[IBVSBridge] Target NOT in FOV -> SEARCHING (holding stationary, zero twist)")
            elif not detected:
                # Brief camera-frame dropout within grace_s: remain in TRACKING with zero twist.
                # If currently in stationary dock verification, allow < 0.20 s single-frame glitch
                # (timer paused), otherwise abort verification so stale poses never confirm DOCKED.
                with self.lock:
                    if self._dock_verifying:
                        dt_v = (
                            0.0 if self._dock_verify_last_t is None
                            else max(0.0, min(0.1, current_time - self._dock_verify_last_t))
                        )
                        self._dock_verify_last_t = current_time
                        self._dock_verify_dropout_s += dt_v
                        if self._dock_verify_dropout_s >= 0.20:
                            print(
                                f"[IBVSBridge] Dock verification aborted (camera dropout {self._dock_verify_dropout_s:.2f}s) "
                                "-> Resuming tracking"
                            )
                            self._reset_dock_verify()
                            self._host_hard_stop = False
            else:
                # Stationary Stop-and-Monitor Docking Verification (3.5 s continuous hold):
                #   1. Never confirm DOCKED on BACK_OFF_RETRY / BACK_OFF_PETALS / BLOCKED or outside
                #      [min_standoff, max_standoff] (prevents false dock at Z = 88 mm with a 12 mm gap).
                #   2. When valid mate measurements + contact/settle are first hit, STOP all motion
                #      immediately (twist = 0) and monitor live Z & lateral offset for verify_hold_s (3.5 s).
                #   3. If Z drifts outside band, springs back > 2.5 mm when velocity stops, or lateral
                #      alignment exceeds tolerance, abort verification and resume closed-loop approach.
                is_docked = False
                with self.lock:
                    target_z_mm = self.standoff_target_mm
                    tol_z_mm = self.standoff_tol_mm
                    max_standoff = target_z_mm + tol_z_mm
                    min_standoff = target_z_mm - tol_z_mm
                    lat_tol_mm = self.lateral_tol_mm
                    is_axis = self._is_axis_controller(self.fcc_guidance_phase)
                    fcc_ph_key = (self.fcc_guidance_phase or "").split(" ")[0].upper()
                    not_backing_off = fcc_ph_key not in ("BACK_OFF_RETRY", "BACK_OFF_PETALS", "BLOCKED")
                    depth_ok = min_standoff <= self.standoff_z_mm <= max_standoff
                    lateral_ok = self.lateral_mm <= lat_tol_mm
                    err_ok = 0.0 <= self.tracking_error_px <= 350.0

                    if is_axis:
                        advance_complete = not_backing_off and (
                            self.docked_flag
                            or self.hard_stop
                            or self._host_hard_stop
                            or fcc_ph_key in ("CONTACT", "VERIFYING_DOCK", "DOCKED_HOLD")
                        )
                    else:
                        advance_complete = not_backing_off and (
                            self.docked_flag
                            or self.hard_stop
                            or self._host_hard_stop
                            or fcc_ph_key in ("VERIFYING_DOCK", "DOCKED_HOLD")
                            or (self.standoff_z_mm <= target_z_mm + 0.5)
                        )

                    if not self._dock_verifying:
                        candidate = (
                            self.target_detected
                            and depth_ok
                            and lateral_ok
                            and err_ok
                            and advance_complete
                        )
                        if candidate:
                            self._dock_confirm_count += 1
                        else:
                            self._dock_confirm_count = 0
                        # Require 3 stable cycles (~60 ms) to enter the 3.5 s stationary verification hold
                        if self._dock_confirm_count >= 3:
                            self._dock_verifying = True
                            self._dock_verify_elapsed_s = 0.0
                            self._dock_verify_last_t = current_time
                            self._dock_verify_anchor_z_mm = float(self.standoff_z_mm)
                            self._dock_verify_dropout_s = 0.0
                            self._dock_confirm_count = 0
                            if verify_hold_s <= 0.05:
                                is_docked = True
                                self._reset_dock_verify()
                            else:
                                print(
                                    f"[IBVSBridge] Dock measurement hit (Z={self.standoff_z_mm:.1f}mm in "
                                    f"[{min_standoff:.0f}, {max_standoff:.0f}]mm, lat={self.lateral_mm:.1f}mm) "
                                    f"-> Stopping & monitoring stationary for {verify_hold_s:.1f}s..."
                                )
                    else:
                        dt_v = (
                            0.0 if self._dock_verify_last_t is None
                            else max(0.0, min(0.1, current_time - self._dock_verify_last_t))
                        )
                        self._dock_verify_last_t = current_time
                        self._dock_verify_dropout_s = 0.0
                        if self._dock_verify_anchor_z_mm is None or float(self.standoff_z_mm) < self._dock_verify_anchor_z_mm:
                            self._dock_verify_anchor_z_mm = float(self.standoff_z_mm)
                        springback_mm = float(self.standoff_z_mm) - float(self._dock_verify_anchor_z_mm)
                        z_mon_ok = (min_standoff - 1.5) <= self.standoff_z_mm <= (max_standoff + 1.0)
                        no_springback = springback_mm <= 2.5
                        lat_mon_ok = self.lateral_mm <= (lat_tol_mm + 0.5)
                        still_ok = (
                            self.target_detected
                            and z_mon_ok
                            and no_springback
                            and lat_mon_ok
                            and err_ok
                            and not_backing_off
                        )
                        if not still_ok:
                            print(
                                f"[IBVSBridge] Dock verification aborted at {self._dock_verify_elapsed_s:.2f}s/"
                                f"{verify_hold_s:.1f}s (Z={self.standoff_z_mm:.1f}mm, "
                                f"springback={springback_mm:+.1f}mm, lat={self.lateral_mm:.1f}mm, "
                                f"fcc={fcc_ph_key or 'NONE'}) -> Resuming approach"
                            )
                            self._reset_dock_verify()
                            self._host_hard_stop = False
                            self._host_fwd_anchor_z_mm = None
                            self._host_stalled_push_m = 0.0
                            self._host_stall_time_s = 0.0
                        else:
                            self._dock_verify_elapsed_s += dt_v
                            if self._dock_verify_elapsed_s >= verify_hold_s:
                                if depth_ok and lateral_ok:
                                    is_docked = True
                                    self._reset_dock_verify()
                                else:
                                    print(
                                        f"[IBVSBridge] Dock verification finished in guard margin "
                                        f"(Z={self.standoff_z_mm:.1f}mm, lat={self.lateral_mm:.1f}mm) -> Re-centering"
                                    )
                                    self._reset_dock_verify()
                                    self._host_hard_stop = False
                                    self._host_fwd_anchor_z_mm = None
                                    self._host_stalled_push_m = 0.0
                                    self._host_stall_time_s = 0.0

                if is_docked:
                    self.docking_state = DockingState.DOCKED
                    self.state_change_time = current_time
                    print("\n" + "=" * 60)
                    print(f"  >>> [IBVSBridge] DOCKING ACHIEVED (Verified stationary for {verify_hold_s:.1f} s)! <<<")
                    print(f"  Standoff: {self.standoff_z_mm:.1f} mm | Lateral: {self.lateral_mm:.1f} mm "
                          f"(dx={self.dist_x_mm:+.1f}, dy={self.dist_y_mm:+.1f}) | Tracking Err: {self.tracking_error_px:.1f} px")
                    print("  Triggering audible 'Docked! Docked! Docked!' voice announcement...")
                    print("  Halting all motor movement (Holding docked setpoint).")
                    print("=" * 60 + "\n")
                    play_docked_sound()

        elif self.docking_state == DockingState.DOCKED:
            # Firmly latch DOCKED state: once docked is achieved, NEVER regress
            # into SEARCHING scan patterns or drive winches/motors!
            pass

        return self.docking_state

    # ─────────────────────────────────────────────────────────────────────────
    #  Search Pattern Generator
    # ─────────────────────────────────────────────────────────────────────────

    def get_search_pose_offset(self, current_time: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Target search policy: End-effector does NOT spin or oscillate.
        Assumes target will be in FOV; holds stationary pose with zero velocity.
        """
        pose_offset = np.zeros(6, dtype=np.float64)
        twist = np.zeros(6, dtype=np.float64)
        return pose_offset, twist

    def compute_search_twist(self, current_time: float) -> np.ndarray:
        """Target search twist: strictly zero velocity (no spinning/oscillation)."""
        return np.zeros(6, dtype=np.float64)

    # ─────────────────────────────────────────────────────────────────────────
    #  Effective Twist (Search OR IBVS)
    # ─────────────────────────────────────────────────────────────────────────

    def get_effective_twist(self, current_time: float) -> np.ndarray:
        """
        Get the current effective twist command based on docking state.

        SEARCHING  → search scan pattern twist (slow rotation only)
        ACQUIRING  → zero twist (hold pose while stabilizing)
        TRACKING   → IBVS twist from Jetson (clamped to safety limits)
        DOCKED     → zero twist (hold docked position)
        """
        if self.docking_state == DockingState.SEARCHING:
            return np.zeros(6, dtype=np.float64)

        elif self.docking_state == DockingState.ACQUIRING:
            return np.zeros(6, dtype=np.float64)

        elif self.docking_state == DockingState.TRACKING:
            verify_hold_s = float(getattr(self.config, "ibvs_dock_verify_hold_s", 3.5))
            with self.lock:
                twist = self.ibvs_twist.copy()
                dx = self.dist_x_mm
                dy = self.dist_y_mm
                dz = self.standoff_z_mm
                lat_mm = self.lateral_mm
                detected = self.target_detected
                fcc_phase = self.fcc_guidance_phase
                age_s = current_time - self.last_packet_time
                verifying_now = self._dock_verifying
                verify_elapsed = self._dock_verify_elapsed_s

            # Stationary 3.5 s dock verification hold: command strictly zero velocity while monitoring!
            if verifying_now:
                self.guidance_phase = (
                    f"VERIFYING_DOCK ({verify_elapsed:.1f}/{verify_hold_s:.1f}s, "
                    f"Z={dz:.1f}mm, lat={lat_mm:.1f}mm)"
                )
                return np.zeros(6, dtype=np.float64)

            # Stale command or momentary target dropout within grace window: hold zero velocity
            if not detected or age_s > getattr(self.config, "ibvs_cmd_stale_s", 0.15):
                self.guidance_phase = "TARGET_DROPOUT_HOLD" if not detected else "STALE_CMD_HOLD"
                return np.zeros(6, dtype=np.float64)

            # Simultaneous 6-DOF tracking by default (or 1-DOF if explicitly enabled and FCC is in a 1-DOF phase)
            phase_key_now = (fcc_phase or "").split(" ")[0].upper()
            is_axis = self._is_axis_controller(fcc_phase)
            use_1dof = (
                getattr(self.config, "ibvs_sequential_1dof", False)
                and not is_axis
                and not phase_key_now.startswith("COUPLED")
                and not phase_key_now.startswith("ALL_DOF")
            )
            if is_axis and detected and lat_mm < 900.0:
                if phase_key_now in ("DOCKED_HOLD", "HOLD_POSE", "TARGET_NOT_IN_FOV"):
                    twist = np.zeros(6, dtype=np.float64)
                    self.guidance_phase = phase_key_now
                else:
                    # AXIS creeps past standoff_target_mm down to standoff_target_mm - standoff_tol_mm
                    # until physical contact is confirmed; stop pushing +X immediately once contact
                    # (hard_stop, _host_hard_stop, or docked_flag) is reached so cable springs do not
                    # wind up +8 mm and deflect the EE off-centre.
                    z_floor_mm = max(25.0, self.standoff_target_mm - self.standoff_tol_mm - 1.0)
                    if twist[0] > 0.0 and (
                        dz <= z_floor_mm
                        or self.hard_stop
                        or self._host_hard_stop
                        or self.docked_flag
                    ):
                        twist[0] = 0.0
                    self.guidance_phase = f"AXIS:{fcc_phase or 'TRACKING'} (Z={dz:.1f}mm, lat={lat_mm:.1f}mm)"
            elif use_1dof and detected and lat_mm < 900.0:
                twist, phase = self._apply_1dof_filter(twist, dx, dy, dz, lat_mm, fcc_phase)
                self.guidance_phase = phase
            elif detected and lat_mm < 900.0:
                if phase_key_now in ("DOCKED_HOLD", "HOLD_POSE", "TARGET_NOT_IN_FOV"):
                    twist = np.zeros(6, dtype=np.float64)
                    self.guidance_phase = phase_key_now
                else:
                    lat_hold = max(getattr(self.config, "docked_lateral_hold_m", 0.008) * 1000.0, self.lateral_tol_mm)
                    target_z = self.standoff_target_mm
                    petal_mm = getattr(self.config, "petal_engagement_distance_m", 0.103) * 1000.0
                    if twist[0] > 0.0 and (
                        dz <= target_z
                        or self.hard_stop
                        or self._host_hard_stop
                        or (dz <= petal_mm and lat_mm > lat_hold + 2.0)
                    ):
                        twist[0] = 0.0
                    self.guidance_phase = f"COUPLED_6DOF (Z={dz:.1f}mm, lat={lat_mm:.1f}mm)"
            else:
                self.guidance_phase = "ALL_DOF_TRACKING"

            # Safety clamping — enforce CDPR-safe velocity limits
            lin_speed = np.linalg.norm(twist[:3])
            if lin_speed > self.config.ibvs_max_linear_vel_mps:
                twist[:3] *= self.config.ibvs_max_linear_vel_mps / lin_speed

            ang_speed = np.linalg.norm(twist[3:])
            max_ang_dps = self.config.ibvs_max_angular_vel_degps
            if ang_speed > max_ang_dps:
                twist[3:] *= max_ang_dps / ang_speed

            return twist

        elif self.docking_state == DockingState.DOCKED:
            self.guidance_phase = "DOCKED_HOLD"
            return np.zeros(6, dtype=np.float64)

        return np.zeros(6, dtype=np.float64)

    def _apply_1dof_filter(self,
                           raw_twist: np.ndarray,
                           dx: float,
                           dy: float,
                           dz: float,
                           lat_mm: float,
                           fcc_phase: Optional[str] = None) -> Tuple[np.ndarray, str]:
        """
        Enforce the strict 1-DOF-at-a-time invariant WITHOUT a second guidance state machine.

        The FCC is the single guidance authority (sideways -> vertical -> yaw -> forward) and
        already sends at most one non-zero axis. The previous host-side re-implementation used
        different rules (|dx| >= |dy| priority, the host's own integrated yaw, an ALIGN_FINE
        phase) and regularly selected a DIFFERENT axis than the FCC, zeroing the only axis the
        FCC was commanding, e.g. dx = 6, dy = 7 mm: FCC -> sideways (vy only), host -> vertical
        (vz only) -> zero motion forever. Now the host keeps the single dominant axis (which is
        always the FCC's active or ramping-down axis) and applies only the forward safety gates.
        """
        lat_hold = max(getattr(self.config, "docked_lateral_hold_m", 0.008) * 1000.0, self.lateral_tol_mm)
        target_z = self.standoff_target_mm
        phase_key = (fcc_phase or "").split(" ")[0].upper()

        filtered = np.zeros(6, dtype=np.float64)
        if phase_key in ("DOCKED_HOLD", "HOLD_POSE", "TARGET_NOT_IN_FOV"):
            return filtered, phase_key

        scale = np.array([self.config.ibvs_max_linear_vel_mps] * 3
                         + [self.config.ibvs_max_angular_vel_degps] * 3, dtype=np.float64)
        norm = np.abs(np.asarray(raw_twist, dtype=np.float64)) / scale
        axis = int(np.argmax(norm))
        if norm[axis] > 0.0:
            filtered[axis] = raw_twist[axis]

        # Forward safety gates (Body +X): never push past the mated hard stop, and never
        # advance with a lateral offset large enough to jam the petals.
        if filtered[0] > 0.0 and (
            dz <= target_z
            or self.hard_stop
            or self._host_hard_stop
            or lat_mm > lat_hold + 2.0
        ):
            filtered[0] = 0.0

        names = ["FORWARD_DOCK", "ALIGN_SIDEWAYS", "ALIGN_VERTICAL", "ALIGN_ROLL", "ALIGN_PITCH", "ALIGN_YAW"]
        if phase_key:
            phase = f"{phase_key} (host axis={names[axis] if norm[axis] > 0.0 else 'NONE'}, Z={dz:.1f}mm, lat={lat_mm:.1f}mm)"
        else:
            phase = f"{names[axis] if norm[axis] > 0.0 else 'HOLD'} (Z={dz:.1f}mm, lat={lat_mm:.1f}mm)"
        return filtered, phase

    def filter_twist_1dof(self,
                          raw_twist: np.ndarray,
                          dist_x_mm: float,
                          dist_y_mm: float,
                          dist_z_mm: float,
                          current_yaw_deg: float = 0.0,
                          guidance_phase: Optional[str] = None) -> Tuple[np.ndarray, str]:
        """
        Public method to apply safety gating to a raw twist vector.
        When guidance_phase is COUPLED_6DOF (or ibvs_sequential_1dof is False and no 1-DOF phase
        name is passed), preserves the full 6-DOF vector [vx, vy, vz, wx, wy, wz] simultaneously
        while enforcing the forward hard-stop / petal safety gate.
        """
        lat_mm = float(math.hypot(dist_x_mm, dist_y_mm))
        phase_key = (guidance_phase or "").split(" ")[0].upper()
        is_axis = self._is_axis_controller(guidance_phase)
        seq_phases = {
            "FORWARD_DOCK", "ALIGN_SIDEWAYS", "ALIGN_VERTICAL",
            "ALIGN_ROLL", "ALIGN_PITCH", "ALIGN_YAW", "BACK_OFF", "BACK_OFF_UNJAM",
        }
        if is_axis:
            filtered = np.asarray(raw_twist, dtype=np.float64).copy()
            if phase_key in ("DOCKED_HOLD", "HOLD_POSE", "TARGET_NOT_IN_FOV"):
                return np.zeros(6, dtype=np.float64), phase_key
            z_floor_mm = max(25.0, self.standoff_target_mm - self.standoff_tol_mm - 1.0)
            if filtered[0] > 0.0 and (dist_z_mm <= z_floor_mm or self.hard_stop or self.docked_flag):
                filtered[0] = 0.0
            return filtered, f"AXIS:{guidance_phase or 'TRACKING'} (Z={dist_z_mm:.1f}mm, lat={lat_mm:.1f}mm)"
        if phase_key.startswith("COUPLED") or (
            not getattr(self.config, "ibvs_sequential_1dof", False)
            and phase_key not in seq_phases
        ):
            filtered = np.asarray(raw_twist, dtype=np.float64).copy()
            if phase_key in ("DOCKED_HOLD", "HOLD_POSE", "TARGET_NOT_IN_FOV"):
                return np.zeros(6, dtype=np.float64), phase_key
            lat_hold = max(getattr(self.config, "docked_lateral_hold_m", 0.008) * 1000.0, self.lateral_tol_mm)
            target_z = self.standoff_target_mm
            petal_mm = getattr(self.config, "petal_engagement_distance_m", 0.103) * 1000.0
            if filtered[0] > 0.0 and (
                dist_z_mm <= target_z
                or self.hard_stop
                or self._host_hard_stop
                or (dist_z_mm <= petal_mm and lat_mm > lat_hold + 2.0)
            ):
                filtered[0] = 0.0
            return filtered, f"COUPLED_6DOF (Z={dist_z_mm:.1f}mm, lat={lat_mm:.1f}mm)"
        return self._apply_1dof_filter(raw_twist, dist_x_mm, dist_y_mm, dist_z_mm, lat_mm,
                                       guidance_phase)

    # ─────────────────────────────────────────────────────────────────────────
    #  Integrated Docking Step (Search + Visual Servoing + Kinematics)
    # ─────────────────────────────────────────────────────────────────────────

    def compute_docking_step(
        self,
        current_pos: np.ndarray,
        current_ori: np.ndarray,
        dt: float,
        current_time: float,
        commanded_lengths: Optional[np.ndarray] = None,
        measured_lengths: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, DockingState]:
        """
        commanded_lengths / measured_lengths (m, optional): the cable lengths last sent to the MCU
        and the encoder-measured lengths. When given, TRACKING freezes the reference while any
        winch stops following (see _update_cable_lag_guard).

        Compute the integrated 50 Hz docking step:
        1. Advance docking state machine (SEARCHING → ACQUIRING → TRACKING → DOCKED).
        2. In SEARCHING: generate smooth sinusoidal scan pattern looking around.
        3. In ACQUIRING: immediately halt rotation and hold steady for 0.5s.
        4. In TRACKING: integrate IBVS twist from Jetson into target pose.
        5. In DOCKED: hold docked target pose.
        6. Compute exact geometric cable lengths and desired LQR reference state.

        Returns:
            (x_desired_12, target_lengths_8, effective_twist_6, docking_state)
        """
        # 1. Advance state machine
        state = self.update_state(current_time)
        if state != DockingState.TRACKING:
            self._lag_baseline_m = None
            self.cable_hold = False

        # 2. Handle state-dependent pose trajectory and twist
        if state == DockingState.SEARCHING:
            twist = np.zeros(6, dtype=np.float64)
            self._target_pos = self._docking_base_pos.copy()
            self._target_ori = self._docking_base_ori.copy()
            self.workspace_limited = False
            self._recovery_axis = None
            self._recovery_vel = 0.0
            self._handover_ramp = 1.0
            self._yaw_clamp_stall_s = 0.0
            self._slide_in_vel_mps = 0.0

        elif state == DockingState.ACQUIRING:
            # Freeze target pose where target was detected — look around stops!
            twist = np.zeros(6, dtype=np.float64)
            self.workspace_limited = False
            self._recovery_axis = None
            self._recovery_vel = 0.0
            self._handover_ramp = 1.0
            self._yaw_clamp_stall_s = 0.0
            self._slide_in_vel_mps = 0.0

        elif state == DockingState.TRACKING and self._dock_verifying:
            # Hold completely stationary (zero velocity, frozen target_pos / target_ori) while
            # monitoring the docking measurements over ibvs_dock_verify_hold_s (3.5 s).
            with self.lock:
                verify_el_step = self._dock_verify_elapsed_s
                dz_ver = float(self.standoff_z_mm)
                lat_ver = float(self.lateral_mm)
            verify_hold_s = float(getattr(self.config, "ibvs_dock_verify_hold_s", 3.5))
            twist = np.zeros(6, dtype=np.float64)
            self.workspace_limited = False
            self._recovery_axis = None
            self._recovery_vel = 0.0
            self._yaw_clamp_stall_s = 0.0
            self._slide_in_vel_mps = 0.0
            self.guidance_phase = (
                f"VERIFYING_DOCK ({verify_el_step:.1f}/{verify_hold_s:.1f}s, "
                f"Z={dz_ver:.1f}mm, lat={lat_ver:.1f}mm)"
            )

        elif state == DockingState.TRACKING:
            # Active IBVS closed-loop visual servoing
            fcc_twist = self.get_effective_twist(current_time)
            # Winch-stall guard: while a winch is behind its command and not turning, block any
            # FORWARD advance (lateral / attitude moves still run). In COUPLED_6DOF / AXIS mode,
            # proportional winch pacing (below) already paces mid-range 3D moves smoothly, so only
            # apply the hard vx=0 hold in 1-DOF mode or inside the terminal contact band.
            with self.lock:
                mate_hi_mm = max(90.0, self.standoff_target_mm + self.standoff_tol_mm + 2.0)
                lat_gate_mm = max(5.0, self.lateral_tol_mm + 2.0)
                is_axis_now = self._is_axis_controller(self.fcc_guidance_phase)
                z_cur_mm = float(self.standoff_z_mm)
                lat_cur_mm = float(self.lateral_mm)
            is_coupled_mode = is_axis_now or (not getattr(self.config, "ibvs_sequential_1dof", False))
            in_contact_zone = (z_cur_mm <= mate_hi_mm) and (lat_cur_mm <= lat_gate_mm)
            fwd_active = (
                (float(fcc_twist[0]) > 1e-6)
                and (float(np.linalg.norm(fcc_twist[1:3])) < 0.004)
                and (float(np.linalg.norm(fcc_twist[3:])) < 0.8)
                and (self._recovery_axis is None)
                and ((not is_coupled_mode) or in_contact_zone)
            )
            if self._update_cable_lag_guard(
                commanded_lengths, measured_lengths, current_time, forward_active=fwd_active
            ):
                if fcc_twist[0] > 0.0 and ((not is_coupled_mode) or in_contact_zone):
                    fcc_twist[0] = 0.0
                    self.guidance_phase = (f"WINCH_STALL_HOLD (M{self.cable_hold_motor} "
                                           f"{self.cable_hold_mm:+.1f}mm) {self.guidance_phase}")
                # Also pace lateral/vertical integration while winches catch up so refZ never
                # integrates +5 mm ahead of the lagging spools and lifts the EE above the port.
                fcc_twist[1:3] *= 0.40
            prev_pos = self._target_pos.copy()
            prev_ori = self._target_ori.copy()
            req_margin = getattr(self.config, "ibvs_tension_margin_n", 1.0)

            # Safety rescue for un-updated FCC scripts that latch ALIGN_YAW at the +/-3.5 deg
            # yaw limit and send 0 twist (or saturated wz) while already aligned within the
            # 80/90 mm, 45-deg guiding-petal slide-in tolerance (<= 3.5 mm): after 0.25 s of
            # yaw-clamp deadlock, smoothly slide straight in along +X (strictly 1-DOF).
            with self.lock:
                det_now = self.target_detected
                dz_now = float(self.standoff_z_mm)
                dx_now = float(self.dist_x_mm)
                dy_now = float(self.dist_y_mm)
                lat_now = float(self.lateral_mm)
                fcc_ph = str(self.fcc_guidance_phase)
                hs_now = bool(self.hard_stop or self._host_hard_stop)
            phase_key = (fcc_ph or "").split(" ")[0].upper()
            max_yaw_deg = getattr(self.config, "max_yaw_deg", 10.0)
            max_tilt_deg = getattr(self.config, "max_tilt_deg", 10.0)
            curr_yaw_deg = math.degrees(float(prev_ori[2]))
            curr_pitch_deg = math.degrees(float(prev_ori[1]))
            curr_roll_deg = math.degrees(float(prev_ori[0]))
            slide_tol_mm = getattr(self.config, "ibvs_slide_in_tol_m", 0.0035) * 1000.0
            target_z_mm = self.standoff_target_mm

            att_clamp_blocked = False
            if not is_axis_now and phase_key == "ALIGN_YAW":
                att_clamp_blocked = (
                    bool(np.all(np.abs(fcc_twist) < 1e-6))
                    or (
                        abs(float(fcc_twist[5])) > 0.0
                        and abs(curr_yaw_deg) >= max_yaw_deg - 0.08
                        and curr_yaw_deg * float(fcc_twist[5]) > 0.0
                    )
                )
            elif not is_axis_now and phase_key == "ALIGN_PITCH":
                att_clamp_blocked = (
                    bool(np.all(np.abs(fcc_twist) < 1e-6))
                    or (
                        abs(float(fcc_twist[4])) > 0.0
                        and abs(curr_pitch_deg) >= max_tilt_deg - 0.08
                        and curr_pitch_deg * float(fcc_twist[4]) > 0.0
                    )
                )
            elif not is_axis_now and phase_key == "ALIGN_ROLL":
                att_clamp_blocked = (
                    bool(np.all(np.abs(fcc_twist) < 1e-6))
                    or (
                        abs(float(fcc_twist[3])) > 0.0
                        and abs(curr_roll_deg) >= max_tilt_deg - 0.08
                        and curr_roll_deg * float(fcc_twist[3]) > 0.0
                    )
                )

            if att_clamp_blocked and det_now and (dz_now > target_z_mm) and (lat_now <= slide_tol_mm) and not hs_now:
                self._yaw_clamp_stall_s += dt
                if self._yaw_clamp_stall_s >= 0.25:
                    v_lim = self._host_slide_in_speed_mps(dz_now)
                    dv = float(np.clip(v_lim - self._slide_in_vel_mps, -0.08 * dt, 0.08 * dt))
                    self._slide_in_vel_mps = max(0.0, self._slide_in_vel_mps + dv)
                    fcc_twist = np.array([self._slide_in_vel_mps, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    self.guidance_phase = f"SLIDE_IN_PETALS (Z={dz_now:.1f}mm, lat={lat_now:.1f}mm)"
            else:
                self._yaw_clamp_stall_s = 0.0
                self._slide_in_vel_mps = 0.0

            # Keep the mid-air snag anchor synchronized whenever the platform is NOT actively
            # advancing along Body +X (e.g. during ALIGN_SIDEWAYS, ALIGN_YAW, or ENVELOPE_RECOVERY_X
            # from a displaced start like X = -80 mm) so recovery/lateral travel never counts as
            # unmatched FORWARD_DOCK spooling.
            if float(fcc_twist[0]) <= 1e-6 or self._recovery_axis is not None:
                with self.lock:
                    if self.target_detected and 30.0 <= float(self.standoff_z_mm) <= 250.0:
                        self._aruco_lock_z_mm = float(self.standoff_z_mm)
                        self._aruco_lock_pos = self._target_pos.copy()

            if self._recovery_axis is None:
                if self._handover_ramp < 1.0:
                    self._handover_ramp = min(1.0, self._handover_ramp + dt / 0.25)
                twist = fcc_twist * self._handover_ramp
                # In coupled 6-DOF mode, block far-range attitude drift (e.g. from X = -91 mm droop),
                # self-level Roll/Pitch/Yaw toward 0 deg during approach, and execute a terminal
                # flush-closing maneuver at port contact (Z <= 84 mm, lat <= 4 mm) so any one-sided
                # contact rim is smoothly leveled flush without walking sideways.
                terminal_flush_active = False
                terminal_vx_stall_credit = 0.0
                if is_axis_now:
                    # AXIS owns lateral and forward speed laws. Protect physical CDPR attitude against
                    # 20 mm planar-PnP mirror flips & 3D petal spotlight shadows (flight_20261128_173647 /
                    # 174655, where ALIGN_PITCH opened inside the funnel at Z = 93.4 mm with lat = 2.9 mm,
                    # drove rp to +6.57/+7.76 deg, blew lat out to 10.0 mm, pinned M2/M5/M8 at 295/106 mm,
                    # and backed the EE all the way out to 118.9 mm):
                    #   1. Keep Roll damped to 0 deg.
                    #   2. Inside Z <= 108 mm (petal funnel), lock out raw wy/wz and gently level any
                    #      residual pitch/yaw > 1.0 deg toward 0 deg (NEVER inject uncommanded +vx!).
                    #   3. Above 108 mm, cap |pitch| and |yaw| to +/-3.0 deg and abort & re-level if
                    #      an attitude rotation drives an aligned target (lat <= 4.0 mm) past 5.5 mm.
                    dt_safe = max(dt, 0.02)
                    if abs(float(prev_ori[0])) > math.radians(0.1):
                        roll_deg = math.degrees(float(prev_ori[0]))
                        twist[3] = -math.copysign(min(4.5, abs(roll_deg) / dt_safe), roll_deg)
                    else:
                        twist[3] = 0.0

                    axis_max_yaw = float(getattr(self.config, "axis_max_yaw_deg", 3.0))
                    axis_max_tilt = float(getattr(self.config, "axis_max_tilt_deg", 3.0))
                    curr_pitch_d = math.degrees(float(prev_ori[1]))
                    curr_yaw_d = math.degrees(float(prev_ori[2]))

                    non_leveling_rot = (
                        (abs(float(twist[4])) > 0.05 and curr_pitch_d * float(twist[4]) >= 0.0)
                        or (abs(float(twist[5])) > 0.05 and curr_yaw_d * float(twist[5]) >= 0.0)
                    )
                    if non_leveling_rot and not self._axis_att_aborted:
                        if self._axis_att_entry_lat_mm is None:
                            self._axis_att_entry_lat_mm = float(lat_now)
                        elif self._axis_att_entry_lat_mm <= 4.0 and lat_now > 5.5:
                            self._axis_att_aborted = True

                    if det_now and dz_now <= 108.0:
                        # Inside the final seating zone (Z <= 85 mm, lat <= 5 mm), lock vy = vz = 0
                        # so cables pull 100% straight forward along +X instead of winding ref_y to
                        # +65 mm sideways against the collar (flight_20261129_024750.csv).
                        if phase_key == "SEATING" or (dz_now <= 85.0 and lat_now <= 5.0):
                            twist[1] = 0.0
                            twist[2] = 0.0
                        # Inside the petal engagement zone, hold level attitude so petals guide cleanly
                        twist[4] = -math.copysign(min(3.0, abs(curr_pitch_d) / dt_safe), curr_pitch_d) if abs(curr_pitch_d) > 0.25 else 0.0
                        twist[5] = -math.copysign(min(3.0, abs(curr_yaw_d) / dt_safe), curr_yaw_d) if abs(curr_yaw_d) > 0.25 else 0.0
                    elif self._axis_att_aborted:
                        twist[4] = -math.copysign(min(3.0, abs(curr_pitch_d) / dt_safe), curr_pitch_d) if abs(curr_pitch_d) > 0.25 else 0.0
                        twist[5] = -math.copysign(min(3.0, abs(curr_yaw_d) / dt_safe), curr_yaw_d) if abs(curr_yaw_d) > 0.25 else 0.0
                    else:
                        # When AXIS locks attitude (wy=0, wz=0), continuously self-level any initial
                        # manual tilt (e.g. pitch=+25 deg, yaw=-30 deg in 191635.csv) back to 0 deg
                        # across ALL standoff distances Z so cables stay balanced inside the workspace.
                        if abs(float(fcc_twist[4])) < 1e-4:
                            twist[4] = -math.copysign(min(3.5, abs(curr_pitch_d) / dt_safe), curr_pitch_d) if abs(curr_pitch_d) > 0.25 else 0.0
                        elif abs(curr_pitch_d) >= axis_max_tilt and curr_pitch_d * float(twist[4]) > 0.0:
                            twist[4] = 0.0
                        if abs(float(fcc_twist[5])) < 1e-4:
                            twist[5] = -math.copysign(min(3.5, abs(curr_yaw_d) / dt_safe), curr_yaw_d) if abs(curr_yaw_d) > 0.25 else 0.0
                        elif abs(curr_yaw_d) >= axis_max_yaw and curr_yaw_d * float(twist[5]) > 0.0:
                            twist[5] = 0.0
                    # Block mid-air backward undo commands above 95 mm unless genuinely aborting petals (lat > 15 mm)
                    if det_now and float(twist[0]) < 0.0 and dz_now > 95.0 and lat_now <= 15.0 and phase_key != "BLOCKED":
                        twist[0] = 0.0
                elif not getattr(self.config, "ibvs_sequential_1dof", False):
                    dt_safe = max(dt, 0.02)
                    if abs(float(prev_ori[0])) > math.radians(0.1):
                        roll_deg = math.degrees(float(prev_ori[0]))
                        twist[3] = -math.copysign(min(4.5, abs(roll_deg) / dt_safe), roll_deg)
                    else:
                        twist[3] = 0.0
                    lat_valid = lat_now < 900.0
                    in_close_att = det_now and (dz_now <= 102.0) and ((lat_now <= 6.0) if lat_valid else True)
                    terminal_flush = det_now and lat_valid and (dz_now <= 85.0) and (lat_now <= 4.5)
                    if (phase_key == "COUPLED_6DOF" or not in_close_att) and lat_valid:
                        # In COUPLED_6DOF (and outside pre-docking window for 1-DOF phases), continuously
                        # self-level Pitch and Yaw toward 0 deg across ALL standoff distances Z.
                        # In dark-room spotlighting, close-range 3D petal shadows corrupt PnP attitude;
                        # allowing raw wy/wz below 102 mm tilted the EE to +10 deg pitch (223440) and
                        # -5.6 deg pitch / +6.6 deg yaw (224306), creating fake lateral offsets at 87 mm.
                        for ax_o, tw_idx in ((1, 4), (2, 5)):
                            ang_deg = math.degrees(float(prev_ori[ax_o]))
                            if abs(ang_deg) > 0.20:
                                twist[tw_idx] = -math.copysign(min(4.5, abs(ang_deg) / dt_safe), ang_deg)
                            else:
                                twist[tw_idx] = 0.0
                    if terminal_flush:
                        terminal_flush_active = True
                        for ax_o, tw_idx in ((1, 4), (2, 5)):
                            ang_deg = math.degrees(float(prev_ori[ax_o]))
                            if abs(ang_deg) > 0.20:
                                twist[tw_idx] = -math.copysign(min(4.5, abs(ang_deg) / dt_safe), ang_deg)
                            else:
                                twist[tw_idx] = 0.0
                        # Once centered inside the mated petals (Z <= 83.5 mm, lat <= 2.5 mm), hold
                        # lateral Y/Z still (prevent sideways walk-away) and maintain gentle seating +X.
                        if dz_now <= 83.5 and lat_now <= 2.5:
                            twist[1] = 0.0
                            twist[2] = 0.0
                            if not hs_now:
                                twist[0] = max(float(twist[0]), 0.004)
                                terminal_vx_stall_credit = float(twist[0])

                    # Critically-damped lateral/vertical anti-oscillation & FOV-retention filter in COUPLED_6DOF:
                    # Camera +X points right (-Body Y), so dx_now > 0 requires twist[1] < 0.
                    # Camera +Y points down (-Body Z), so dy_now > 0 requires twist[2] < 0.
                    # Prevents delayed observer states, large Z/Y offsets, or early forward advance from
                    # pushing the target out of the camera FOV (233207.csv, 233357.csv).
                    if phase_key == "COUPLED_6DOF" and det_now and lat_valid:
                        if np.isfinite(dx_now):
                            if float(twist[1]) * dx_now > 0.0 and abs(dx_now) > 0.8:
                                twist[1] = -0.85 * (dx_now / 1000.0)
                            if abs(dx_now) > 8.0:
                                vy_min = min(0.025, 0.75 * (abs(dx_now) / 1000.0))
                                if dx_now > 0.0:
                                    twist[1] = min(float(twist[1]), -vy_min)
                                else:
                                    twist[1] = max(float(twist[1]), vy_min)
                        if np.isfinite(dy_now):
                            if float(twist[2]) * dy_now > 0.0 and abs(dy_now) > 0.5:
                                # Never allow delayed observer states to push vertically away from dy = 0
                                twist[2] = -0.85 * (dy_now / 1000.0)
                            if abs(dy_now) <= 0.65 and dz_now <= 95.0:
                                twist[2] = 0.0
                            elif abs(dy_now) <= 15.0:
                                vz_cap = max(0.0006, 1.35 * (abs(dy_now) / 1000.0))
                                twist[2] = float(np.clip(twist[2], -vz_cap, vz_cap))
                            if abs(dy_now) > 8.0:
                                vz_min = min(0.025, 0.75 * (abs(dy_now) / 1000.0))
                                if dy_now > 0.0:
                                    twist[2] = min(float(twist[2]), -vz_min)
                                else:
                                    twist[2] = max(float(twist[2]), vz_min)
                        # FOV-cone forward gate: when lateral offset is large (>= 22 mm, near FOV edge),
                        # prioritize Y/Z centering before reducing standoff Z so atan(lat / Z) never expands
                        # out of the camera field of view.
                        if float(twist[0]) > 0.0 and lat_now > 10.0:
                            fov_scale = float(np.clip((22.0 - lat_now) / 12.0, 0.0, 1.0))
                            twist[0] = float(twist[0]) * fov_scale

                # Anti-windup winch pacing: prevent the integrated reference pose from running
                # 30-58 mm ahead of the physical 23 RPM winches during fast 6-DOF moves
                # (flight_20261117_180156 had M6 lag by -57.7 mm, causing post-center overshoot).
                # Inside the terminal approach window (< 100 mm) when horizontally aligned, keep
                # a minimum 35% forward pace so a slightly lagging winch (e.g. M5 at 1.95 mm in
                # flight_20261118_133404) never freezes +X at Z = 81.6 mm (11 mm physical gap).
                if (
                    commanded_lengths is not None
                    and measured_lengths is not None
                    and self._lag_baseline_m is not None
                ):
                    cmd_a = np.asarray(commanded_lengths, dtype=np.float64).reshape(-1)
                    meas_a = np.asarray(measured_lengths, dtype=np.float64).reshape(-1)
                    if cmd_a.shape[0] == 8 and meas_a.shape[0] == 8:
                        # Ignore motors already held at measured length (|cmd - meas| <= 2.5 mm) so a
                        # stall-protected or stationary spool never creates a permanent pace=0 deadlock.
                        active_mask = np.abs(cmd_a - meas_a) > 0.0025
                        lag_vec = np.abs((cmd_a - meas_a) - self._lag_baseline_m)
                        lag_g = float(np.max(lag_vec[active_mask])) if np.any(active_mask) else 0.0
                        if lag_g > 0.012:
                            # Never drop pace to 0.0 (which silently freezes rx/ry/rz with ws=0 as seen
                            # in 182546.csv); maintain >= 25% pace (>= 45% inside terminal approach).
                            pace = float(np.clip((0.026 - lag_g) / 0.014, 0.25, 1.0))
                            if det_now and dz_now <= 105.0 and lat_now <= 10.0 and float(twist[0]) > 1e-4:
                                twist[0] = twist[0] * max(0.45, pace)
                                twist[1:] = twist[1:] * pace
                            else:
                                twist = twist * pace
                cand_pos, cand_ori = self._integrate_pose_step(prev_pos, prev_ori, twist, dt)

                # Tension-aware feasibility: fuse ArUco tag depth & 15 mm open-loop compliance
                # tolerance so dead-reckoned coordinate drift never falsely declares WORKSPACE_LIMIT
                # while the physical EE is inside the docking corridor.
                if self._pose_wrench_feasible(cand_pos, cand_ori, prev_pos=prev_pos, prev_ori=prev_ori):
                    self._target_pos = cand_pos
                    self._target_ori = cand_ori
                    self.workspace_limited = False
                elif np.any(np.abs(twist[:3]) > 1e-6) and np.any(np.abs(twist[3:]) > 1e-6) and self._pose_wrench_feasible(
                    cand_pos, prev_ori, prev_pos=prev_pos, prev_ori=prev_ori
                ):
                    # In coupled 6-DOF mode, if the rotational increment exceeds the attitude wrench
                    # cone (e.g. |yaw| > 7.2 deg near mate) while 3D translation [vx, vy, vz] is
                    # wrench-feasible, apply the full 3D translational step immediately.
                    self._target_pos = cand_pos
                    self._target_ori = prev_ori
                    twist[3:] = 0.0
                    self.workspace_limited = False
                else:
                    # Also check if lateral + rotational alignment ([0, vy, vz, wx, wy, wz]) is feasible
                    # when forward +X is blocked. At contact (terminal_flush_active and lat <= 3.5 mm),
                    # do not walk sideways on vy/vz — only apply attitude flush leveling and credit +X stall.
                    lat_rot_twist = twist.copy()
                    lat_rot_twist[0] = 0.0
                    if terminal_flush_active and lat_now <= 3.5:
                        lat_rot_twist[1:3] = 0.0
                    lr_pos, lr_ori = self._integrate_pose_step(prev_pos, prev_ori, lat_rot_twist, dt)
                    if np.any(np.abs(lat_rot_twist) > 1e-6) and self._pose_wrench_feasible(
                        lr_pos, lr_ori, prev_pos=prev_pos, prev_ori=prev_ori
                    ):
                        self._target_pos = lr_pos
                        self._target_ori = lr_ori
                        if terminal_flush_active and not hs_now:
                            terminal_vx_stall_credit = max(terminal_vx_stall_credit, float(fcc_twist[0]), 0.004)
                        twist = lat_rot_twist
                        self.workspace_limited = False
                        if terminal_flush_active:
                            self.guidance_phase = f"TERMINAL_FLUSH (Z={dz_now:.1f}mm, lat={lat_now:.1f}mm)"
                    else:
                        # Per-axis Y-only / Z-only fallback before triggering ENVELOPE_RECOVERY:
                        # From an extreme corner (e.g. ry=-91, rz=+78 in 182546.csv), vy (+Y inward)
                        # improves wrench margin while vz (+Z upward) worsens it; testing Y and Z
                        # individually lets AXIS centre the feasible axis immediately instead of
                        # hijacking into ENVELOPE_RECOVERY_X.
                        single_applied = False
                        for single_ax in (1, 2):
                            if abs(float(twist[single_ax])) <= 1e-5:
                                continue
                            s_tw = np.zeros(6, dtype=np.float64)
                            s_tw[single_ax] = float(twist[single_ax])
                            s_tw[3] = float(twist[3])
                            s_pos, s_ori = self._integrate_pose_step(prev_pos, prev_ori, s_tw, dt)
                            if self._pose_wrench_feasible(s_pos, s_ori, prev_pos=prev_pos, prev_ori=prev_ori):
                                self._target_pos = s_pos
                                self._target_ori = s_ori
                                twist = s_tw
                                self.workspace_limited = False
                                single_applied = True
                                break
                        if not single_applied:
                            # When horizontally aligned (lateral offset <= ibvs_x_override_lateral_tol_m)
                            # and WORKSPACE_LIMIT would otherwise block motion, allow +X forward advance.
                            with self.lock:
                                det_xo = self.target_detected
                                dz_xo = float(self.standoff_z_mm)
                                dx_xo = float(self.dist_x_mm)
                                dy_xo = float(self.dist_y_mm)
                                lat_xo = float(self.lateral_mm)
                                hs_xo = self.hard_stop or self._host_hard_stop
                            x_over_lat_mm = max(getattr(self.config, "ibvs_x_override_lateral_tol_m", 0.008) * 1000.0, self.lateral_tol_mm)
                            x_over_lim_m = max(0.085, float(getattr(self.config, "ibvs_x_override_limit_m", 0.050)))
                            target_z_xo = self.standoff_target_mm
                            z_floor_xo = max(25.0, target_z_xo - self.standoff_tol_mm - 1.0) if is_axis_now else target_z_xo
                            horiz_aligned = det_xo and (lat_xo <= x_over_lat_mm or abs(dx_xo) <= 6.5) and abs(dy_xo) <= x_over_lat_mm + 2.0
                            if is_axis_now and float(twist[0]) < -1e-5:
                                # Always allow AXIS BACK_OFF_RETRY / BACK_OFF_PETALS / BLOCKED retract along -X
                                x_only_twist = np.array([float(twist[0]), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                                xo_pos, _ = self._integrate_pose_step(prev_pos, prev_ori, x_only_twist, dt)
                                self._target_pos = np.array([xo_pos[0], prev_pos[1], prev_pos[2]], dtype=np.float64)
                                self._target_ori = prev_ori.copy()
                                twist = x_only_twist
                                self._recovery_axis = None
                                self._recovery_vel = 0.0
                                self.workspace_limited = False
                                vx_push = 0.0
                            elif is_axis_now:
                                vx_push = float(twist[0]) if float(twist[0]) > 1e-4 else 0.0
                            else:
                                vx_push = float(twist[0]) if float(twist[0]) > 1e-4 else (
                                    self._host_slide_in_speed_mps(dz_xo) if (horiz_aligned and dz_xo > z_floor_xo and not hs_xo) else 0.0
                                )
                            petal_xo_mm = getattr(self.config, "petal_engagement_distance_m", 0.103) * 1000.0 + 5.0
                            mgn_xo_ok = (self.tension_margin_n is None) or (float(self.tension_margin_n) >= -1.5)
                            z_body_ok = float(prev_pos[2]) >= float(self.config.floor_rest_z_m) + 0.015
                            if (
                                not (is_axis_now and float(twist[0]) < -1e-5)
                                and horiz_aligned
                                and vx_push > 1e-4
                                and dz_xo <= petal_xo_mm
                                and dz_xo > z_floor_xo
                                and mgn_xo_ok
                                and z_body_ok
                                and not hs_xo
                            ):
                                x_only_twist = np.array([vx_push, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                                xo_pos, xo_ori = self._integrate_pose_step(prev_pos, prev_ori, x_only_twist, dt)
                                max_x_allow = max(x_over_lim_m, float(getattr(self.config, "ibvs_pos_limit_m", 0.135)))
                                if float(xo_pos[0]) <= max_x_allow + 1e-6:
                                    self._target_pos = np.array([xo_pos[0], prev_pos[1], prev_pos[2]], dtype=np.float64)
                                    self._target_ori = prev_ori.copy()
                                    twist = x_only_twist
                                    self._recovery_axis = None
                                    self._recovery_vel = 0.0
                                    self.workspace_limited = False
                                    self.guidance_phase = f"FORWARD_X_OVERRIDE (X={self._target_pos[0]*1000:+.1f}mm, Z={dz_xo:.1f}mm, lat={lat_xo:.1f}mm)"
                                else:
                                    self._target_pos = prev_pos
                                    self._target_ori = prev_ori
                                    twist = np.zeros(6, dtype=np.float64)
                                    self.workspace_limited = True
                                    self.guidance_phase = f"WORKSPACE_LIMIT ({self.guidance_phase})"
                            elif not (is_axis_now and float(twist[0]) < -1e-5):
                                # Smoothly recover any displaced axis toward the wrench-feasible interior
                                sel = self._select_envelope_recovery_axis(prev_pos, prev_ori, fcc_twist)
                                if sel is not None:
                                    self._recovery_axis, self._recovery_dir = sel
                                    self._recovery_vel = 0.0
                                else:
                                    self._target_pos = prev_pos
                                    self._target_ori = prev_ori
                                    twist = np.zeros(6, dtype=np.float64)
                                    self.workspace_limited = True
                                    self.guidance_phase = f"WORKSPACE_LIMIT ({self.guidance_phase})"

            if self._recovery_axis is not None:
                twist = self._step_envelope_recovery(prev_pos, prev_ori, fcc_twist, dt, req_margin)
            elif phase_key not in ("BACK_OFF_RETRY", "BACK_OFF_PETALS", "BLOCKED"):
                vx_for_stall = max(float(twist[0]), terminal_vx_stall_credit)
                self._update_host_hard_stop(vx_for_stall, float(twist[5]), dt)

        elif state == DockingState.DOCKED:
            twist = np.zeros(6, dtype=np.float64)
            self._target_pos = current_pos.copy()
            self._target_ori = current_ori.copy()
            self._recovery_axis = None
            self._recovery_vel = 0.0
            self._handover_ramp = 1.0
            self._yaw_clamp_stall_s = 0.0
            self._slide_in_vel_mps = 0.0

        else:
            twist = np.zeros(6, dtype=np.float64)

        with self.lock:
            self.applied_twist = twist.copy()

        # 3. Construct 12-element LQR Reference State Vector
        x_desired = np.zeros(12, dtype=np.float64)
        x_desired[:3] = self._target_pos
        x_desired[3:6] = self._target_ori
        x_desired[6:9] = twist[:3]
        x_desired[9:12] = np.radians(twist[3:])

        # 4. Compute Exact Geometric Cable Lengths for target pose
        R_target = self.kinematics.euler_to_rotation_matrix(self._target_ori)
        target_lengths = self.kinematics.compute_geometric_lengths(self._target_pos, R_target)
        target_lengths = np.maximum(target_lengths, 0.020)  # 20mm minimum physical floor

        return x_desired, target_lengths, twist, state

    def _integrate_pose_step(
        self,
        pos: np.ndarray,
        ori: np.ndarray,
        twist: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate body-frame twist into world-frame target pose and clamp box/attitude limits."""
        R_body = self.kinematics.euler_to_rotation_matrix(ori)
        next_pos = pos + (R_body @ twist[:3]) * dt
        next_ori = ori + (self.kinematics.euler_rate_matrix(ori) @ np.radians(twist[3:])) * dt

        pos_limit = getattr(self.config, "ibvs_pos_limit_m", 0.135)
        next_pos = np.clip(next_pos, -pos_limit, pos_limit)

        max_yaw = math.radians(self.config.max_yaw_deg if hasattr(self.config, "max_yaw_deg") else 10.0)
        max_tilt = math.radians(self.config.max_tilt_deg if hasattr(self.config, "max_tilt_deg") else 10.0)
        next_ori[2] = np.clip(next_ori[2], -max_yaw, max_yaw)
        next_ori[0] = np.clip(next_ori[0], -max_tilt, max_tilt)
        next_ori[1] = np.clip(next_ori[1], -max_tilt, max_tilt)
        return next_pos, next_ori

    def _host_slide_in_speed_mps(self, dz_mm: float) -> float:
        """Terminal 1-DOF petal slide-in speed profile (m/s) matching FCC forward_speed_profile."""
        z_m = float(dz_mm) / 1000.0
        z_s = self.standoff_target_mm / 1000.0
        petal_m = getattr(self.config, "petal_engagement_distance_m", 0.103)
        z_touch = max(z_s + 0.015, min(0.085, petal_m - 0.010))
        z_petal = max(petal_m, z_touch + 1e-3)
        z_slow = z_s + 0.005
        z_creep = z_s + 0.001
        if z_m <= z_s:
            return 0.0
        if z_m <= z_creep:
            return 0.0015
        if z_m <= z_slow:
            u = (z_m - z_creep) / (z_slow - z_creep)
            return 0.0015 + u * (0.003 - 0.0015)
        if z_m <= z_touch:
            u = (z_m - z_slow) / max(1e-6, z_touch - z_slow)
            return 0.003 + (0.008 - 0.003) * (3.0 * u * u - 2.0 * u ** 3)
        if z_m <= z_petal:
            u = (z_m - z_touch) / max(1e-6, z_petal - z_touch)
            return 0.008 + u * (0.015 - 0.008)
        return 0.015

    def _update_host_hard_stop(self, vx_applied_mps: float, wz_applied_dps: float, dt: float) -> None:
        """
        Detect physical docking hard-stop stall on the host inside the docking standoff window
        (<= max_standoff, 90 mm):
          1. Forward-push stall: >= 1.0 s of cumulative +X push (>= 1.2 mm) with < 0.6 mm of
             filtered camera Z reduction (preserved across ALIGN_YAW flickers).
          2. Mated-petal yaw-hunting stall: when an un-updated FCC oscillates ALIGN_YAW back and
             forth (>= 2 wz sign reversals over >= 2.2 s) while tightly centred (lat <= 3.5 mm)
             inside [min_standoff, max_standoff] after advancing forward, with < 1.2 mm Z drift.
        """
        petal_mm = getattr(self.config, "petal_engagement_distance_m", 0.103) * 1000.0
        max_standoff_mm = min(
            max(petal_mm, self.standoff_target_mm + self.standoff_tol_mm),
            self.standoff_target_mm + self.standoff_tol_mm,
        )
        min_standoff_mm = self.standoff_target_mm - self.standoff_tol_mm
        with self.lock:
            detected = self.target_detected
            raw_z_mm = float(self.standoff_z_mm)
            lat_mm = float(self.lateral_mm)
            ws_lim = self.workspace_limited

        if not detected:
            return

        if self._z_filt_mm is None:
            self._z_filt_mm = raw_z_mm
        else:
            alpha = dt / (0.15 + dt)
            self._z_filt_mm += alpha * (raw_z_mm - self._z_filt_mm)
        z_f = self._z_filt_mm

        # Clear hard-stop if backing off or outside the mate band
        if vx_applied_mps < -1e-4 or z_f > max_standoff_mm + 3.0:
            self._host_hard_stop = False
            self._host_fwd_anchor_z_mm = None
            self._host_stalled_push_m = 0.0
            self._host_stall_time_s = 0.0
            self._host_yaw_hunt_z_mm = None
            self._host_yaw_hunt_time_s = 0.0
            self._host_yaw_flips = 0
            self._host_last_wz_sign = 0
            return

        if self._host_hard_stop and (z_f - self._host_hard_stop_z_mm > 2.5):
            self._host_hard_stop = False
            self._host_fwd_anchor_z_mm = z_f
            self._host_stalled_push_m = 0.0
            self._host_stall_time_s = 0.0
            self._host_yaw_hunt_z_mm = None
            self._host_yaw_hunt_time_s = 0.0
            self._host_yaw_flips = 0
            self._host_last_wz_sign = 0

        if self._host_hard_stop:
            return

        # Never accumulate a new hard-stop stall while workspace-limited (pause, do not wipe)
        if ws_lim:
            return

        # Signature 2: Mated-petal yaw-hunting stall (e.g. flight_20261029_180634)
        fwd_travel_m = float(self._target_pos[0] - self._docking_base_pos[0])
        if min_standoff_mm <= z_f <= max_standoff_mm and lat_mm <= 3.5 and fwd_travel_m >= 0.015:
            if self._host_yaw_hunt_z_mm is None or abs(self._host_yaw_hunt_z_mm - z_f) >= 1.5:
                self._host_yaw_hunt_z_mm = z_f
                self._host_yaw_hunt_time_s = 0.0
                self._host_yaw_flips = 0
                self._host_last_wz_sign = 0
            else:
                if abs(wz_applied_dps) >= 0.25 or vx_applied_mps > 1e-5:
                    self._host_yaw_hunt_time_s += dt
                if abs(wz_applied_dps) >= 0.4:
                    sgn = 1 if wz_applied_dps > 0.0 else -1
                    if self._host_last_wz_sign != 0 and sgn != self._host_last_wz_sign:
                        self._host_yaw_flips += 1
                    self._host_last_wz_sign = sgn
                if self._host_yaw_hunt_time_s >= 2.2 and self._host_yaw_flips >= 2:
                    self._host_hard_stop = True
                    self._host_hard_stop_z_mm = z_f
                    return
        else:
            self._host_yaw_hunt_z_mm = None
            self._host_yaw_hunt_time_s = 0.0
            self._host_yaw_flips = 0
            self._host_last_wz_sign = 0

        # Signature 1: Forward-push stall (pause, do NOT wipe, during 0-vx alignment phases).
        # Also allow a winch-stall hold (self.cable_hold) inside the mate window with lateral
        # alignment to count toward the hard stop so seated ports confirm promptly without +8 mm push.
        lat_tol_mm = self.lateral_tol_mm
        is_axis_hs = self._is_axis_controller(self.fcc_guidance_phase)
        cable_mate_hold = (
            self.cable_hold
            and (min_standoff_mm <= z_f <= max_standoff_mm)
            and (lat_mm <= lat_tol_mm)
            and (self._host_stalled_push_m >= 0.0003 or is_axis_hs)
        )
        if (vx_applied_mps <= 1e-5 and not cable_mate_hold) or z_f > max_standoff_mm:
            return

        if self._host_fwd_anchor_z_mm is None:
            self._host_fwd_anchor_z_mm = z_f
            self._host_stalled_push_m = 0.0
            self._host_stall_time_s = 0.0

        progress_mm = self._host_fwd_anchor_z_mm - z_f
        if progress_mm >= 0.6:
            self._host_fwd_anchor_z_mm = z_f
            self._host_stalled_push_m = max(0.0, self._host_stalled_push_m - (progress_mm / 1000.0))
            if self._host_stalled_push_m < 0.0004:
                self._host_stall_time_s = 0.0
        else:
            if vx_applied_mps > 1e-5:
                self._host_stalled_push_m += vx_applied_mps * dt
            self._host_stall_time_s += dt
            # In coupled 6-DOF IBVS mode (not AXIS), allow terminal flush-closing to level within
            # +/- 2.2 deg pitch and +/- 2.5 deg yaw before declaring hard-stop DOCKED (bounded at 1.8 s).
            flush_pending = (
                (not is_axis_hs)
                and (not getattr(self.config, "ibvs_sequential_1dof", False))
                and (
                    abs(math.degrees(float(self._target_ori[1]))) > 2.2
                    or abs(math.degrees(float(self._target_ori[2]))) > 2.5
                )
                and self._host_stall_time_s < 1.8
            )
            if not flush_pending and (
                (self._host_stalled_push_m >= 0.0018 and self._host_stall_time_s >= 0.45)
                or (
                    self._host_stall_time_s >= 0.85
                    and (self._host_stalled_push_m >= 0.0010 or cable_mate_hold)
                )
            ):
                self._host_hard_stop = True
                self._host_hard_stop_z_mm = z_f

    def _compute_wrench_margin(self, pos: np.ndarray, ori: np.ndarray) -> Optional[float]:
        """
        Solve the static wrench-feasibility LP maximising common tension slack m (N):
            W(pos, ori) T = -F_gravity,   tension_min_n + m <= T_i <= tension_warn_n - m.
        Returns None if scipy is unavailable, or the signed slack margin in Newtons.
        """
        try:
            from scipy.optimize import linprog
        except Exception:
            return None
        pose = np.concatenate([np.asarray(pos, dtype=np.float64), np.asarray(ori, dtype=np.float64)])
        R = self.kinematics.euler_to_rotation_matrix(pose[3:])
        W = self.kinematics.compute_structure_matrix(pose[:3], R)
        n = W.shape[1]
        t_lo = self.config.tension_min_n
        t_hi = getattr(self.config, "tension_warn_n", self.config.tension_max_n)
        c = np.zeros(n + 1)
        c[-1] = -1.0
        A_ub = np.zeros((2 * n, n + 1))
        b_ub = np.zeros(2 * n)
        for i in range(n):
            A_ub[i, i], A_ub[i, -1], b_ub[i] = -1.0, 1.0, -t_lo
            A_ub[n + i, i], A_ub[n + i, -1], b_ub[n + i] = 1.0, 1.0, t_hi
        A_eq = np.hstack([W, np.zeros((6, 1))])
        try:
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=-self.config.gravity_wrench,
                          bounds=[(None, None)] * (n + 1), method="highs")
        except Exception:
            return None
        return float(res.x[-1]) if res.status == 0 else -1e6

    def _effective_workspace_pose(
        self,
        pos: np.ndarray,
        prev_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        """
        Compute the physical workspace pose used for static cable-wrench LP gating,
        accounting for:
          1. Open-loop calibration & 10 N/mm pulley-spring compliance (~15 mm deadband), and
          2. Optical ArUco tag depth (standoff_z_mm) & lateral offset (dist_x_mm, dist_y_mm):
             since the target docking port is physically mounted inside the +X front of the
             320 mm workspace (~+38 mm at 65 mm mate), camera depth directly measures the EE's
             true axial position inside the frame even if dead-reckoned ref_x drifted to
             -100 mm (manual jog) or +56 mm (cable spring stretch).

        Returns (pos_eval_3, midair_snagged_bool).
        """
        p = np.asarray(pos, dtype=np.float64)
        pos_limit = getattr(self.config, "ibvs_pos_limit_m", 0.135)
        lat_box = pos_limit
        z_floor = max(-lat_box, getattr(self.config, "z_safety_floor_m", -0.320))
        if (
            abs(float(p[0])) > pos_limit + 1e-6
            or abs(float(p[1])) > lat_box + 1e-6
            or float(p[2]) > lat_box + 1e-6
            or float(p[2]) < z_floor - 1e-6
        ):
            return p.copy(), True

        pos_tol = getattr(self.config, "ibvs_workspace_pos_tol_m", 0.015)
        with self.lock:
            det = self.target_detected
            dz_mm = float(self.standoff_z_mm)
            dx_mm = float(self.dist_x_mm)
            dy_mm = float(self.dist_y_mm)
            lat_mm = float(self.lateral_mm)
            fcc_ph_eval = str(self.fcc_guidance_phase)
            aruco_valid = det and (lat_mm < 900.0) and (30.0 <= dz_mm <= 250.0)
            if aruco_valid:
                if self._last_seen_z_mm is None or abs(dz_mm - self._last_seen_z_mm) > 1e-6:
                    self._last_seen_z_mm = dz_mm
                    self._aruco_anchor_pos = self._target_pos.copy()
                if (
                    self._aruco_lock_z_mm is None
                    or self._aruco_lock_pos is None
                    or self._recovery_axis is not None
                    or float(self._target_pos[0]) < float(self._aruco_lock_pos[0])
                    or dz_mm <= float(self._aruco_lock_z_mm) - 0.8
                    or dz_mm > float(self._aruco_lock_z_mm) + 5.0
                    or lat_mm > 12.0
                ):
                    self._aruco_lock_z_mm = dz_mm
                    self._aruco_lock_pos = self._target_pos.copy()
            anchor_pos = self._aruco_anchor_pos.copy()
            lock_pos = None if self._aruco_lock_pos is None else self._aruco_lock_pos.copy()
            lock_z_mm = self._aruco_lock_z_mm
        eval_phase_key = (fcc_ph_eval or "").split(" ")[0].upper()

        pos_eval = np.zeros(3, dtype=np.float64)
        midair_snagged = False

        if aruco_valid:
            # Port-depth-compensated remaining travel model:
            # Camera measures optical depth dz_mm to the ArUco fiducial mounted at the back/base
            # plane of the target docking port. Because BOTH the EE and target have outward-extending
            # docking ports (camera recessed 23 mm + 21 mm EE base collar + 21 mm target base collar;
            # 20 mm petals intermesh -> z_mate_m = standoff_target_mm / 1000.0 = 70.0 mm), the
            # remaining physical forward distance to dock is strictly:
            #     rem_dock_m = max(0.0, dz_pred_m - z_mate_m)
            # NOT dz_mm! Self-calibrate the target mate X-plane in the CDPR workspace from the
            # current anchor pose + rem_dock_m (bounded to the wrench-feasible port mounting zone
            # [-20, +75] mm) instead of assuming a rigid +38 mm target placement.
            z_mate_m = self.standoff_target_mm / 1000.0
            default_mate_x_m = getattr(self.config, "ibvs_aruco_mate_x_m", 0.038)
            dx_step_m = float(p[0] - anchor_pos[0])
            dz_pred_m = (dz_mm / 1000.0) - dx_step_m
            rem_dock_m = max(0.0, dz_pred_m - z_mate_m)

            cand_mate_x_m = float(np.clip(float(anchor_pos[0]) + max(0.0, (dz_mm / 1000.0) - z_mate_m), -0.020, 0.075))
            with self.lock:
                if self._estimated_mate_x_m is None:
                    self._estimated_mate_x_m = cand_mate_x_m
                else:
                    # Weight closer optical measurements more strongly as initial -X cable slack resolves
                    alpha_mate = 0.25 if dz_mm <= 105.0 else 0.08
                    self._estimated_mate_x_m = float(
                        np.clip((1.0 - alpha_mate) * self._estimated_mate_x_m + alpha_mate * cand_mate_x_m, -0.020, 0.075)
                    )
                x_mate_m = self._estimated_mate_x_m if self._estimated_mate_x_m is not None else default_mate_x_m

            x_raw_eval = x_mate_m - rem_dock_m
            x_ws_tol = getattr(self.config, "ibvs_workspace_x_tol_m", 0.005)
            pos_eval[0] = math.copysign(max(0.0, abs(x_raw_eval) - x_ws_tol), x_raw_eval)

            # Mid-air snag guard: allow normal ~15-30 mm spring stretch, but stop unbounded
            # forward spooling if physically blocked mid-air outside the docking window.
            # In COUPLED_6DOF, only check snag inside <= 105 mm (petal contact zone) so
            # initial -X slack uptake at Z = 130-155 mm (231558.csv) never freezes vx = 0.
            snag_check_active = (eval_phase_key != "COUPLED_6DOF") or (dz_mm <= 105.0)
            if (
                snag_check_active
                and lock_pos is not None
                and lock_z_mm is not None
                and prev_pos is not None
                and float(p[0]) > float(prev_pos[0]) + 1e-9
            ):
                cmd_fwd_m = float(p[0] - lock_pos[0])
                opt_fwd_m = float((lock_z_mm / 1000.0) - dz_pred_m)
                max_unmatched = getattr(self.config, "ibvs_max_unmatched_travel_m", 0.045)
                if (cmd_fwd_m - opt_fwd_m) > max_unmatched:
                    midair_snagged = True
        else:
            pos_eval[0] = math.copysign(max(0.0, abs(float(p[0])) - pos_tol), float(p[0]))

        if (
            aruco_valid
            and eval_phase_key == "COUPLED_6DOF"
            and max(abs(float(self._target_ori[1])), abs(float(self._target_ori[2]))) <= math.radians(4.5)
        ):
            # In leveled COUPLED_6DOF mode, anchor Y and Z wrench evaluation to the optical
            # camera offset (dx_mm, dy_mm) from the target port so large initial Y/Z offsets
            # (e.g. Z = -98 mm, -30 mm, +64 mm in 231558/232618/233207/233357) never trigger
            # wrong-way ENVELOPE_RECOVERY_Y/Z that drives the target out of the camera FOV.
            dy_step_m = float(p[1] - anchor_pos[1])
            dz_vert_step_m = float(p[2] - anchor_pos[2])
            y_opt_m = (dx_mm / 1000.0) + dy_step_m
            z_opt_m = (dy_mm / 1000.0) + dz_vert_step_m
            pos_eval[1] = float(np.clip(math.copysign(max(0.0, abs(y_opt_m) - pos_tol), y_opt_m), -0.035, 0.035))
            pos_eval[2] = float(np.clip(math.copysign(max(0.0, abs(z_opt_m) - pos_tol), z_opt_m), -0.035, 0.035))
        else:
            pos_eval[1] = math.copysign(max(0.0, abs(float(p[1])) - pos_tol), float(p[1]))
            pos_eval[2] = math.copysign(max(0.0, abs(float(p[2])) - pos_tol), float(p[2]))

        # Y / Z are evaluated at the real reference (minus the compliance tolerance). A former
        # "centering" clamp evaluated them at +/-25 / +/-30 mm whenever the move reduced the camera
        # offset, assuming the target port sits near the frame centre. With the target ~100 mm to
        # the side (log 2026-10-30 19:20) it let the reference run to Y = -112 mm (EE at about
        # -93 mm, X = -65 mm) - far outside the +/-49 mm wrench-feasible region - where the cables
        # cannot hold attitude and the EE twisted 2-3 deg nose-left with no yaw command.
        return pos_eval, midair_snagged

    def _update_cable_lag_guard(self,
                                commanded_lengths: Optional[np.ndarray],
                                measured_lengths: Optional[np.ndarray],
                                current_time: float,
                                forward_active: bool = True) -> bool:
        """
        Winch-stall guard. err_i = commanded_i - measured_i; its value when TRACKING starts is the
        baseline (static calibration offsets such as M7 at -19 mm before docking are ignored).

        The winches lag their command by 0.15-0.4 s in normal motion (M8 up to 0.87 s, logs
        2026-10-30), i.e. 5-10 mm at IBVS speeds, so a plain error threshold would stop every
        lateral move. A STALL is a lag that grows while the spool does not turn: hold when
        |err_i - baseline_i| > ibvs_cable_lag_hold_m and winch i moved < 1 mm in the last 0.3 s
        (with the MCU's P-law PWM = 1350 + 300 * |e_mm| that is ~80-95 % duty and no motion),
        or when the lag growth exceeds 15 mm regardless. Release below ibvs_cable_lag_release_m.
        Returns True while the reference must be held.
        """
        if commanded_lengths is None or measured_lengths is None:
            self.cable_hold = False
            return False
        meas = np.asarray(measured_lengths, dtype=np.float64).reshape(-1)
        err = np.asarray(commanded_lengths, dtype=np.float64).reshape(-1) - meas
        if err.shape[0] != 8 or not np.all(np.isfinite(err)):
            self.cable_hold = False
            return False
        if self._lag_baseline_m is None:
            self._lag_baseline_m = err.copy()
            self._lag_meas_hist = []
            self._cable_hold_since = None
        elif not forward_active and not self.cable_hold and getattr(self.config, "ibvs_sequential_1dof", False):
            # Re-baseline during non-forward sequential 1-DOF phases (ALIGN_SIDEWAYS, ALIGN_VERTICAL,
            # ALIGN_YAW, ALIGN_PITCH) so residual tracking lag from 1-DOF lateral/attitude moves
            # never triggers an immediate false WINCH_STALL_HOLD when FORWARD_DOCK begins.
            # In coupled 6-DOF mode, keep _lag_baseline_m anchored to the start of TRACKING so
            # anti-windup winch pacing remains active whenever lateral velocities accompany forward motion.
            self._lag_baseline_m = err.copy()
        cmd = np.asarray(commanded_lengths, dtype=np.float64).reshape(-1)
        self._lag_meas_hist.append((current_time, meas.copy(), cmd.copy()))
        while len(self._lag_meas_hist) > 1 and self._lag_meas_hist[0][0] < current_time - 0.3:
            self._lag_meas_hist.pop(0)
        window_full = current_time - self._lag_meas_hist[0][0] >= 0.25
        delta_meas = meas - self._lag_meas_hist[0][1]
        delta_cmd = cmd - self._lag_meas_hist[0][2]
        moved = np.abs(delta_meas)
        cmd_moved = np.abs(delta_cmd)

        # Absorb wrong-way encoder slips (e.g. LPTIM1 on M7 counting negative ticks while driven
        # to retract or held stationary, log 2026-10-30 21:48:32 at t=26.6s where M7_measured
        # jumped from 174.4 to 196.5 mm while M7_target was 171.8 mm). A physical winch does not
        # pay out > 1.5 mm opposite to its drive command; re-baselining that encoder offset prevents
        # a single glitched encoder from latching WINCH_STALL_HOLD and freezing FORWARD_DOCK mid-air.
        wrong_way = (
            window_full
            & (np.abs(err) > 0.004)
            & (moved > 0.0015)
            & ((delta_meas * err) < -0.0012 * np.abs(err))
            & (cmd_moved < 0.003)
        )
        if np.any(wrong_way):
            self._lag_baseline_m[wrong_way] = err[wrong_way]

        growth = err - self._lag_baseline_m
        hold_m = getattr(self.config, "ibvs_cable_lag_hold_m", 0.006)
        release_m = getattr(self.config, "ibvs_cable_lag_release_m", 0.003)
        with self.lock:
            in_mate_band = (
                self.target_detected
                and float(self.standoff_z_mm) <= (self.standoff_target_mm + self.standoff_tol_mm + 2.0)
                and float(self.lateral_mm) <= (self.lateral_tol_mm + 2.0)
            )
        # Outside the mate band, require cmd_moved >= 1.5 mm over 0.25 s; inside the mate band at
        # 3.0 mm/s terminal creep each cable command changes by ~0.35-0.50 mm per 0.25 s, so use a
        # 0.30 mm cmd_moved threshold with 4.5 mm lag growth to catch physical port seating promptly
        # instead of pushing +10 mm into the mated stop.
        stalled = (np.abs(growth) > hold_m) & (cmd_moved >= 0.0015) & (moved < 0.0008) & window_full
        stalled |= (np.abs(growth) > 0.015) & (cmd_moved >= 0.0010) & (moved < 0.0008) & window_full
        if in_mate_band and forward_active:
            stalled |= (np.abs(growth) > 0.0045) & (cmd_moved >= 0.0003) & (moved < 0.0006) & window_full
        worst = int(np.argmax(np.abs(growth) * (stalled if np.any(stalled) else 1.0)))
        if self.cable_hold:
            # Outside the mate window, if a winch hold has persisted >= 1.5 s without recovery
            # (e.g. an uncalibrated encoder offset or sticky bottom spool), re-baseline only the
            # non-turning motor(s) so active winches never lose their anti-windup pacing reference.
            max_mate_mm = (
                self.config.docked_standoff_distance_m + self.config.docked_standoff_tolerance_m
            ) * 1000.0
            hold_elapsed = (
                0.0 if getattr(self, "_cable_hold_since", None) is None
                else (current_time - self._cable_hold_since)
            )
            if float(np.max(np.abs(growth))) < release_m or not np.any(moved < 0.0012):
                self.cable_hold = False
                self._cable_hold_since = None
            elif hold_elapsed >= 1.5 and not (self.hard_stop or self._host_hard_stop):
                non_turning = moved < 0.0012
                if np.any(non_turning):
                    self._lag_baseline_m[non_turning] = err[non_turning]
                self.cable_hold = False
                self._cable_hold_since = None
        elif np.any(stalled):
            self.cable_hold = True
            self._cable_hold_since = current_time
            print(f"[IBVSBridge] WINCH STALL HOLD: M{worst + 1} is {growth[worst] * 1000.0:+.1f} mm behind its "
                  f"command and not turning. Reference frozen until it catches up.")
        self.cable_hold_motor = worst + 1 if self.cable_hold else 0
        self.cable_hold_mm = float(growth[worst] * 1000.0) if self.cable_hold else 0.0
        return self.cable_hold

    def _pose_wrench_feasible(
        self,
        pos: np.ndarray,
        ori: np.ndarray,
        prev_pos: Optional[np.ndarray] = None,
        prev_ori: Optional[np.ndarray] = None,
    ) -> bool:
        """
        True if a cable tension vector T with
            W(pos_eval, ori) T = -F_gravity,   tension_min_n + m <= T_i <= tension_warn_n - m
        exists on the ArUco-depth-anchored & compliance-tolerant workspace pose pos_eval,
        where m = ibvs_tension_margin_n (or ibvs_petal_tension_margin_n inside engaged petals).
        """
        ori_arr = np.asarray(ori, dtype=np.float64).copy()
        # Roll (ori_arr[0]) is physically singular on the 80 x 78 mm frame (0.9 mm moment arm)
        # and is zeroed in actuator_mapping; ignore Roll in the LP wrench feasibility check so
        # initial roll offsets (e.g. Roll = 13 deg in T6) never block docking.
        ori_arr[0] = 0.0
        if not getattr(self.config, "ibvs_sequential_1dof", False) and prev_ori is not None:
            prev_ori_arr = np.asarray(prev_ori, dtype=np.float64)
            max_eval_rad = math.radians(3.5)
            for k in (1, 2):
                # Only clip Pitch/Yaw to +/- 3.5 deg when actively self-leveling strictly closer
                # to 0 deg (NOT when holding constant at an excessive tilt like +6.6 deg in 174655.csv).
                if abs(float(ori_arr[k])) < abs(float(prev_ori_arr[k])) - 1e-6:
                    ori_arr[k] = float(np.clip(ori_arr[k], -max_eval_rad, max_eval_rad))
        pos_eval, snagged = self._effective_workspace_pose(pos, prev_pos=prev_pos)
        if snagged:
            return False

        pose_eval = np.concatenate([pos_eval, ori_arr])
        if (self._verified_pose is not None
                and np.linalg.norm(pose_eval[:3] - self._verified_pose[:3]) < 0.001
                and np.max(np.abs(pose_eval[3:] - self._verified_pose[3:])) < math.radians(0.25)):
            return True
        margin = self._compute_wrench_margin(pose_eval[:3], pose_eval[3:])
        if margin is None:
            return True   # No solver available: fall back to the box limits only
        req_margin = getattr(self.config, "ibvs_tension_margin_n", 1.0)
        with self.lock:
            det_p = self.target_detected
            dz_p = float(self.standoff_z_mm)
            lat_p = float(self.lateral_mm)
        petal_mm = getattr(self.config, "petal_engagement_distance_m", 0.103) * 1000.0
        lat_tol_mm = self.lateral_tol_mm
        # Inside the engaged 80/90 mm 45-deg guiding petals (Z <= 103 mm, lat <= 5 mm), allow
        # cable slack down to ibvs_petal_tension_margin_n (0.35 N -> T in [5.35, 44.65] N) so
        # terminal slide-in does not prematurely halt 2-5 mm short of seating the port.
        eff_margin = (
            getattr(self.config, "ibvs_petal_tension_margin_n", 0.35)
            if (det_p and dz_p <= petal_mm and lat_p <= lat_tol_mm)
            else req_margin
        )
        ok = margin >= eff_margin
        if not ok and prev_pos is not None:
            prev_eval, _ = self._effective_workspace_pose(prev_pos)
            # Evaluate prev_m with the exact same clipped ori_arr so an attitude clip mismatch
            # never creates a fake margin > prev_m pass that lets Y/Z run to +76/-118 mm (-9 N)!
            prev_m = self._compute_wrench_margin(prev_eval, ori_arr)
            rad_curr = float(np.linalg.norm(pos_eval[1:3]))
            rad_prev = float(np.linalg.norm(prev_eval[1:3]))
            if (
                prev_m is not None
                and prev_m < eff_margin
                and margin > prev_m + 1e-4
                and (margin >= -1.5 or rad_curr <= rad_prev + 1e-6)
            ):
                ok = True
        elif not ok and self.tension_margin_n is not None and self.tension_margin_n < eff_margin:
            if margin > self.tension_margin_n + 1e-4 and margin >= -1.5:
                ok = True

        if ok:
            self.tension_margin_n = margin
            if margin >= req_margin:
                self._verified_pose = pose_eval
        return ok

    def _is_recovery_axis_safe(self, axis: int, dir_body: float) -> bool:
        """Check petal/collision clearance and FOV retention before creeping a displaced axis toward home."""
        with self.lock:
            detected = self.target_detected
            dz = self.standoff_z_mm
            dx = float(self.dist_x_mm)
            dy = float(self.dist_y_mm)
            lat_mm = self.lateral_mm
        if not detected:
            return False
        petal_mm = getattr(self.config, "petal_engagement_distance_m", 0.103) * 1000.0
        target_z = self.config.docked_standoff_distance_m * 1000.0
        lat_hold = getattr(self.config, "docked_lateral_hold_m", 0.008) * 1000.0
        if axis == 0:
            if dir_body < 0.0:
                # Never pull the EE backward out of engaged guiding petals (Z <= 108 mm)
                return dz > petal_mm + 5.0
            # Never drive +X forward toward the port via ENVELOPE_RECOVERY when lateral offset is
            # still large (> 18 mm) inside Z < 145 mm (prevents ramming the petals as in 182546.csv).
            if lat_mm > 18.0 and dz < 145.0:
                return False
            return (dz > petal_mm + 5.0) or (dz > target_z + 2.0 and lat_mm <= lat_hold + 2.0)
        if axis == 1:
            if lat_mm < 900.0 and (dir_body * dx > 1.5):
                return False
            return dz > petal_mm + 2.0
        if axis == 2:
            if lat_mm < 900.0 and (dir_body * dy > 1.5):
                return False
            return dz > petal_mm + 2.0
        if axis in (3, 4, 5):
            # Easing excessive roll/pitch/yaw back toward 0 relieves cable-tension saturation cleanly.
            return True
        return False

    def _select_envelope_recovery_axis(
        self,
        pos: np.ndarray,
        ori: np.ndarray,
        fcc_twist: np.ndarray,
    ) -> Optional[Tuple[int, float]]:
        """
        Pick a single translational body axis (0=X, 1=Y, 2=Z) to creep toward the physical
        workspace interior when an orthogonal FCC alignment command is outside the wrench
        envelope (e.g. genuinely backed far away at ArUco Z > 155 mm).
        """
        if not np.any(fcc_twist != 0.0):
            return None
        scale = np.array([self.config.ibvs_max_linear_vel_mps] * 3
                         + [self.config.ibvs_max_angular_vel_degps] * 3, dtype=np.float64)
        cmd_axis = int(np.argmax(np.abs(fcc_twist) / scale))
        curr_eval, _ = self._effective_workspace_pose(pos)
        m_curr = self._compute_wrench_margin(curr_eval, ori)
        if m_curr is None:
            return None
        req_margin = getattr(self.config, "ibvs_tension_margin_n", 1.0)
        lin_target_margin = req_margin + 3.0
        ang_target_margin = req_margin + 0.5

        R_body = self.kinematics.euler_to_rotation_matrix(ori)
        best_ax: Optional[int] = None
        best_dir: float = 0.0
        best_gain: float = 0.01  # Minimum +0.01 N/mm slack improvement required

        if m_curr < lin_target_margin - 0.05:
            for ax in (0, 1, 2):
                if ax == cmd_axis or abs(curr_eval[ax]) <= 0.005:
                    continue
                e_body = np.zeros(3, dtype=np.float64)
                e_body[ax] = 1.0
                world_proj = float((R_body @ e_body)[ax])
                if abs(world_proj) < 0.5:
                    continue
                dir_body = -1.0 if (curr_eval[ax] * world_proj > 0.0) else 1.0
                if not self._is_recovery_axis_safe(ax, dir_body):
                    continue
                probe_pos = pos + (R_body @ (dir_body * e_body)) * 0.001
                probe_eval, snagged = self._effective_workspace_pose(probe_pos, prev_pos=pos)
                if snagged:
                    continue
                m_probe = self._compute_wrench_margin(probe_eval, ori)
                if m_probe is None:
                    continue
                gain = m_probe - m_curr
                # Beyond |X| = 55-70 mm where cables pass the anchor plane, LP slack gradient
                # flattens (~0.0015 N/mm); accept any step that strictly reduces |pos_eval[ax]|.
                if abs(curr_eval[ax]) > 0.055 and abs(probe_eval[ax]) < abs(curr_eval[ax]) - 1e-5:
                    eff_gain = max(gain, 0.05 + abs(curr_eval[ax]))
                else:
                    eff_gain = gain
                if eff_gain > best_gain:
                    best_gain = eff_gain
                    best_ax = ax
                    best_dir = dir_body

        if best_ax is None and m_curr < ang_target_margin - 0.05:
            # Translational centering alone did not improve margin (e.g. FORWARD_DOCK blocked
            # near mate with +/-10 deg attitude); check easing yaw (5) or pitch (4) toward 0.
            # Probe both a 1 deg local step and easing halfway / all the way to 0 deg because
            # LP wrench margin vs pitch is non-convex near the Roll-Moment singularity ridge (~-8 deg).
            best_ang_gain = 0.05  # Minimum +0.05 N/deg improvement required
            for ax in (3, 5, 4):
                if ax == cmd_axis:
                    continue
                euler_idx = ax - 3
                ang_deg = abs(math.degrees(ori[euler_idx]))
                if ang_deg <= 2.0:
                    continue
                dir_body = -1.0 if ori[euler_idx] > 0.0 else 1.0
                if not self._is_recovery_axis_safe(ax, dir_body):
                    continue
                ang_gain = None
                for step_deg in (1.0, 0.5 * ang_deg, ang_deg):
                    s_probe = min(ang_deg, max(1.0, step_deg))
                    probe_twist = np.zeros(6, dtype=np.float64)
                    probe_twist[ax] = dir_body * s_probe
                    _, probe_ori = self._integrate_pose_step(pos, ori, probe_twist, 1.0)
                    m_probe = self._compute_wrench_margin(curr_eval, probe_ori)
                    if m_probe is None:
                        continue
                    g_val = m_probe - m_curr
                    if ang_gain is None or g_val > ang_gain:
                        ang_gain = g_val
                if ang_gain is not None and ang_gain > best_ang_gain:
                    best_ang_gain = ang_gain
                    best_ax = ax
                    best_dir = dir_body

        return (best_ax, best_dir) if best_ax is not None else None

    def _step_envelope_recovery(
        self,
        prev_pos: np.ndarray,
        prev_ori: np.ndarray,
        fcc_twist: np.ndarray,
        dt: float,
        req_margin: float,
    ) -> np.ndarray:
        """
        Execute one smooth, strictly 1-DOF recovery step toward the wrench-feasible interior,
        ramping back to rest before handing control back to the FCC's requested axis.
        """
        ax = self._recovery_axis
        dir_b = self._recovery_dir
        assert ax is not None
        is_ang = ax >= 3
        a_rec = 20.0 if is_ang else 0.08          # deg/s^2 or 80 mm/s^2 matching S-curve limits
        v_rec_max = 3.0 if is_ang else 0.020      # 3 deg/s attitude ease or 20 mm/s linear creep
        # Linear recovery targets +4.0 N interior; attitude easing stops with +0.5 N spare
        # margin over req_margin so the EE stays as aligned to the port as cables permit.
        rec_target_margin = req_margin + (0.5 if is_ang else 3.0)

        if not self._is_recovery_axis_safe(ax, dir_b):
            self._recovery_vel = 0.0
            self._recovery_axis = None
            self._handover_ramp = 0.0
            self.workspace_limited = True
            self.guidance_phase = f"WORKSPACE_LIMIT ({self.guidance_phase})"
            return np.zeros(6, dtype=np.float64)

        prev_eval, _ = self._effective_workspace_pose(prev_pos)
        m_curr = self._compute_wrench_margin(prev_eval, prev_ori)
        euler_idx = ax - 3 if is_ang else 0
        rem_dist = (
            max(0.0, abs(math.degrees(prev_ori[euler_idx])) - 1.5)
            if is_ang
            else max(0.0, abs(prev_eval[ax]) - 0.005)
        )
        seq_mode = bool(getattr(self.config, "ibvs_sequential_1dof", False))
        with self.lock:
            det_rec = self.target_detected
            dz_rec = float(self.standoff_z_mm)
            dx_rec = float(self.dist_x_mm)
            dy_rec = float(self.dist_y_mm)
            lat_rec = float(self.lateral_mm)
            hs_rec = self.hard_stop or self._host_hard_stop
        x_over_lat_mm = getattr(self.config, "ibvs_x_override_lateral_tol_m", 0.008) * 1000.0
        target_z_rec = self.standoff_target_mm
        horiz_aligned_rec = (
            det_rec
            and (lat_rec <= x_over_lat_mm or abs(dx_rec) <= 5.5)
            and abs(dy_rec) <= x_over_lat_mm + 2.0
            and dz_rec > target_z_rec
            and not hs_rec
        )
        goal_reached = (
            (m_curr is not None and m_curr >= rec_target_margin)
            or (abs(math.degrees(prev_ori[euler_idx])) <= 2.0 if is_ang else abs(prev_eval[ax]) <= 0.005)
            or not np.any(fcc_twist != 0.0)
            or (seq_mode and fcc_twist[ax] != 0.0)
            or horiz_aligned_rec
        )

        if goal_reached:
            if abs(self._recovery_vel) <= a_rec * dt + 1e-6:
                self._recovery_vel = 0.0
                self._recovery_axis = None
                self._handover_ramp = 0.0
                self.workspace_limited = False
                self.guidance_phase = f"ENVELOPE_HANDOVER ({self.guidance_phase})"
                return np.zeros(6, dtype=np.float64)
            self._recovery_vel -= math.copysign(a_rec * dt, self._recovery_vel)
        else:
            v_cap = min(v_rec_max, math.sqrt(2.0 * (0.5 * a_rec) * rem_dist))
            v_des = dir_b * v_cap
            dv = float(np.clip(v_des - self._recovery_vel, -a_rec * dt, a_rec * dt))
            self._recovery_vel += dv

        rec_twist = np.zeros(6, dtype=np.float64)
        rec_twist[ax] = self._recovery_vel
        rec_pos, rec_ori = self._integrate_pose_step(prev_pos, prev_ori, rec_twist, dt)
        rec_eval, snagged = self._effective_workspace_pose(rec_pos, prev_pos=prev_pos)
        m_next = self._compute_wrench_margin(rec_eval, rec_ori)

        moved_inward = (
            abs(rec_ori[euler_idx]) < abs(prev_ori[euler_idx]) - 1e-6
            if is_ang
            else abs(rec_eval[ax]) < abs(prev_eval[ax]) - 1e-6
        )
        step_ok = (not snagged) and (
            m_next is None
            or m_next >= req_margin
            or (m_curr is not None and m_next > m_curr + 1e-6)
            or moved_inward
        )
        if step_ok:
            self._target_pos = rec_pos
            self._target_ori = rec_ori
            self.tension_margin_n = m_next
            if m_next is not None and m_next >= req_margin:
                self._verified_pose = np.concatenate([rec_eval, rec_ori])
            self.workspace_limited = True
            axis_label = ("X", "Y", "Z", "ROLL", "PITCH", "YAW")[ax]
            m_val = 0.0 if m_next is None else m_next
            self.guidance_phase = f"ENVELOPE_RECOVERY_{axis_label} (margin={m_val:+.1f}N; {self.guidance_phase})"
            return rec_twist

        self._recovery_vel = 0.0
        self._recovery_axis = None
        self._handover_ramp = 0.0
        self.workspace_limited = True
        self.guidance_phase = f"WORKSPACE_LIMIT ({self.guidance_phase})"
        return np.zeros(6, dtype=np.float64)

    # ─────────────────────────────────────────────────────────────────────────
    #  Twist → Cable Lengths (Differential Inverse Kinematics)
    # ─────────────────────────────────────────────────────────────────────────

    def compute_cable_length_targets(
        self,
        current_pos: np.ndarray,
        current_ori: np.ndarray,
        twist: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """
        Map 6-DOF twist to 8-cable length targets via differential IK.
        Integrates pose incrementally and computes exact geometric cable lengths.
        """
        R = self.kinematics.euler_to_rotation_matrix(current_ori)
        L_geo = self.kinematics.compute_geometric_lengths(current_pos, R)
        J = self.kinematics.kinematics_jacobian(current_pos, R)

        v_spatial = np.zeros(6, dtype=np.float64)
        v_spatial[:3] = twist[:3]
        v_spatial[3:] = np.radians(twist[3:])

        L_dot = J @ v_spatial
        L_target = L_geo + L_dot * dt
        L_target = np.maximum(L_target, 0.020)
        return L_target

    # ─────────────────────────────────────────────────────────────────────────
    #  Telemetry Feedback (CDPR → Jetson)
    # ─────────────────────────────────────────────────────────────────────────

    def send_cdpr_telemetry(
        self,
        actual_pose: np.ndarray,
        cable_tensions_n: np.ndarray,
        status: str = "OK",
        mcu_connected: bool = True,
    ):
        """
        Send CDPR robot state telemetry back to Jetson for HUD display.

        Args:
            actual_pose: [x, y, z (m), roll, pitch, yaw (deg)]
            cable_tensions_n: (8,) cable tensions in Newtons
            status: Controller status string
            mcu_connected: True if STM32 hardware is online
        """
        with self.lock:
            sock = self.sock
            if not sock or not self.running:
                return
            self._tx_seq = (self._tx_seq + 1) % 65536
            tx_seq = self._tx_seq
            docking_state = self.docking_state
            ack_seq = int(self.last_seq)
            ack_ts = int(self.fcc_timestamp_ms)
            host_phase = self.guidance_phase
            ws_lim = bool(self.workspace_limited)
            c_hold = bool(self.cable_hold)
            c_motor = int(self.cable_hold_motor)
            c_mm = round(float(self.cable_hold_mm), 1)
            t_margin = None if self.tension_margin_n is None else round(float(self.tension_margin_n), 2)
            target_ip = self.last_sender_ip or self.config.ibvs_fcc_ip
            target_port = self.config.ibvs_telemetry_port

        # Determine commanded FCC mode based on current docking state
        if docking_state in [DockingState.ACQUIRING, DockingState.TRACKING]:
            cmd_mode = "IBVS_ACTIVE"
        elif docking_state == DockingState.DOCKED:
            cmd_mode = "HOLD_POSE"
        else:
            cmd_mode = "STANDBY"

        payload = {
            "timestamp_ms": int(time.time() * 1000),
            "seq": tx_seq,
            "source": "CDPR_HOST",
            "status": status,
            "cmd_mode": cmd_mode,
            "mcu_connected": mcu_connected,
            "docking_state": docking_state.value,
            # Handshake: echo the latest FCC packet so the FCC measures true RTT on its own clock
            "ack_seq": ack_seq,
            "ack_timestamp_ms": ack_ts,
            "host_guidance_phase": host_phase,
            "workspace_limited": ws_lim,
            "cable_hold": c_hold,
            "cable_hold_motor": c_motor,
            "cable_hold_mm": c_mm,
            "tension_margin_n": t_margin,
            "actual_pose": {
                "x_m": round(float(actual_pose[0]), 4),
                "y_m": round(float(actual_pose[1]), 4),
                "z_m": round(float(actual_pose[2]), 4),
                "roll_deg": round(float(actual_pose[3]), 2),
                "pitch_deg": round(float(actual_pose[4]), 2),
                "yaw_deg": round(float(actual_pose[5]), 2),
            },
            "cable_tensions_n": [round(float(t), 2) for t in cable_tensions_n[:8]],
        }

        try:
            raw = json.dumps(payload).encode("utf-8")
            sock.sendto(raw, (target_ip, target_port))
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    #  Telemetry Dictionary (for GUI display)
    # ─────────────────────────────────────────────────────────────────────────

    def get_telemetry_dict(self) -> Dict[str, Any]:
        """Returns complete docking status dictionary for GUI and logging."""
        with self.lock:
            age_ms = int((time.time() - self.last_packet_time) * 1000) if self.last_packet_time > 0 else 999999
            lin_speed_mmps = np.linalg.norm(self.ibvs_twist[:3]) * 1000.0
            ang_speed_dps = np.linalg.norm(self.ibvs_twist[3:])

            cmd_mode = (
                "IBVS_ACTIVE" if self.docking_state in [DockingState.ACQUIRING, DockingState.TRACKING]
                else ("HOLD_POSE" if self.docking_state == DockingState.DOCKED else "STANDBY")
            )

            petal_mm = getattr(self.config, "petal_engagement_distance_m", 0.103) * 1000.0
            rem_dock_mm = max(0.0, float(self.standoff_z_mm) - float(self.standoff_target_mm)) if self.target_detected else 0.0
            rem_petal_mm = max(0.0, float(self.standoff_z_mm) - petal_mm) if self.target_detected else 0.0
            est_mate_x_mm = (
                float(self._estimated_mate_x_m) * 1000.0
                if self._estimated_mate_x_m is not None
                else float(getattr(self.config, "ibvs_aruco_mate_x_m", 0.038)) * 1000.0
            )

            return {
                "docking_state": self.docking_state.value,
                "link_healthy": self.is_link_healthy(),
                "target_detected": self.target_detected,
                "confidence": self.confidence,
                "tracking_error_px": self.tracking_error_px,
                "standoff_z_mm": self.standoff_z_mm,
                "remaining_dock_mm": rem_dock_mm,
                "remaining_petal_mm": rem_petal_mm,
                "estimated_mate_x_mm": est_mate_x_mm,
                "docked": self.docking_state == DockingState.DOCKED,
                "fcc_docked_flag": self.docked_flag,
                "dock_verifying": bool(self._dock_verifying),
                "dock_verify_elapsed_s": round(float(self._dock_verify_elapsed_s), 2),
                "dock_verify_hold_s": float(getattr(self.config, "ibvs_dock_verify_hold_s", 3.5)),
                "hard_stop": bool(self.hard_stop or self._host_hard_stop),
                "standoff_in_tolerance": self.standoff_in_tol,
                "dist_x_mm": self.dist_x_mm,
                "dist_y_mm": self.dist_y_mm,
                "lateral_mm": self.lateral_mm,
                "guidance_phase": self.guidance_phase,
                "fcc_guidance_phase": self.fcc_guidance_phase,
                "fcc_control_law": self.fcc_control_law,
                "standoff_target_mm": self.standoff_target_mm,
                "standoff_tol_mm": self.standoff_tol_mm,
                "lateral_tol_mm": self.lateral_tol_mm,
                "workspace_limited": self.workspace_limited,
                "cable_hold": self.cable_hold,
                "cable_hold_motor": self.cable_hold_motor,
                "cable_hold_mm": self.cable_hold_mm,
                "tension_margin_n": self.tension_margin_n,
                "cmd_mode": cmd_mode,
                "fcc_mode": self.fcc_mode,
                "fcc_estop": self.fcc_estop,
                "twist": self.ibvs_twist.copy(),
                "applied_twist": self.applied_twist.copy(),
                "lin_speed_mmps": lin_speed_mmps,
                "ang_speed_dps": ang_speed_dps,
                "packet_count": self.packet_count,
                "sender_ip": self.last_sender_ip,
                "age_ms": age_ms,
            }
