"""
CDPR - IBVS Vision Bridge Module.

Connects the IBVS Vision & Guidance pipeline (running on Jetson Orin Nano or PC)
directly to the Cable-Driven Parallel Robot (CDPR) controller.

Provides a thread-safe, non-blocking interface to query 6-DOF velocity commands (Twist),
target docking pose, vision status, and watchdog health inside your CDPR control loop.

Quick Usage inside your CDPR Controller:
----------------------------------------
    from cdpr_ibvs_bridge import CDPRVisionBridge

    # Initialize bridge listening on port 5005
    bridge = CDPRVisionBridge(listen_port=5005)
    bridge.start()

    # Inside your 50 Hz / 100 Hz CDPR real-time control loop:
    if bridge.is_target_detected():
        # Get 6-DOF Twist command: [vx, vy, vz (m/s), wx, wy, wz (deg/s)]
        twist_cmd = bridge.get_twist()
        print(f"CDPR Command: Vx={twist_cmd[0]:.3f} m/s, Wz={twist_cmd[5]:.2f} deg/s")

        # Map twist to cable length rates: L_dot = -W^T * twist
        # ... your CDPR kinematics & motor torque distribution ...
    else:
        # Target not in sight: hold position or perform search pattern
        pass

    # When shutting down:
    bridge.stop()
"""

import socket
import json
import time
import sys
import threading
import platform
import subprocess
import numpy as np
from typing import Optional, Dict, Any, Tuple, Callable


class DockedAudioNotifier:
    """
    Thread-safe asynchronous audio notifier for docking confirmation alerts.
    Speaks 'Docked! Docked! Docked!' and plays a chime without blocking the control loop.
    """

    _lock = threading.Lock()
    _last_played_ts: float = 0.0
    _cooldown_s: float = 3.0

    @classmethod
    def play(cls) -> None:
        """Play audible docking voice alert and chime in a daemon thread."""
        with cls._lock:
            now = time.time()
            if (now - cls._last_played_ts) < cls._cooldown_s:
                return
            cls._last_played_ts = now

        def _worker():
            is_windows = platform.system() == "Windows"
            if is_windows:
                try:
                    cmd = (
                        "powershell -WindowStyle Hidden -Command "
                        "\"(New-Object -ComObject SAPI.SpVoice).Speak('Docked! Docked! Docked!')\""
                    )
                    subprocess.run(cmd, shell=True, capture_output=True, timeout=6)
                except Exception:
                    pass

                try:
                    import winsound
                    notes = [(523, 100), (659, 100), (784, 120), (1046, 250)]
                    for freq, dur in notes:
                        winsound.Beep(freq, dur)
                except Exception:
                    pass
            else:
                # Linux / Jetson Orin Nano
                for synth in ("espeak", "spd-say"):
                    try:
                        if synth == "espeak":
                            subprocess.run(
                                ["espeak", "-s", "140", "Docked! Docked! Docked!"],
                                capture_output=True,
                                timeout=5,
                            )
                            break
                        elif synth == "spd-say":
                            subprocess.run(
                                ["spd-say", "-r", "0", "Docked! Docked! Docked!"],
                                capture_output=True,
                                timeout=5,
                            )
                            break
                    except Exception:
                        continue
                try:
                    sys.stdout.write("\a\a\a")
                    sys.stdout.flush()
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()


# Backward-compatible module-level alias
play_docked_sound = DockedAudioNotifier.play


class CDPRVisionBridge:
    """
    High-Performance UDP Bridge for Cable-Driven Parallel Robot (CDPR) Controllers.
    Receives real-time 6-DOF guidance commands from the IBVS Flight Control Computer (FCC).
    """
    def __init__(self,
                 listen_port: int = 5005,
                 fcc_ip: str = "192.168.55.1",
                 fcc_telemetry_port: int = 5006,
                 timeout_s: float = 0.5,
                 auto_detect_fcc_ip: bool = True):
        """
        Initialize the CDPR Vision Bridge.

        Args:
            listen_port: Inbound UDP port to receive FCC commands (default: 5005).
            fcc_ip: IP address of the FCC (Jetson Orin Nano USB gadget: 192.168.55.1).
            fcc_telemetry_port: Outbound port to send CDPR robot telemetry back to FCC.
            timeout_s: Watchdog timeout in seconds before marking connection stale.
            auto_detect_fcc_ip: If True, automatically updates fcc_ip to the sender IP of received packets.
        """
        self.listen_port = listen_port
        self.fcc_ip = fcc_ip
        self.fcc_telemetry_port = fcc_telemetry_port
        self.timeout_s = timeout_s
        self.auto_detect_fcc_ip = auto_detect_fcc_ip
        self.last_sender_ip = fcc_ip

        self.sock: Optional[socket.socket] = None
        self.running: bool = False
        self.lock = threading.RLock()
        self.rx_thread: Optional[threading.Thread] = None

        # State storage
        self.last_packet_time: float = 0.0
        self.packet_count: int = 0
        self.last_seq: int = 0
        self.mode: str = "STANDBY"
        self.control_type: str = "TWIST"
        self.estop: bool = False

        # Commanded 6-DOF Twist [vx, vy, vz (m/s), wx, wy, wz (deg/s)]
        self.twist = np.zeros(6, dtype=np.float64)

        # Commanded 6-DOF Pose [x, y, z (m), roll, pitch, yaw (deg)]
        self.pose = np.zeros(6, dtype=np.float64)

        # Vision tracking telemetry
        self.target_detected: bool = False
        self.confidence: float = 0.0
        self.tracking_error_px: float = 0.0
        self.standoff_z_mm: float = 70.0
        self.dist_x_mm: float = 0.0
        self.dist_y_mm: float = 0.0
        self.dist_z_mm: float = 70.0
        self.dist_3d_mm: float = 70.0
        self.distance_vector_mm = np.array([0.0, 0.0, 70.0], dtype=np.float64)
        # Centre-to-centre alignment (camera axis vs ArUco centre) required to accept a dock
        self.lateral_tol_mm: float = 7.0
        self.lateral_hold_mm: float = 10.0
        self.yaw_tol_deg: float = 2.2
        self.standoff_target_mm: float = 70.0
        self.standoff_tol_mm: float = 20.5
        self.lateral_mm: float = 999.0
        self.yaw_rel_deg: Optional[float] = None
        self.pitch_rel_deg: Optional[float] = None
        self.roll_rel_deg: Optional[float] = None
        self.att_flush: bool = True
        self.docked: bool = False
        self.docked_latched: bool = False
        self._has_played_docked_sound: bool = False
        self.on_docked: Optional[Callable[[], None]] = None

        # Simultaneous 6-DOF guidance by default (sequential_1dof = False)
        self.sequential_1dof: bool = False
        self.guidance_phase: str = "IDLE"
        self.fcc_guidance_phase: str = ""
        self.fcc_control_law: str = ""
        self.in_forward_approach: bool = False
        self.raw_twist: np.ndarray = np.zeros(6, dtype=np.float64)
        # A twist is a velocity: stop using it if no fresh packet arrives within this window
        self.cmd_stale_s: float = 0.15
        self.fcc_timestamp_ms: int = 0

    def filter_twist_1dof(self, raw_twist: np.ndarray) -> Tuple[np.ndarray, str]:
        """
        Enforce the strict 1-DOF-at-a-time invariant WITHOUT a second guidance state machine.

        The FCC (ibvs_controller_node) is the single guidance authority
        (sideways -> vertical -> yaw -> forward) and sends at most one non-zero axis. A host
        re-implementation with different rules (|dx| >= |dy| priority, the packet's pose yaw,
        which the FCC always sends as 0) can pick a different axis than the FCC and zero the
        only axis being commanded (e.g. dx = 6, dy = 7 mm -> FCC sideways, host vertical ->
        no motion). Here the single dominant axis is kept (always the FCC's active or
        ramping-down axis) and only the forward safety gates are applied.
        """
        phase_key = self.fcc_guidance_phase.split(" ")[0].upper() if self.fcc_guidance_phase else ""
        filtered = np.zeros(6, dtype=np.float64)
        if phase_key in ("DOCKED_HOLD", "HOLD_POSE", "TARGET_NOT_IN_FOV"):
            return filtered, phase_key

        scale = np.array([0.035, 0.035, 0.035, 15.0, 15.0, 15.0])
        norm = np.abs(np.asarray(raw_twist, dtype=np.float64)) / scale
        axis = int(np.argmax(norm))
        if norm[axis] > 0.0:
            filtered[axis] = raw_twist[axis]

        # Forward safety gates: never push past the mated hard stop or advance badly off-axis.
        # AXIS creeps down to standoff_target - standoff_tol until physical contact is felt.
        z_floor_mm = (
            max(25.0, self.standoff_target_mm - self.standoff_tol_mm - 1.0)
            if self.fcc_control_law == "AXIS"
            else self.standoff_target_mm
        )
        if filtered[0] > 0.0 and (self.dist_z_mm <= z_floor_mm
                                  or self.lateral_mm > self.lateral_hold_mm + 2.0):
            filtered[0] = 0.0

        names = ["FORWARD_DOCK", "ALIGN_SIDEWAYS", "ALIGN_VERTICAL", "ALIGN_ROLL", "ALIGN_PITCH", "ALIGN_YAW"]
        axis_name = names[axis] if norm[axis] > 0.0 else "HOLD"
        phase = f"{phase_key or axis_name} (Z={self.dist_z_mm:.1f}mm, lat={self.lateral_mm:.1f}mm)"
        return filtered, phase

    def start(self) -> bool:
        """Start the background receiver thread."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("", self.listen_port))
            self.sock.settimeout(0.2)
            self.running = True

            self.rx_thread = threading.Thread(target=self._rx_worker, daemon=True)
            self.rx_thread.start()
            print(f"[CDPR Bridge] Listening for IBVS commands on UDP port {self.listen_port}")
            return True
        except Exception as e:
            print(f"[CDPR Bridge] Socket initialization error: {e}")
            return False

    def stop(self):
        """Stop the background receiver thread and close socket."""
        self.running = False
        with self.lock:
            sock = self.sock
            self.sock = None
        if sock:
            try:
                sock.close()
            except Exception:
                pass
        if self.rx_thread and self.rx_thread.is_alive():
            self.rx_thread.join(timeout=1.0)
        self.rx_thread = None
        print("[CDPR Bridge] Stopped.")

    def _rx_worker(self):
        """Continuous background UDP listener."""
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
                    self.mode = packet.get("mode", "STANDBY")
                    self.control_type = packet.get("control_type", "TWIST")
                    self.estop = packet.get("estop", False)
                    if addr and len(addr) > 0:
                        self.last_sender_ip = addr[0]
                        if self.auto_detect_fcc_ip:
                            self.fcc_ip = addr[0]

                    # Extract Twist
                    t_dict = packet.get("twist", {})
                    self.twist[0] = t_dict.get("vx_mps", 0.0)
                    self.twist[1] = t_dict.get("vy_mps", 0.0)
                    self.twist[2] = t_dict.get("vz_mps", 0.0)
                    self.twist[3] = t_dict.get("wx_degps", 0.0)
                    self.twist[4] = t_dict.get("wy_degps", 0.0)
                    self.twist[5] = t_dict.get("wz_degps", 0.0)

                    # Extract Pose
                    p_dict = packet.get("pose", {})
                    self.pose[0] = p_dict.get("x_m", 0.0)
                    self.pose[1] = p_dict.get("y_m", 0.0)
                    self.pose[2] = p_dict.get("z_m", 0.0)
                    self.pose[3] = p_dict.get("roll_deg", 0.0)
                    self.pose[4] = p_dict.get("pitch_deg", 0.0)
                    self.pose[5] = p_dict.get("yaw_deg", 0.0)

                    # Extract Vision status
                    v_dict = packet.get("vision_status", {})
                    self.target_detected = v_dict.get("target_detected", False)
                    self.confidence = v_dict.get("confidence", 0.0)
                    self.tracking_error_px = v_dict.get("tracking_error_px", 0.0)
                    self.fcc_guidance_phase = str(v_dict.get("guidance_phase", ""))
                    if "control_law" in v_dict:
                        self.fcc_control_law = str(v_dict.get("control_law", "")).upper()
                    self.yaw_rel_deg = v_dict.get("yaw_rel_deg")
                    self.pitch_rel_deg = v_dict.get("pitch_rel_deg")
                    self.roll_rel_deg = v_dict.get("roll_rel_deg")
                    self.att_flush = bool(v_dict.get("att_flush", True))
                    self.standoff_z_mm = float(v_dict.get("standoff_z_mm", self.standoff_z_mm))
                    # The FCC owns the docking geometry: follow its configured mate standoff and
                    # tolerances instead of the 65 / 18.5 / 5 mm defaults, otherwise a re-measured
                    # --standoff on the Jetson is silently rejected here and the host never sees DOCKED.
                    self.standoff_target_mm = float(v_dict.get("standoff_target_mm", self.standoff_target_mm))
                    self.standoff_tol_mm = float(v_dict.get("standoff_tol_mm", self.standoff_tol_mm))
                    self.lateral_tol_mm = float(v_dict.get("lateral_tol_mm", self.lateral_tol_mm))
                    self.lateral_hold_mm = max(self.lateral_hold_mm, self.lateral_tol_mm)
                    self.dist_x_mm = float(v_dict.get("dist_x_mm", 0.0))
                    self.dist_y_mm = float(v_dict.get("dist_y_mm", 0.0))
                    self.dist_z_mm = float(v_dict.get("dist_z_mm", self.standoff_z_mm))
                    self.dist_3d_mm = float(v_dict.get("dist_3d_mm", np.sqrt(self.dist_x_mm**2 + self.dist_y_mm**2 + self.dist_z_mm**2)))
                    self.distance_vector_mm = np.array([self.dist_x_mm, self.dist_y_mm, self.dist_z_mm], dtype=np.float64)

                    # A real dock needs depth in the 65 +/- 15 mm (50-80 mm) window AND the camera
                    # centre (EE port centre) aligned with the ArUco centre (target port centre).
                    lateral_mm = float(np.hypot(self.dist_x_mm, self.dist_y_mm))
                    self.lateral_mm = lateral_mm
                    centred = self.target_detected and lateral_mm <= self.lateral_tol_mm
                    depth_ok = abs(self.dist_z_mm - self.standoff_target_mm) <= self.standoff_tol_mm
                    new_docked = centred and depth_ok and bool(v_dict.get("docked", False))
                    if new_docked:
                        self.docked = True
                        self.docked_latched = True
                        # Force twist to zero immediately to stop all motors
                        self.twist[:] = 0.0
                        self.guidance_phase = "DOCKED_HOLD"
                        if not self._has_played_docked_sound:
                            self._has_played_docked_sound = True
                            print("\n" + "=" * 65)
                            print("  >>> [CDPR Bridge] DOCKED! DOCKED! DOCKED! <<<")
                            print("  Docking achieved! Playing audible voice announcement...")
                            print("  Zero velocity commanded to all winches (Motors 1..8 halt).")
                            print("=" * 65 + "\n")
                            DockedAudioNotifier.play()
                            if callable(self.on_docked):
                                try:
                                    self.on_docked()
                                except Exception as cb_err:
                                    print(f"[CDPR Bridge] on_docked callback error: {cb_err}")
                    else:
                        self.docked = False
                        # Store raw twist from FCC and apply sequential 1-DOF filter (never strip AXIS)
                        self.raw_twist = self.twist.copy()
                        if self.fcc_control_law == "AXIS" and self.target_detected:
                            self.guidance_phase = self.fcc_guidance_phase or "AXIS_TRACKING"
                        elif self.sequential_1dof and self.target_detected:
                            self.twist, self.guidance_phase = self.filter_twist_1dof(self.raw_twist)
                        elif not self.target_detected:
                            self.guidance_phase = "TARGET_LOST_HOLD"
                        else:
                            self.guidance_phase = "ALL_DOF_TRACKING"

            except socket.timeout:
                continue
            except Exception:
                continue

    def get_twist(self) -> np.ndarray:
        """
        Get the latest commanded 6-DOF spatial velocity.
        Guarantees zero velocity when docked.
        Returns:
            np.ndarray of shape (6,): [vx, vy, vz (m/s), wx, wy, wz (deg/s)]
        """
        with self.lock:
            if self.docked or self.docked_latched:
                return np.zeros(6, dtype=np.float64)
            if (time.time() - self.last_packet_time) > self.cmd_stale_s:
                return np.zeros(6, dtype=np.float64)
            return self.twist.copy()

    def get_pose(self) -> np.ndarray:
        """
        Get the latest commanded 6-DOF target pose.
        Returns:
            np.ndarray of shape (6,): [x, y, z (m), roll, pitch, yaw (deg)]
        """
        with self.lock:
            return self.pose.copy()

    def get_control_type(self) -> str:
        """Get commanded control type: 'TWIST' or 'POSE'."""
        with self.lock:
            return self.control_type

    def get_distance_vector_mm(self) -> np.ndarray:
        """Get 3D target distance vector [dx, dy, dz] in mm in camera coordinates."""
        with self.lock:
            return self.distance_vector_mm.copy()

    def is_docked(self) -> bool:
        """Returns True if the docking criteria are met."""
        with self.lock:
            return self.docked

    def is_target_detected(self) -> bool:
        """Returns True if the camera currently tracks the target marker."""
        with self.lock:
            return self.target_detected and self.is_healthy()

    def is_healthy(self) -> bool:
        """Returns True if valid packets have been received within timeout_s."""
        with self.lock:
            return (time.time() - self.last_packet_time) < self.timeout_s

    def is_estop(self) -> bool:
        """Returns True if emergency stop is triggered."""
        with self.lock:
            return self.estop

    def get_mode(self) -> str:
        """Get current system mode: 'STANDBY', 'START_HOMING', 'IBVS_ACTIVE', 'HOLD_POSE', 'ESTOP'."""
        with self.lock:
            return self.mode

    def get_telemetry_dict(self) -> Dict[str, Any]:
        """Returns complete status summary dictionary for logging or debugging."""
        with self.lock:
            age_ms = int((time.time() - self.last_packet_time) * 1000) if self.last_packet_time > 0 else 999999
            return {
                "healthy": self.is_healthy(),
                "mode": self.mode,
                "control_type": self.control_type,
                "target_detected": self.target_detected,
                "confidence": self.confidence,
                "tracking_error_px": self.tracking_error_px,
                "standoff_z_mm": self.standoff_z_mm,
                "dist_x_mm": self.dist_x_mm,
                "dist_y_mm": self.dist_y_mm,
                "dist_z_mm": self.dist_z_mm,
                "dist_3d_mm": self.dist_3d_mm,
                "distance_vector_mm": self.distance_vector_mm.copy(),
                "lateral_mm": self.lateral_mm,
                "guidance_phase": self.guidance_phase,
                "docked": self.docked,
                "twist": self.twist.copy(),
                "raw_twist": self.raw_twist.copy(),
                "pose": self.pose.copy(),
                "estop": self.estop,
                "packet_count": self.packet_count,
                "sender_ip": getattr(self, "last_sender_ip", self.fcc_ip),
                "age_ms": age_ms
            }

    def send_cdpr_telemetry(self,
                            actual_pose: np.ndarray,
                            cable_tensions_n: np.ndarray,
                            status: str = "OK",
                            mcu_connected: bool = True):
        """
        Send CDPR robot state telemetry back to the Jetson/FCC for display on the HUD.

        Args:
            actual_pose: [x, y, z (m), roll, pitch, yaw (deg)]
            cable_tensions_n: Array of 8 cable tensions in Newtons
            status: Controller status string
            mcu_connected: True if motor hardware / STM32 is online
        """
        with self.lock:
            sock = self.sock
            if not sock:
                return
            ack_seq = int(self.last_seq)
            ack_ts = int(self.fcc_timestamp_ms)
            host_phase = self.guidance_phase
            target_addr = (self.fcc_ip, self.fcc_telemetry_port)

        payload = {
            "timestamp_ms": int(time.time() * 1000),
            "status": status,
            "mcu_connected": mcu_connected,
            # Handshake: echo the latest FCC packet so the FCC measures true RTT on its own clock
            "ack_seq": ack_seq,
            "ack_timestamp_ms": ack_ts,
            "host_guidance_phase": host_phase,
            "actual_pose": {
                "x_m": round(float(actual_pose[0]), 4),
                "y_m": round(float(actual_pose[1]), 4),
                "z_m": round(float(actual_pose[2]), 4),
                "roll_deg": round(float(actual_pose[3]), 2),
                "pitch_deg": round(float(actual_pose[4]), 2),
                "yaw_deg": round(float(actual_pose[5]), 2)
            },
            "cable_tensions_n": [round(float(t), 2) for t in cable_tensions_n]
        }

        try:
            raw = json.dumps(payload).encode("utf-8")
            sock.sendto(raw, target_addr)
        except Exception:
            pass


class CDPRBridgeMonitor:
    """Standalone console monitor for inspecting live FCC IBVS UDP packets."""

    def __init__(self, listen_port: int = 5005, refresh_period_s: float = 0.2):
        self.bridge = CDPRVisionBridge(listen_port=listen_port)
        self.refresh_period_s = float(refresh_period_s)

    def run(self) -> int:
        """Start bridge and stream formatted telemetry lines until interrupted."""
        print("=" * 65)
        print("  GRAVITAS CDPR - IBVS VISION BRIDGE MONITOR")
        print("=" * 65)
        print(f"Listening for live commands from Jetson Orin Nano (Port {self.bridge.listen_port})...")
        print("Press Ctrl+C to stop.\n")

        if not self.bridge.start():
            return 1

        try:
            while True:
                time.sleep(self.refresh_period_s)
                telem = self.bridge.get_telemetry_dict()
                twist = telem['twist']
                v_lin_mm = np.linalg.norm(twist[:3]) * 1000.0
                w_ang_deg = np.linalg.norm(twist[3:])

                if telem['docked']:
                    status_color = "[DOCKED]  "
                elif telem['target_detected']:
                    status_color = "[ACTIVE]  "
                else:
                    status_color = "[SEARCHING]"

                docked_str = " | DOCKED (MOTORS HALTED)" if telem['docked'] else ""
                print(
                    f"\r{status_color} Mode: {telem['mode']:<12} | "
                    f"Detected: {telem['target_detected']!s:<5} | "
                    f"Error: {telem['tracking_error_px']:4.1f} px | "
                    f"LinVel: {v_lin_mm:5.1f} mm/s | "
                    f"AngVel: {w_ang_deg:4.1f} d/s | "
                    f"DistZ: {telem['dist_z_mm']:5.1f} mm | Lat: {telem['lateral_mm']:5.1f} mm{docked_str} | "
                    f"Age: {telem['age_ms']} ms",
                    end="",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("\n\nStopping bridge...")
        finally:
            self.bridge.stop()
        return 0


if __name__ == "__main__":
    sys.exit(CDPRBridgeMonitor(listen_port=5005).run())
