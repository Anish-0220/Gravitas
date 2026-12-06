"""
Mock GRAVITAS Testbed Server (Hardware-in-the-Loop Bridge).

Emulates the physical 8-cable CDPR testbed, Host PC, and STM32 firmware over UDP.
Allows developing and validating the Jetson Orin Nano FCC vision and IBVS pipeline
on any development computer without needing physical rig hardware.
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np


class MockGravitasServer:
    """
    Thread-safe Mock CDPR Host PC Server simulating 6-DOF platform dynamics,
    workspace constraints, 8-cable tensions, and bidirectional FCC telemetry.
    """

    def __init__(
        self,
        listen_port: int = 5005,
        client_ip: str = "127.0.0.1",
        client_port: int = 5006,
        rate_hz: float = 50.0,
    ):
        self.listen_port = int(listen_port)
        self.client_ip = str(client_ip)
        self.client_port = int(client_port)
        self.rate_hz = max(1.0, float(rate_hz))

        self.lock = threading.Lock()
        self.sock: Optional[socket.socket] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("", self.listen_port))
        self.sock.settimeout(0.1)

        # Platform Simulated State (Inertial Frame)
        # Position in meters, Orientation in degrees
        self.pos_m = np.array([0.0, 0.0, -0.121], dtype=np.float64)  # Start at floor rest: Z = -121 mm
        self.euler_deg = np.array([0.0, 0.0, 0.0], dtype=np.float64)  # Roll, Pitch, Yaw
        self.twist_mps = np.zeros(6, dtype=np.float64)                # [vx, vy, vz (m/s), wx, wy, wz (deg/s)]

        # Cable Tensions in Newtons (8 winches)
        self.tensions_n = np.full(8, 10.0, dtype=np.float64)

        # System State
        self.system_status: str = "RESTING_ON_FLOOR"
        self.docking_state: str = "IDLE"
        self.safety_clamped: bool = False
        self.last_fcc_packet: Dict[str, Any] = {}
        self.last_fcc_rx_time: float = 0.0
        self.last_fcc_seq: int = 0
        self.last_fcc_timestamp_ms: int = 0
        self.seq_counter: int = 0
        self.running: bool = False
        self._rx_thread: Optional[threading.Thread] = None
        self._tx_thread: Optional[threading.Thread] = None

    def start_background(self) -> None:
        """Start RX and TX worker threads without blocking."""
        if self.running:
            return
        self.running = True
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._tx_thread = threading.Thread(target=self._tx_loop, daemon=True)
        self._rx_thread.start()
        self._tx_thread.start()

    def start(self) -> None:
        """Start server workers and render a live console dashboard until Ctrl+C."""
        print("=" * 65)
        print(f"MOCK GRAVITAS CDPR SERVER LISTENING ON PORT {self.listen_port}")
        print(f"Sending {self.rate_hz:.0f} Hz telemetry to {self.client_ip}:{self.client_port}")
        print("=" * 65)

        self.start_background()
        try:
            while self.running:
                time.sleep(0.5)
                self._render_dashboard()
        except KeyboardInterrupt:
            print("\nShutting down Mock Gravitas Server...")
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop worker threads and close UDP socket cleanly."""
        self.running = False
        with self.lock:
            sock = self.sock
            self.sock = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=1.0)
        if self._tx_thread and self._tx_thread.is_alive():
            self._tx_thread.join(timeout=1.0)
        self._rx_thread = None
        self._tx_thread = None

    def _rx_loop(self) -> None:
        """Listen for incoming FCC command packets."""
        while self.running:
            with self.lock:
                sock = self.sock
            if sock is None:
                break
            try:
                data, _ = sock.recvfrom(4096)
                packet = json.loads(data.decode("utf-8"))
                with self.lock:
                    self.last_fcc_packet = packet
                    self.last_fcc_rx_time = time.time()
                    self.last_fcc_seq = int(packet.get("seq", 0))
                    self.last_fcc_timestamp_ms = int(packet.get("timestamp_ms", 0))
                    self._process_command_locked(packet)
            except socket.timeout:
                continue
            except OSError:
                if not self.running:
                    break
            except Exception:
                continue

    def _process_command_locked(self, packet: Dict[str, Any]) -> None:
        """Process command mode and integrate velocity commands (caller holds self.lock)."""
        mode = packet.get("mode", "STANDBY")
        estop = bool(packet.get("estop", False))

        if estop:
            self.system_status = "ESTOP_ENGAGED"
            self.docking_state = "IDLE"
            self.twist_mps[:] = 0.0
            return

        if mode == "START_HOMING":
            self.system_status = "HOMING"
            self.docking_state = "IDLE"
            self.twist_mps[:] = 0.0
            if self.pos_m[2] < 0.0:
                self.pos_m[2] = min(0.0, self.pos_m[2] + 0.002)
            else:
                self.pos_m[:] = 0.0
                self.euler_deg[:] = 0.0
                self.system_status = "READY_AT_ORIGIN"

        elif mode == "RETURN_TO_FLOOR":
            self.system_status = "LANDING"
            self.docking_state = "IDLE"
            self.twist_mps[:] = 0.0
            if self.pos_m[2] > -0.121:
                self.pos_m[2] = max(-0.121, self.pos_m[2] - 0.002)
            else:
                self.system_status = "RESTING_ON_FLOOR"

        elif mode == "IBVS_ACTIVE":
            self.system_status = "IBVS_TRACKING"
            self.docking_state = "TRACKING"
            twist_data = packet.get("twist", {})
            vx = float(twist_data.get("vx_mps", 0.0))
            vy = float(twist_data.get("vy_mps", 0.0))
            vz = float(twist_data.get("vz_mps", 0.0))
            wx = float(twist_data.get("wx_degps", 0.0))
            wy = float(twist_data.get("wy_degps", 0.0))
            wz = float(twist_data.get("wz_degps", 0.0))
            self.twist_mps[:] = [vx, vy, vz, wx, wy, wz]

            dt = 1.0 / self.rate_hz
            self.pos_m[0] += vx * dt
            self.pos_m[1] += vy * dt
            self.pos_m[2] += vz * dt

            self.euler_deg[0] += wx * dt
            self.euler_deg[1] += wy * dt
            self.euler_deg[2] += wz * dt

            old_pos = self.pos_m.copy()
            self.pos_m[0] = np.clip(self.pos_m[0], -0.060, 0.060)
            self.pos_m[1] = np.clip(self.pos_m[1], -0.060, 0.060)
            self.pos_m[2] = np.clip(self.pos_m[2], -0.060, 0.060)

            self.euler_deg[0] = np.clip(self.euler_deg[0], -10.0, 10.0)
            self.euler_deg[1] = np.clip(self.euler_deg[1], -10.0, 10.0)
            self.euler_deg[2] = np.clip(self.euler_deg[2], -10.0, 10.0)

            self.safety_clamped = bool(np.any(old_pos != self.pos_m))

            base_tension = 10.0 + (self.pos_m[2] * 20.0)
            self.tensions_n = np.clip(np.random.normal(base_tension, 0.3, 8), 5.0, 45.0)

        elif mode == "HOLD_POSE":
            self.system_status = "HOLDING_POSITION"
            self.twist_mps[:] = 0.0

    def _tx_loop(self) -> None:
        """Stream telemetry back to FCC at configured rate_hz."""
        dt = 1.0 / self.rate_hz
        while self.running:
            t0 = time.time()
            with self.lock:
                sock = self.sock
                if sock is None:
                    break
                self.seq_counter = (self.seq_counter + 1) % 65536
                now_ms = int(t0 * 1000)

                if (t0 - self.last_fcc_rx_time) > 0.3 and self.system_status == "IBVS_TRACKING":
                    self.system_status = "WATCHDOG_SAFE_HOVER"
                    self.docking_state = "SEARCHING"
                    self.twist_mps[:] = 0.0

                feedback = {
                    "timestamp_ms": now_ms,
                    "seq": self.seq_counter,
                    "ack_seq": self.last_fcc_seq,
                    "ack_timestamp_ms": self.last_fcc_timestamp_ms,
                    "status": self.system_status,
                    "docking_state": self.docking_state,
                    "workspace_limited": self.safety_clamped,
                    "actual_pose": {
                        "x_m": round(float(self.pos_m[0]), 5),
                        "y_m": round(float(self.pos_m[1]), 5),
                        "z_m": round(float(self.pos_m[2]), 5),
                        "roll_deg": round(float(self.euler_deg[0]), 2),
                        "pitch_deg": round(float(self.euler_deg[1]), 2),
                        "yaw_deg": round(float(self.euler_deg[2]), 2),
                    },
                    "actual_twist": {
                        "vx_mps": round(float(self.twist_mps[0]), 5),
                        "vy_mps": round(float(self.twist_mps[1]), 5),
                        "vz_mps": round(float(self.twist_mps[2]), 5),
                        "wx_degps": round(float(self.twist_mps[3]), 2),
                        "wy_degps": round(float(self.twist_mps[4]), 2),
                        "wz_degps": round(float(self.twist_mps[5]), 2),
                    },
                    "cable_tensions_n": [round(float(t), 1) for t in self.tensions_n],
                    "safety_clamped": self.safety_clamped,
                    "mcu_connected": True,
                    "control_latency_ms": 3.2,
                }
                dest = (self.client_ip, self.client_port)

            try:
                payload = json.dumps(feedback).encode("utf-8")
                sock.sendto(payload, dest)
            except Exception:
                pass

            elapsed = time.time() - t0
            time.sleep(max(0.0, dt - elapsed))

    def _render_dashboard(self) -> None:
        """Render ASCII terminal status monitor."""
        with self.lock:
            pos_mm = self.pos_m * 1000.0
            euler = self.euler_deg.copy()
            status = self.system_status
            tensions = list(np.round(self.tensions_n[:4], 1))
            vis = self.last_fcc_packet.get("vision_status", {})
            det = vis.get("target_detected", False)
            err = vis.get("tracking_error_px", 0.0)

        print(
            f"\r[STATUS: {status:<20}] "
            f"Pos: [{pos_mm[0]:+5.1f}, {pos_mm[1]:+5.1f}, {pos_mm[2]:+5.1f}] mm | "
            f"Att: [{euler[0]:+4.1f}, {euler[1]:+4.1f}, {euler[2]:+4.1f}] deg | "
            f"Target: {'YES' if det else 'NO '} (Err: {err:4.1f}px) | "
            f"Tensions: {tensions}",
            end="",
            flush=True,
        )

    @classmethod
    def from_cli(cls, argv: Optional[Sequence[str]] = None) -> "MockGravitasServer":
        parser = argparse.ArgumentParser(description="Mock GRAVITAS CDPR Host PC Server")
        parser.add_argument("--listen-port", type=int, default=5005, help="Port to receive FCC commands")
        parser.add_argument("--client-ip", type=str, default="127.0.0.1", help="Jetson FCC IP address")
        parser.add_argument("--client-port", type=int, default=5006, help="Port to send telemetry")
        args = parser.parse_args(argv)
        return cls(
            listen_port=args.listen_port,
            client_ip=args.client_ip,
            client_port=args.client_port,
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    server = MockGravitasServer.from_cli(argv)
    server.start()


if __name__ == "__main__":
    main()
