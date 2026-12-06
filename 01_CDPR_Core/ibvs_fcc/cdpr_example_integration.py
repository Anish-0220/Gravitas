"""
Example CDPR (Cable-Driven Parallel Robot) Controller Integration.

Object-oriented demonstration of importing CDPRVisionBridge, receiving real-time
6-DOF IBVS spatial twist commands from the vision system, and mapping them via
the differential kinematics Jacobian into 8-cable linear winch velocities (L_dot).

Run this standalone to verify the end-to-end integration:
    python cdpr_example_integration.py
"""

from __future__ import annotations

import sys
import time
from typing import Tuple

import numpy as np

from cdpr_ibvs_bridge import CDPRVisionBridge


class ExampleCDPRKinematics:
    """
    Standard 8-Cable CDPR Kinematics Engine.
    Computes cable vectors, lengths, and differential inverse kinematics.
    """

    def __init__(
        self,
        frame_half_span_m: float = 0.160,
        platform_half_dims: Tuple[float, float, float] = (0.090, 0.040, 0.039),
    ):
        H = float(frame_half_span_m)
        sx, sy, sz = platform_half_dims

        # 8 Frame Anchor Pulleys (Global Frame, meters)
        self.anchors = np.array([
            [-H, +H, +H],  # Winch 1: Top Front-Left
            [-H, -H, +H],  # Winch 2: Top Back-Left
            [-H, -H, -H],  # Winch 3: Bot Back-Left
            [-H, +H, -H],  # Winch 4: Bot Front-Left
            [+H, -H, +H],  # Winch 5: Top Back-Right
            [+H, +H, +H],  # Winch 6: Top Front-Right
            [+H, -H, -H],  # Winch 7: Bot Back-Right
            [+H, +H, -H],  # Winch 8: Bot Front-Right
        ], dtype=np.float64)

        # 8 Platform Attachment Eyelets (Body Frame, meters)
        self.eyelets = np.array([
            [-sx, +sy, +sz],
            [-sx, -sy, +sz],
            [-sx, -sy, -sz],
            [-sx, +sy, -sz],
            [+sx, -sy, +sz],
            [+sx, +sy, +sz],
            [+sx, -sy, -sz],
            [+sx, +sy, -sz],
        ], dtype=np.float64)

    def compute_cable_rates(self, platform_pos_m: np.ndarray, twist_cmd: np.ndarray) -> np.ndarray:
        """
        Map 6-DOF Twist [vx, vy, vz (m/s), wx, wy, wz (deg/s)] into 8 cable length rates (m/s).
        Inverse Kinematics: L_dot_i = - [u_i^T, (E_i x u_i)^T] * V_platform
        """
        v_lin = twist_cmd[:3]
        w_ang = np.radians(twist_cmd[3:])
        cable_rates_mps = np.zeros(8, dtype=np.float64)

        for i in range(8):
            e_global = platform_pos_m + self.eyelets[i]
            cable_vec = self.anchors[i] - e_global
            length = np.linalg.norm(cable_vec)
            if length < 1e-4:
                continue
            u_i = cable_vec / length
            rate = -np.dot(u_i, v_lin) - np.dot(np.cross(self.eyelets[i], u_i), w_ang)
            cable_rates_mps[i] = rate

        return cable_rates_mps


class ExampleCDPRController:
    """Example closed-loop CDPR controller integrating CDPRVisionBridge and kinematics."""

    def __init__(self, listen_port: int = 5005, control_rate_hz: float = 50.0):
        self.bridge = CDPRVisionBridge(listen_port=listen_port)
        self.kinematics = ExampleCDPRKinematics()
        self.control_rate_hz = max(1.0, float(control_rate_hz))
        self.dt = 1.0 / self.control_rate_hz
        self.current_pos_m = np.zeros(3, dtype=np.float64)

    def step(self, cycle: int) -> str:
        """Execute one 50 Hz control step and return formatted status message."""
        is_docked = self.bridge.is_docked()
        is_detected = self.bridge.is_target_detected()
        mode = self.bridge.get_mode()
        twist = self.bridge.get_twist()

        if is_docked:
            if cycle % 10 == 0:
                dummy_tensions = np.full(8, 12.0)
                actual_pose = np.array([self.current_pos_m[0], self.current_pos_m[1], self.current_pos_m[2], 0.0, 0.0, 0.0])
                self.bridge.send_cdpr_telemetry(actual_pose, dummy_tensions, status="DOCKED")
            return "[DOCKED] >>> DOCKED! DOCKED! DOCKED! <<< Winch 1..8: [0..0] mm/s (All motors stopped)"

        if is_detected and mode == "IBVS_ACTIVE":
            cable_velocities = self.kinematics.compute_cable_rates(self.current_pos_m, twist)
            self.current_pos_m = np.clip(self.current_pos_m + twist[:3] * self.dt, -0.060, 0.060)
            if cycle % 10 == 0:
                dummy_tensions = np.full(8, 10.0) + cable_velocities * 50.0
                actual_pose = np.array([self.current_pos_m[0], self.current_pos_m[1], self.current_pos_m[2], 0.0, 0.0, 0.0])
                self.bridge.send_cdpr_telemetry(actual_pose, dummy_tensions, status="IBVS_TRACKING")
            return (
                f"[IBVS ACTIVE] Vx={twist[0] * 1000:+5.1f}mm/s | Wz={twist[5]:+4.1f}d/s | "
                f"Winch 1..8: {[round(v * 1000, 1) for v in cable_velocities]}"
            )

        return f"[HOLD POSE] Target In Sight: {is_detected!s:<5} | Mode: {mode:<12} | Motors holding steady"

    def run(self) -> int:
        """Run the demonstration control loop until interrupted."""
        print("=" * 70)
        print("  GRAVITAS CDPR ROBOT CONTROLLER - IBVS INTEGRATION DEMO")
        print("=" * 70)

        if not self.bridge.start():
            return 1

        print(f"\n[CDPR] Control loop running at {self.control_rate_hz:.0f} Hz.")
        print("[CDPR] Waiting for IBVS guidance stream from Jetson Orin Nano...")
        print("       (Start ./run_live_web.sh on Jetson to see live control in action)")
        print("=" * 70 + "\n")

        try:
            cycle = 0
            while True:
                t_cycle_start = time.time()
                cycle += 1
                status_msg = self.step(cycle)
                if cycle % 10 == 0:
                    print(f"\r{status_msg}", end="", flush=True)
                elapsed = time.time() - t_cycle_start
                time.sleep(max(0.001, self.dt - elapsed))
        except KeyboardInterrupt:
            print("\n\n[CDPR] Stopping controller...")
        finally:
            self.bridge.stop()
            print("[CDPR] Robot controller stopped safely.")
        return 0


def main() -> int:
    return ExampleCDPRController(listen_port=5005, control_rate_hz=50.0).run()


if __name__ == "__main__":
    sys.exit(main())
