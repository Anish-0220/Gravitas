"""
Main Flight Control Computer (FCC) Runner for NVIDIA Jetson Orin Nano.

Object-oriented architecture orchestrating:
  - FCCRunnerConfig      : CLI parsing & strongly-typed runtime configuration.
  - FCCFlightLogger      : Thread-safe CSV flight telemetry logger.
  - FCCHUDRenderer       : OpenCV HUD overlay composition for web & local display.
  - FCCRunnerApplication : Main closed-loop vision, IBVS guidance, UDP/UART comms,
                           bidirectional host mode sync, and web streaming lifecycle.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import os
import sys
import time
from typing import Any, Dict, Optional, Sequence

import cv2
import numpy as np

# Import FCC subsystem modules
try:
    from camera_stream import ThreadedCamera, WebStreamServer
    from feature_detector import DockingTargetDetector
    from ibvs_controller_node import IBVSControllerNode
    from axis_docking_controller import AxisDockingController
    from fcc_comms import FCCCommsClient
    from cdpr_ibvs_bridge import DockedAudioNotifier, play_docked_sound
except ImportError:
    from fcc_jetson.camera_stream import ThreadedCamera, WebStreamServer
    from fcc_jetson.feature_detector import DockingTargetDetector
    from fcc_jetson.ibvs_controller_node import IBVSControllerNode
    from fcc_jetson.axis_docking_controller import AxisDockingController
    from fcc_jetson.fcc_comms import FCCCommsClient
    try:
        from fcc_jetson.cdpr_ibvs_bridge import DockedAudioNotifier, play_docked_sound
    except ImportError:
        class DockedAudioNotifier:
            @classmethod
            def play(cls) -> None:
                pass

        play_docked_sound = DockedAudioNotifier.play


@dataclass
class FCCRunnerConfig:
    """Strongly-typed runtime configuration for the Jetson FCC IBVS runner."""

    device: int = 0
    width: int = 1280
    height: int = 720
    rate: float = 30.0
    host_ip: str = "192.168.55.100"
    host_port: int = 5005
    target_type: str = "circular"
    outer_size: float = 0.100
    inner_size: float = 0.020
    marker_size: float = 0.100
    standoff: float = 73.0
    standoff_tol: float = 5.0
    dock_verify_s: float = 3.5
    docking_err_tol: float = 350.0
    lateral_tol: float = 7.0
    lateral_hold: float = 10.0
    lateral_abort: float = 15.0
    lateral_gain: float = 0.8
    sequential_1dof: bool = False
    serial_port: Optional[str] = None
    flip_180: bool = True
    calib: str = "camera_calibration.npz"
    web: bool = True
    web_port: int = 8080
    gui: bool = False
    headless: bool = False
    auto_engage: bool = True
    log_csv: bool = True
    control_law: str = "LQG"
    q_img: float = 100.0
    r_trans: float = 1.0
    r_depth: float = 1.5
    r_tilt: float = 80.0
    r_yaw: float = 5.0
    q_ekf_e: float = 1e-4
    q_ekf_b_trans: float = 1e-3
    q_ekf_b_rot: float = 1e-3
    r_ekf_pixel: float = 1.0
    k_bias: float = 0.8
    lyapunov_clf: bool = True
    clf_gamma: float = 0.8
    lambda0: float = 1.2
    lambda_inf: float = 0.5
    lambda_slope: float = 15.0
    observer_bw: float = 6.0
    dob_gain: float = 0.0
    actuator_tau: float = 0.10
    max_lin_accel: float = 80.0
    max_ang_accel: float = 40.0
    camera_latency: float = 33.0
    link_latency: float = 15.0
    align_done: float = 2.2
    yaw_tol: float = 1.5
    align_pitch: bool = True
    align_roll: bool = False
    cam_yaw_offset: float = 0.0
    cam_pitch_offset: float = 0.0
    max_yaw: float = 10.0
    max_tilt: float = 10.0
    att_dock_tol: Optional[float] = None
    att_tol: float = 3.0
    att_done: Optional[float] = None
    att_max_time: float = 6.0
    att_max_attempts: int = 2
    ring_outer_mm: float = 90.0
    ring_inner_mm: float = 80.0
    petal_height_mm: float = 20.0
    petal_angle_deg: float = 45.0
    port_offset_x: float = 0.0
    port_offset_y: float = -2.5
    # AXIS controller contact & attitude handling
    stall_push_mm: float = 3.0
    max_push_mm: float = 4.5
    contact_retries: int = 3
    att_window_mm: float = 115.0
    axis_align_att: bool = False

    @property
    def enable_gui(self) -> bool:
        """GUI is strictly opt-in to prevent X11/GTK faults on headless Jetson."""
        return bool(self.gui and not self.headless)

    @staticmethod
    def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="GRAVITAS FCC - Jetson Orin Nano IBVS Runner (HP w300 720p)"
        )
        parser.add_argument("--device", type=int, default=0, help="Camera video device ID (default: 0)")
        parser.add_argument("--width", type=int, default=1280, help="Camera frame width (default: 1280)")
        parser.add_argument("--height", type=int, default=720, help="Camera frame height (default: 720)")
        parser.add_argument("--rate", type=float, default=30.0, help="Control loop rate in Hz (default: 30)")
        parser.add_argument("--host-ip", type=str, default="192.168.55.100", help="GRAVITAS Host PC IP address (default: 192.168.55.100)")
        parser.add_argument("--host-port", type=int, default=5005, help="GRAVITAS Host PC UDP port (default: 5005)")
        parser.add_argument("--target-type", type=str, default="circular", choices=["circular", "square", "hierarchical"], help="Target geometry type (default: circular / ISS)")
        parser.add_argument("--outer-size", type=float, default=0.100, help="Outer diameter/width in meters (default: 0.100m / 100mm)")
        parser.add_argument("--inner-size", type=float, default=0.020, help="Inner micro-target width in meters (default: 0.020m / 20mm)")
        parser.add_argument("--marker-size", type=float, default=0.100, help="Compatibility alias for outer marker size")
        parser.add_argument("--standoff", type=float, default=73.0, help="Target standoff distance in mm (default: 73.0 mm)")
        parser.add_argument("--standoff-tol", type=float, default=None, help="Standoff tolerance in mm around target standoff (default: 5.0 mm = [68, 78] mm)")
        parser.add_argument("--dock-verify-s", type=float, default=3.5, help="Stationary stop-and-monitor hold duration before confirming DOCKED, s (default: 3.5)")
        parser.add_argument("--docking-err-tol", type=float, default=350.0, help="RMS tracking error threshold in pixels for docking confirmation (default: 350.0 px)")
        parser.add_argument("--lateral-tol", type=float, default=7.0, help="Max camera-centre to ArUco-centre offset (mm) to CONFIRM docking (default: 7.0)")
        parser.add_argument("--lateral-hold", type=float, default=10.0, help="Lateral offset (mm) allowed while staying docked (hysteresis, default: 10.0)")
        parser.add_argument("--lateral-abort", type=float, default=15.0, help="Inside petal zone, back off if lateral offset exceeds this (mm, default: 15.0)")
        parser.add_argument("--lateral-gain", type=float, default=0.8, help="Metric lateral centering assist gain, 1/s (default: 0.8, 0 = off)")
        parser.add_argument("--sequential-1dof", dest="sequential_1dof", action="store_true", default=False, help="Decouple visual servoing into sequential 1-DOF alignments (default: False = coupled 6-DOF simultaneous motion)")
        parser.add_argument("--no-sequential-1dof", "--coupled-6dof", dest="sequential_1dof", action="store_false", help="Execute full 6-DOF twist [vx, vy, vz, wx, wy, wz] simultaneously at time t (default)")
        parser.add_argument("--serial-port", type=str, default=None, help="UART DMA serial device path (e.g. /dev/ttyTHS1)")
        parser.add_argument("--flip-180", dest="flip_180", action="store_true", default=True, help="Invert video 180 degrees for upside-down mounted camera (default: True)")
        parser.add_argument("--upside-down", dest="flip_180", action="store_true", help="Alias for --flip-180")
        parser.add_argument("--no-flip", dest="flip_180", action="store_false", help="Disable 180-degree camera inversion")
        parser.add_argument("--calib", "--intrinsics", dest="calib", type=str, default="camera_calibration.npz", help="Calibration file path")
        parser.add_argument("--web", dest="web", action="store_true", default=True, help="Stream live FCC HUD to web browser at 192.168.55.1:8080 (default: True)")
        parser.add_argument("--no-web", dest="web", action="store_false", help="Disable web streaming monitor")
        parser.add_argument("--web-port", "--port", type=int, default=8080, help="Web streaming server HTTP port (default: 8080)")
        parser.add_argument("--gui", action="store_true", help="Open local OpenCV GUI window (desktop only)")
        parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window (default: True)")
        parser.add_argument("--auto-engage", dest="auto_engage", action="store_true", default=True, help="Automatically engage IBVS_ACTIVE when target detected or host commands tracking (default: True)")
        parser.add_argument("--no-auto-engage", dest="auto_engage", action="store_false", help="Disable automatic mode transitions")
        parser.add_argument("--log-csv", dest="log_csv", action="store_true", default=True, help="Record telemetry to CSV file on Jetson (default: True)")
        parser.add_argument("--no-log-csv", dest="log_csv", action="store_false", help="Disable CSV recording on Jetson")
        # Control Law & LQR / LQG Visual Servoing Tuning
        parser.add_argument("--control-law", type=str, default="LQG", choices=["LQG", "LQR", "PID", "ESO", "AXIS"], help="Guidance law: LQG (default, image-Jacobian LQG + CLF), LQR, PID, ESO, or AXIS (decoupled per-axis position loops on the PnP state with contact-based docking, see axis_docking_controller.py)")
        parser.add_argument("--stall-push-mm", type=float, default=3.0, help="AXIS: unmatched forward push that counts as an obstruction stall, mm (default: 3.0)")
        parser.add_argument("--max-push-mm", type=float, default=4.5, help="AXIS: unmatched forward push inside the contact band that confirms the hard stop, mm (default: 4.5)")
        parser.add_argument("--contact-retries", type=int, default=3, help="AXIS: back-off/retry attempts on an obstruction before holding in BLOCKED (default: 3)")
        parser.add_argument("--att-window-mm", type=float, default=115.0, help="AXIS: relative yaw/pitch loops run only closer than this standoff, mm (default: 115)")
        parser.add_argument("--axis-align-att", dest="axis_align_att", action="store_true", default=False, help="AXIS: enable active PnP pitch/yaw rotation (default: False = hold level 0 deg for straight targets)")
        parser.add_argument("--q-img", type=float, default=100.0, help="LQR state penalty on image feature error (default: 100.0)")
        parser.add_argument("--r-trans", type=float, default=1.0, help="LQR penalty on translation vx, vy (default: 1.0)")
        parser.add_argument("--r-depth", type=float, default=1.5, help="LQR penalty on forward vz (default: 1.5)")
        parser.add_argument("--r-tilt", type=float, default=80.0, help="LQR penalty on tilt wx, wy (default: 80.0)")
        parser.add_argument("--r-yaw", type=float, default=5.0, help="LQR penalty on in-plane yaw wz (default: 5.0)")
        # LQG Extended Kalman Filter (EKF) Tuning
        parser.add_argument("--q-ekf-e", type=float, default=1e-4, help="EKF process noise on feature error (default: 1e-4)")
        parser.add_argument("--q-ekf-b-trans", type=float, default=1e-3, help="EKF process noise on translation velocity bias (default: 1e-3)")
        parser.add_argument("--q-ekf-b-rot", type=float, default=1e-3, help="EKF process noise on rotation velocity bias (default: 1e-3)")
        parser.add_argument("--r-ekf-pixel", type=float, default=1.0, help="EKF feature measurement noise in pixels (default: 1.0)")
        parser.add_argument("--k-bias", type=float, default=0.8, help="LQG velocity disturbance bias cancellation gain (default: 0.8)")
        parser.add_argument("--no-lyapunov-clf", dest="lyapunov_clf", action="store_false", default=True, help="Disable Direct Lyapunov CLF supervisor over LQG (default: enabled)")
        parser.add_argument("--clf-gamma", type=float, default=0.8, help="Direct Lyapunov CLF minimum decay rate parameter, 1/s (default: 0.8)")
        # Observer-based (ESO) IBVS control tuning
        parser.add_argument("--lambda0", type=float, default=1.2, help="ESO/LQR/LQG convergence gain near zero error, 1/s (default: 1.2)")
        parser.add_argument("--lambda-inf", type=float, default=0.5, help="Convergence gain at large error, 1/s (default: 0.5)")
        parser.add_argument("--lambda-slope", type=float, default=15.0, help="Adaptive gain slope at zero error (default: 15.0)")
        parser.add_argument("--observer-bw", type=float, default=6.0, help="Extended State Observer bandwidth, rad/s (default: 6.0)")
        parser.add_argument("--dob-gain", type=float, default=0.0, help="Disturbance compensation gain 0..1 (default: 0.0 = pure proportional IBVS, >0 = ESO disturbance rejection)")
        parser.add_argument("--actuator-tau", type=float, default=0.10, help="CDPR response lag model time constant, s (default: 0.10)")
        parser.add_argument("--max-lin-accel", type=float, default=80.0, help="Command slew limit, mm/s^2 (default: 80)")
        parser.add_argument("--max-ang-accel", type=float, default=40.0, help="Command slew limit, deg/s^2 (default: 40)")
        # Latency compensation & terminal alignment
        parser.add_argument("--camera-latency", type=float, default=33.0, help="Exposure + readout latency before the frame timestamp, ms (default: 33)")
        parser.add_argument("--link-latency", type=float, default=15.0, help="UDP + host loop dead time ahead of the CDPR lag, ms (default: 15)")
        parser.add_argument("--align-done", type=float, default=2.2, help="Per-axis alignment deadband (+/- mm) to commit to petal slide-in (default: 2.2)")
        parser.add_argument("--yaw-tol", type=float, default=1.5, help="Relative yaw/pitch (PnP) that triggers ALIGN_YAW/PITCH, deg (default: 1.5)")
        parser.add_argument("--align-pitch", dest="align_pitch", action="store_true", default=True, help="Enable relative pitch alignment from PnP (default: True)")
        parser.add_argument("--no-align-pitch", dest="align_pitch", action="store_false", help="Disable pitch alignment")
        parser.add_argument("--align-roll", dest="align_roll", action="store_true", default=False, help="Enable relative roll alignment from PnP (default: False)")
        parser.add_argument("--no-align-roll", dest="align_roll", action="store_false", help="Disable roll alignment")
        parser.add_argument("--cam-yaw-offset", type=float, default=0.0, help="HUD yaw (Y:) reading at a verified flush mate, deg (default: 0)")
        parser.add_argument("--cam-pitch-offset", type=float, default=0.0, help="HUD pitch (P:) reading at a verified flush mate, deg (default: 0)")
        parser.add_argument("--max-yaw", type=float, default=10.0, help="Attitude limit on yaw, deg (default: 10.0)")
        parser.add_argument("--max-tilt", type=float, default=10.0, help="Attitude limit on roll / pitch, deg (default: 10.0)")
        parser.add_argument("--att-dock-tol", type=float, default=None, help="Max relative yaw / pitch to confirm docking, deg (default: same as --att-tol)")
        parser.add_argument("--att-tol", type=float, default=None, help="Attitude tolerance, deg (default: 2.0 for AXIS, 3.0 for IBVS laws)")
        parser.add_argument("--att-done", type=float, default=None, help="Yaw / pitch alignment completes below this, deg (default: att-tol / 2)")
        parser.add_argument("--att-max-time", type=float, default=6.0, help="Max rotation time per attitude attempt before accepting it as-is, s (default: 6.0)")
        parser.add_argument("--att-max-attempts", type=int, default=2, help="Attitude alignment attempts per axis before accepting it as-is (default: 2)")
        parser.add_argument("--ring-outer-mm", type=float, default=90.0, help="Docking collar outer diameter, mm (default: 90.0)")
        parser.add_argument("--ring-inner-mm", type=float, default=80.0, help="Docking collar inner bore diameter, mm (default: 80.0)")
        parser.add_argument("--petal-height-mm", type=float, default=20.0, help="Guiding petal height, mm (default: 20.0)")
        parser.add_argument("--petal-angle-deg", type=float, default=45.0, help="Inward guiding petal fold angle, deg (default: 45.0)")
        parser.add_argument("--port-offset-x", type=float, default=-2.6, help="Camera X offset of the EE port axis measured at hard mate, mm (default: -2.6)")
        parser.add_argument("--port-offset-y", type=float, default=-1.0, help="Camera Y offset of the EE port axis measured at hard mate, mm (default: -1.0)")
        return parser

    @classmethod
    def from_cli(cls, argv: Optional[Sequence[str]] = None) -> "FCCRunnerConfig":
        """Parse CLI arguments into an FCCRunnerConfig instance."""
        args = cls.build_arg_parser().parse_args(argv)
        if args.standoff_tol is None:
            args.standoff_tol = 5.0
        if args.att_tol is None:
            args.att_tol = 2.0 if str(args.control_law).upper() == "AXIS" else 3.0
        return cls(**vars(args))


class FCCFlightLogger:
    """Line-buffered CSV flight telemetry recorder for Jetson FCC runs."""

    COLUMNS = [
        "time_s", "mode", "target_detected", "confidence",
        "tracking_error_px", "standoff_z_mm", "standoff_target_mm",
        "standoff_in_tol", "docked",
        "dist_x_mm", "dist_y_mm", "dist_z_mm", "dist_3d_mm",
        "cmd_vx_mmps", "cmd_vy_mmps", "cmd_vz_mmps",
        "cmd_wx_dps", "cmd_wy_dps", "cmd_wz_dps",
        "rtt_ms", "host_docking_state",
        "ctrl_lambda", "dist_norm", "obs_innovation", "track_scale",
        "guidance_phase", "yaw_rel_deg", "pitch_rel_deg", "roll_rel_deg",
        "z_pred_mm", "meas_age_ms",
        "hard_stop", "host_workspace_limited",
    ]

    def __init__(self, log_dir: Optional[str] = None, default_standoff_mm: float = 73.0):
        self.log_dir = log_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        self.default_standoff_mm = float(default_standoff_mm)
        self._file = None
        self._writer = None
        self.filepath: Optional[str] = None

    def start(self) -> bool:
        """Create timestamped CSV log file and write header."""
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            self.filepath = os.path.join(
                self.log_dir, f"fcc_flight_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
            self._file = open(self.filepath, "w", newline="", buffering=1)
            self._writer = csv.writer(self._file)
            self._writer.writerow(self.COLUMNS)
            print(f"[Init] FCC CSV flight logging active -> {self.filepath}")
            return True
        except Exception as log_err:
            print(f"[Init] Warning: Could not initialize CSV logger: {log_err}")
            self._file = None
            self._writer = None
            return False

    def log_row(
        self,
        t_start: float,
        mode: str,
        detection: Dict[str, Any],
        debug_info: Dict[str, Any],
        dx_m: float,
        dy_m: float,
        dz_m: float,
        d3_m: float,
        twist_cmd: np.ndarray,
        rtt: float,
        host_docking_state: str,
        host_workspace_limited: bool,
    ) -> None:
        """Append one telemetry sample to the active CSV log."""
        if not self._writer or not self._file:
            return
        try:
            self._writer.writerow([
                f"{t_start:.4f}",
                mode,
                "1" if detection["detected"] else "0",
                f"{detection['confidence']:.3f}",
                f"{debug_info.get('tracking_error_px', 0.0):.2f}",
                f"{debug_info.get('standoff_z_mm', 0.0):.1f}",
                f"{debug_info.get('standoff_target_mm', self.default_standoff_mm):.1f}",
                "1" if debug_info.get("standoff_in_tolerance", False) else "0",
                "1" if debug_info.get("docked", False) else "0",
                f"{dx_m:.1f}", f"{dy_m:.1f}", f"{dz_m:.1f}", f"{d3_m:.1f}",
                f"{twist_cmd[0] * 1000.0:.2f}",
                f"{twist_cmd[1] * 1000.0:.2f}",
                f"{twist_cmd[2] * 1000.0:.2f}",
                f"{twist_cmd[3]:.2f}", f"{twist_cmd[4]:.2f}", f"{twist_cmd[5]:.2f}",
                f"{rtt:.1f}",
                host_docking_state,
                f"{debug_info.get('ctrl_lambda', 0.0):.3f}",
                f"{debug_info.get('disturbance_norm', 0.0):.5f}",
                f"{debug_info.get('observer_innovation', 0.0):.5f}",
                debug_info.get("track_scale", ""),
                debug_info.get("guidance_phase", ""),
                "" if debug_info.get("yaw_rel_deg") is None else f"{debug_info['yaw_rel_deg']:.2f}",
                "" if debug_info.get("pitch_rel_deg") is None else f"{debug_info['pitch_rel_deg']:.2f}",
                "" if debug_info.get("roll_rel_deg") is None else f"{debug_info['roll_rel_deg']:.2f}",
                f"{debug_info.get('z_pred_mm', 0.0):.1f}",
                f"{debug_info.get('measurement_age_ms', 0.0):.1f}",
                "1" if debug_info.get("hard_stop", False) else "0",
                "1" if host_workspace_limited else "0",
            ])
        except Exception:
            pass

    def close(self) -> None:
        """Flush and close the active CSV file handle."""
        if self._file:
            try:
                self._file.flush()
                self._file.close()
                print("[FCC] Flight CSV log saved.")
            except Exception:
                pass
            finally:
                self._file = None
                self._writer = None


class FCCHUDRenderer:
    """Composes diagnostic telemetry banners and overlays on annotated camera frames."""

    DOCKING_STATE_COLORS = {
        "SEARCHING": (0, 200, 255),
        "ACQUIRING": (0, 165, 255),
        "TRACKING": (255, 200, 0),
        "DOCKED": (0, 255, 0),
    }

    def __init__(self, standoff_mm: float = 73.0, standoff_tol_mm: float = 5.0):
        self.standoff_mm = float(standoff_mm)
        self.standoff_tol_mm = float(standoff_tol_mm)

    def render(
        self,
        detection: Dict[str, Any],
        debug_info: Dict[str, Any],
        vision_status: Dict[str, Any],
        controller: IBVSControllerNode,
        twist_cmd: np.ndarray,
        dx_m: float,
        dy_m: float,
        dz_m: float,
        healthy: bool,
        telem: Dict[str, Any],
        rtt: float,
        host_docking_state: str,
        host_workspace_limited: bool,
        host_cable_hold: bool,
    ) -> np.ndarray:
        """Render full FCC telemetry HUD onto the annotated detection frame."""
        hud = detection["annotated_frame"]
        frame_h, frame_w = hud.shape[:2]

        # 1. Status top banner
        color = (0, 255, 0) if controller.current_mode == "IBVS_ACTIVE" else (0, 200, 255)
        if controller.current_mode == "ESTOP":
            color = (0, 0, 255)
        cv2.rectangle(hud, (0, 0), (frame_w, 40), (15, 15, 15), -1)
        cv2.putText(
            hud, f"MODE: {controller.current_mode} [{controller.control_law}]",
            (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
        )

        dock_err = vision_status["tracking_error_px"]
        n_board = len(detection.get("board_detections", []))
        tag_str = f" ({1 + n_board} tags)" if detection.get("inner_detected") and n_board > 0 else ""
        tgt_status = f"LOCKED{tag_str}" if detection["detected"] else "NOT IN FOV (HOLDING)"
        tgt_color = (0, 255, 0) if detection["detected"] else (0, 165, 255)
        cv2.putText(
            hud, f"Target: {tgt_status} | Err: {dock_err:.1f}px | RTT: {rtt:.1f}ms",
            (320, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tgt_color, 1,
        )

        # 2. CDPR Telemetry Status Bar
        if healthy and telem:
            docking_state = telem.get("docking_state", "")
            mcu_ok = telem.get("mcu_connected", False)
            actual_pose = telem.get("actual_pose", {})
            tensions = telem.get("cable_tensions_n", [])
            ds_color = self.DOCKING_STATE_COLORS.get(docking_state, (200, 200, 200))

            cv2.rectangle(hud, (0, 40), (frame_w, 72), (20, 20, 20), -1)
            cv2.putText(hud, f"CDPR: {docking_state}", (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ds_color, 2)

            px = actual_pose.get("x_m", 0.0) * 1000.0
            py = actual_pose.get("y_m", 0.0) * 1000.0
            pz = actual_pose.get("z_m", 0.0) * 1000.0
            r_deg = actual_pose.get("roll_deg", 0.0)
            p_deg = actual_pose.get("pitch_deg", 0.0)
            y_deg = actual_pose.get("yaw_deg", 0.0)
            mcu_str = "MCU:OK" if mcu_ok else "MCU:OFF"
            cv2.putText(
                hud,
                f"Pos: [{px:+.0f},{py:+.0f},{pz:+.0f}]mm | "
                f"Att: [{r_deg:+.0f},{p_deg:+.0f},{y_deg:+.0f}]deg | {mcu_str}",
                (220, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1,
            )

            if tensions and len(tensions) >= 8:
                bar_x0 = frame_w - 180
                for ti, t_val in enumerate(tensions[:8]):
                    bar_h = int(max(1, min(20, t_val * 0.4)))
                    bar_color = (0, 255, 0) if t_val < 40 else (0, 200, 255)
                    cv2.rectangle(
                        hud,
                        (bar_x0 + ti * 20, 70 - bar_h),
                        (bar_x0 + ti * 20 + 14, 70),
                        bar_color, -1,
                    )

        # 3. Distance Vector & Docking Banner
        is_dock = bool(debug_info.get("docked", False)) or (healthy and host_docking_state == "DOCKED")
        in_tol = debug_info.get("standoff_in_tolerance", False)
        phase_str = debug_info.get("guidance_phase", "")
        d_color = (0, 255, 0) if is_dock else ((0, 255, 200) if in_tol else (0, 220, 255))
        if is_dock:
            dock_badge = " [>>> DOCKED <<<]"
        elif phase_str:
            dock_badge = f" [{phase_str}]"
        elif in_tol:
            dock_badge = f" [IN TOL {self.standoff_mm:.0f}+-{self.standoff_tol_mm:.1f}mm]"
        else:
            dock_badge = ""

        if is_dock:
            cv2.rectangle(hud, (frame_w // 2 - 230, 106), (frame_w // 2 + 230, 146), (18, 55, 24), -1)
            cv2.rectangle(hud, (frame_w // 2 - 230, 106), (frame_w // 2 + 230, 146), (0, 255, 0), 2)
            cv2.putText(
                hud, "DOCKED - ALIGNMENT ACHIEVED",
                (frame_w // 2 - 205, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 255, 0), 2,
            )
        elif str(phase_str).startswith("VERIFYING_DOCK") or (
            healthy and telem and str(telem.get("host_guidance_phase", "")).startswith("VERIFYING_DOCK")
        ):
            ver_label = str(phase_str) if str(phase_str).startswith("VERIFYING_DOCK") else str(telem.get("host_guidance_phase", "")).split(",")[0] + ")"
            cv2.rectangle(hud, (frame_w // 2 - 270, 106), (frame_w // 2 + 270, 146), (48, 42, 14), -1)
            cv2.rectangle(hud, (frame_w // 2 - 270, 106), (frame_w // 2 + 270, 146), (0, 225, 255), 2)
            cv2.putText(
                hud, f"{ver_label} - HOLDING STILL",
                (frame_w // 2 - 252, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 225, 255), 2,
            )

        cv2.rectangle(hud, (0, 72), (frame_w, 98), (18, 18, 18), -1)
        if detection["detected"]:
            lat_mm = float(np.hypot(dx_m, dy_m))
            yaw_rel = debug_info.get("yaw_rel_deg")
            pitch_rel = debug_info.get("pitch_rel_deg")
            roll_rel = debug_info.get("roll_rel_deg")
            att_str = ""
            if yaw_rel is not None:
                att_str += f" | Y:{yaw_rel:+4.1f}{'' if debug_info.get('yaw_trusted') else '?'}d"
            if pitch_rel is not None:
                att_str += f" | P:{pitch_rel:+4.1f}d"
            if roll_rel is not None:
                att_str += f" | R:{roll_rel:+4.1f}d"
            if debug_info.get("att_settled"):
                att_str += f" | ACCEPTED {'/'.join(debug_info['att_settled'])}"
            host_phase_hud = str(telem.get("host_guidance_phase", "")) if (healthy and telem) else ""
            if host_cable_hold:
                ws_str = (
                    f" | WINCH M{telem.get('cable_hold_motor', 0)} STALLED "
                    f"{telem.get('cable_hold_mm', 0.0):+.1f}mm - FWD BLOCKED"
                )
            elif host_workspace_limited:
                ws_str = (
                    " | CENTERING ENVELOPE"
                    if "ENVELOPE_RECOVERY" in host_phase_hud
                    else " | HOST WORKSPACE LIMIT"
                )
            else:
                ws_str = ""
            cv2.putText(
                hud,
                f"DIST VEC: [X:{dx_m:+5.1f}, Y:{dy_m:+5.1f}, Z:{dz_m:5.1f}] mm | "
                f"LAT:{lat_mm:4.1f}mm{att_str}{dock_badge}{ws_str}",
                (15, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.48, d_color, 1,
            )
        else:
            cv2.putText(
                hud,
                "TARGET NOT IN FOV -- ZERO VELOCITY COMMANDED (HOLDING STATIONARY)",
                (15, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 1,
            )

        # 4. Velocity command bottom bar
        vx_mm = twist_cmd[0] * 1000.0
        vy_mm = twist_cmd[1] * 1000.0
        vz_mm = twist_cmd[2] * 1000.0
        wx, wy, wz = twist_cmd[3], twist_cmd[4], twist_cmd[5]

        cv2.rectangle(hud, (0, frame_h - 45), (frame_w, frame_h), (15, 15, 15), -1)
        cv2.putText(
            hud,
            f"Cmd Lin: [{vx_mm:+5.1f}, {vy_mm:+5.1f}, {vz_mm:+5.1f}] mm/s | "
            f"Cmd Ang: [{wx:+4.1f}, {wy:+4.1f}, {wz:+4.1f}] d/s",
            (15, frame_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1,
        )
        ctrl_name = controller.control_law
        if ctrl_name == "LQG":
            b_norm_mm = debug_info.get("bias_trans_norm_mmps", 0.0)
            b_rot_dps = debug_info.get("bias_rot_norm_degps", 0.0)
            clf_str = (
                "+CLF*" if debug_info.get("lyapunov_projected", False)
                else ("+CLF" if debug_info.get("lyapunov_clf_active", False) else "")
            )
            hud_color = (120, 230, 255) if debug_info.get("lyapunov_projected", False) else (180, 255, 180)
            cv2.putText(
                hud,
                f"LQG{clf_str} | lam {debug_info.get('ctrl_lambda', 0.0):.2f} | b:{b_norm_mm:.1f}/{b_rot_dps:.1f}",
                (frame_w - 430, frame_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud_color, 1,
            )
        elif ctrl_name == "LQR":
            cv2.putText(
                hud,
                f"LQR | lam {debug_info.get('ctrl_lambda', 0.0):.2f} | Q={controller.q_img:.0f}",
                (frame_w - 280, frame_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 180), 1,
            )
        elif ctrl_name == "AXIS":
            clf_tag = (
                "+CLF*" if debug_info.get("lyapunov_projected", False)
                else ("+CLF" if debug_info.get("lyapunov_clf_active", False) else "")
            )
            b_mm = debug_info.get("bias_trans_norm_mmps", 0.0)
            axis_str = (
                f"AXIS LQG{clf_tag} | b:{b_mm:.1f}mm/s | "
                f"funnel {debug_info.get('petal_funnel_mm', 0.0):.1f}mm | "
                f"{'CONTACT' if debug_info.get('contact') else 'ret ' + str(debug_info.get('stall_retries', 0))}"
            )
            axis_color = (0, 255, 0) if debug_info.get("contact") else (
                (120, 230, 255) if debug_info.get("lyapunov_projected", False) else (180, 255, 180)
            )
            cv2.putText(hud, axis_str, (frame_w - 460, frame_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.47, axis_color, 1)
        elif "ctrl_lambda" in debug_info:
            cv2.putText(
                hud,
                f"ESO | lam {debug_info['ctrl_lambda']:.2f} | |d| {debug_info.get('disturbance_norm', 0.0):.3f}",
                (frame_w - 300, frame_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1,
            )

        return hud


class FCCRunnerApplication:
    """Main object-oriented Flight Control Computer runtime orchestrator."""

    # Host `status` strings that mean the host is NOT executing the FCC twist
    HOST_IDLE_STATES = (
        "IDLE", "STANDBY", "ESTOP", "ESTOP_ENGAGED", "CALIBRATED", "HOMING", "MANUAL", "DOCKED", "BLOCKED",
        "WATCHDOG_SAFE_HOVER", "HOLDING_POSITION", "LANDING", "RESTING_ON_FLOOR", "READY_AT_ORIGIN",
    )

    def __init__(self, config: FCCRunnerConfig):
        self.config = config
        self.camera: Optional[ThreadedCamera] = None
        self.detector: Optional[DockingTargetDetector] = None
        self.controller: Optional[IBVSControllerNode] = None
        self.comms: Optional[FCCCommsClient] = None
        self.web_server: Optional[WebStreamServer] = None
        self.logger: Optional[FCCFlightLogger] = None
        self.hud_renderer = FCCHUDRenderer(
            standoff_mm=config.standoff,
            standoff_tol_mm=config.standoff_tol,
        )

        # Runtime loop state
        self.estop_active: bool = False
        self.docked_voice_played: bool = False
        self.last_frame_ts: Optional[float] = None
        self.prev_loop_time: float = time.time()
        self.host_workspace_limited: bool = False
        self.host_cable_hold: bool = False
        self.last_seen_host_state: str = ""

    def _resolve_calib_path(self) -> Optional[str]:
        calib_path = self.config.calib
        if calib_path and not os.path.isabs(calib_path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            candidate_path = os.path.join(script_dir, calib_path)
            if os.path.exists(candidate_path):
                calib_path = candidate_path
        return calib_path if (calib_path and os.path.exists(calib_path)) else None

    def initialize(self) -> bool:
        """Initialize camera, detector, IBVS controller, comms, web stream, and CSV logger."""
        cfg = self.config
        print("=" * 70)
        print("GRAVITAS FLIGHT CONTROL COMPUTER (FCC) - JETSON ORIN NANO")
        print(f"Hierarchical Image-Based Visual Servoing Autonomous Docking [{cfg.target_type.upper()}]")
        print(
            f"Camera Orientation: "
            f"{'UPSIDE-DOWN (180 deg rotation applied before vision processing)' if cfg.flip_180 else 'NORMAL UPRIGHT'}"
        )
        print("=" * 70)

        # 1. Camera Stream
        print(f"[Init] Starting camera stream on device {cfg.device} ({cfg.width}x{cfg.height} @ {int(cfg.rate)} FPS MJPG)...")
        self.camera = ThreadedCamera(
            device_id=cfg.device,
            width=cfg.width,
            height=cfg.height,
            fps=int(cfg.rate),
            calibration_file=self._resolve_calib_path(),
            flip_180=cfg.flip_180,
        )
        if not self.camera.start():
            print("[Init] Error: Failed to open camera. Exiting.")
            return False

        # 2. Hierarchical Feature Detector
        print(
            f"[Init] Initializing target detector ({cfg.target_type.upper()}: "
            f"Outer {cfg.outer_size * 1000:.0f} mm, Inner {cfg.inner_size * 1000:.0f} mm)..."
        )
        self.detector = DockingTargetDetector(
            camera_matrix=self.camera.camera_matrix,
            dist_coeffs=self.camera.dist_coeffs,
            target_type=cfg.target_type,
            outer_size_m=cfg.outer_size,
            inner_size_m=cfg.inner_size,
            target_id=1,
        )

        # 3. Guidance Controller
        print(f"[Init] Initializing Guidance Controller ({cfg.control_law.upper()})...")
        if cfg.control_law.upper() == "AXIS":
            self.controller = AxisDockingController(
                camera_matrix=self.camera.camera_matrix,
                target_type=cfg.target_type,
                outer_size_m=cfg.outer_size,
                inner_size_m=cfg.inner_size,
                standoff_depth_m=cfg.standoff / 1000.0,
                standoff_tolerance_m=cfg.standoff_tol / 1000.0,
                port_offset_mm=(cfg.port_offset_x, cfg.port_offset_y),
                yaw_offset_deg=cfg.cam_yaw_offset,
                pitch_offset_deg=cfg.cam_pitch_offset,
                lateral_tol_mm=cfg.lateral_tol,
                lateral_hold_mm=cfg.lateral_hold,
                petal_height_mm=cfg.petal_height_mm,
                petal_angle_deg=cfg.petal_angle_deg,
                q_img=cfg.q_img,
                r_trans=cfg.r_trans,
                k_bias=min(cfg.k_bias, 0.70),
                lyapunov_clf=cfg.lyapunov_clf,
                clf_gamma=cfg.clf_gamma,
                enable_att_align=cfg.axis_align_att,
                att_tol_deg=cfg.att_tol,
                att_dock_tol_deg=cfg.att_dock_tol if cfg.att_dock_tol is not None else 3.0,
                att_window_m=cfg.att_window_mm / 1000.0,
                att_max_time_s=cfg.att_max_time,
                align_pitch=cfg.align_pitch,
                align_roll=cfg.align_roll,
                stall_push_mm=cfg.stall_push_mm,
                max_push_mm=cfg.max_push_mm,
                max_contact_retries=cfg.contact_retries,
                dock_verify_time_s=cfg.dock_verify_s,
                max_lin_accel_mps2=cfg.max_lin_accel / 1000.0,
                max_ang_accel_degps2=cfg.max_ang_accel,
                max_yaw_deg=min(cfg.max_yaw, 3.0),
                max_tilt_deg=min(cfg.max_tilt, 3.0),
                camera_latency_s=cfg.camera_latency / 1000.0,
                link_latency_s=cfg.link_latency / 1000.0,
                actuator_tau_s=cfg.actuator_tau,
            )
        else:
          self.controller = IBVSControllerNode(
              camera_matrix=self.camera.camera_matrix,
              target_type=cfg.target_type,
              outer_size_m=cfg.outer_size,
              inner_size_m=cfg.inner_size,
              standoff_depth_m=cfg.standoff / 1000.0,
              standoff_tolerance_m=cfg.standoff_tol / 1000.0,
              docking_err_threshold_px=cfg.docking_err_tol,
              lateral_tol_mm=cfg.lateral_tol,
              lateral_hold_mm=cfg.lateral_hold,
              lateral_abort_mm=cfg.lateral_abort,
              lateral_assist_gain=cfg.lateral_gain,
              sequential_1dof=cfg.sequential_1dof,
              control_law=cfg.control_law,
              q_img=cfg.q_img,
              r_trans=cfg.r_trans,
              r_depth=cfg.r_depth,
              r_tilt=cfg.r_tilt,
              r_yaw=cfg.r_yaw,
              q_ekf_e=cfg.q_ekf_e,
              q_ekf_b_trans=cfg.q_ekf_b_trans,
              q_ekf_b_rot=cfg.q_ekf_b_rot,
              r_ekf_pixel=cfg.r_ekf_pixel,
              k_bias=cfg.k_bias,
              lyapunov_clf=cfg.lyapunov_clf,
              clf_gamma=cfg.clf_gamma,
              lambda_0=cfg.lambda0,
              lambda_inf=cfg.lambda_inf,
              lambda_slope=cfg.lambda_slope,
              observer_bandwidth=cfg.observer_bw,
              dob_gain=cfg.dob_gain,
              actuator_tau_s=cfg.actuator_tau,
              max_lin_accel_mps2=cfg.max_lin_accel / 1000.0,
              max_ang_accel_degps2=cfg.max_ang_accel,
              camera_latency_s=cfg.camera_latency / 1000.0,
              link_latency_s=cfg.link_latency / 1000.0,
              align_done_mm=cfg.align_done,
              yaw_tol_deg=cfg.yaw_tol,
              max_yaw_deg=cfg.max_yaw,
              max_tilt_deg=cfg.max_tilt,
              align_pitch=cfg.align_pitch,
              align_roll=cfg.align_roll,
              yaw_offset_deg=cfg.cam_yaw_offset,
              pitch_offset_deg=cfg.cam_pitch_offset,
              att_dock_tol_deg=cfg.att_dock_tol,
              att_tol_deg=cfg.att_tol,
              att_done_deg=cfg.att_done,
              att_max_time_s=cfg.att_max_time,
              att_max_attempts=cfg.att_max_attempts,
              port_offset_mm=(cfg.port_offset_x, cfg.port_offset_y),
              ring_outer_diam_mm=cfg.ring_outer_mm,
              ring_inner_diam_mm=cfg.ring_inner_mm,
              petal_height_mm=cfg.petal_height_mm,
              petal_angle_deg=cfg.petal_angle_deg,
              dock_verify_time_s=cfg.dock_verify_s,
          )
        print(
            f"[Init] Docking Rig CAD: {cfg.ring_outer_mm:.0f}mm OD / {cfg.ring_inner_mm:.0f}mm ID, "
            f"3x {cfg.petal_height_mm:.0f}mm petals @ {cfg.petal_angle_deg:.0f} deg inward | "
            f"Slide-in tol: +-{cfg.align_done:.1f}mm"
        )
        print(
            f"[Init] Sequential 1-DOF Guidance: "
            f"{'ENABLED (Sideways -> Vertical -> Yaw -> Forward Dock)' if cfg.sequential_1dof else 'DISABLED (Coupled 6-DOF)'}"
        )
        if cfg.control_law.upper() == "LQG":
            clf_tag = f" + Direct Lyapunov CLF (gamma={cfg.clf_gamma})" if cfg.lyapunov_clf else " (CLF OFF)"
            print(
                f"[Init] Control Law: LQG{clf_tag} "
                f"(EKF state + bias walk: q_e={cfg.q_ekf_e}, q_b={cfg.q_ekf_b_trans}, "
                f"k_bias={cfg.k_bias}, r_tilt={cfg.r_tilt})"
            )
        else:
            print(
                f"[Init] Control Law: {cfg.control_law.upper()} "
                f"(q_img={cfg.q_img}, r_tilt={cfg.r_tilt}, r_trans={cfg.r_trans})"
            )

        # 4. UDP + UART DMA Comms Client
        print(f"[Init] Initializing UDP telemetry link to {cfg.host_ip}:{cfg.host_port}...")
        self.comms = FCCCommsClient(
            host_ip=cfg.host_ip,
            host_port=cfg.host_port,
            bind_port=5006,
            serial_port=cfg.serial_port,
        )
        if not self.comms.start():
            print("[Init] Warning: UDP communication failed to initialize.")

        # 5. Web Streaming Monitor
        if cfg.web:
            self.web_server = WebStreamServer(
                port=cfg.web_port,
                title="GRAVITAS FCC Autonomous Flight Monitor",
            )
            if not self.web_server.start():
                print(f"[Init] Warning: Could not bind web streaming server on port {cfg.web_port}.")

        # 6. CSV Flight Logger
        if cfg.log_csv:
            self.logger = FCCFlightLogger(default_standoff_mm=cfg.standoff)
            self.logger.start()

        self._print_controls_banner()
        return True

    @staticmethod
    def _print_controls_banner() -> None:
        print("\n" + "=" * 70)
        print("CONTROLLER KEYBOARD COMMANDS:")
        print(" [H] : START_HOMING (Lift satellite to center origin 0,0,0)")
        print(" [A] : IBVS_ACTIVE (Engage closed-loop visual servoing)")
        print(" [P] : HOLD_POSE (Freeze platform at current coordinates)")
        print(" [L] : RETURN_TO_FLOOR (Land satellite back on rig bed)")
        print(" [E] : ESTOP (Instant hardware emergency stop)")
        print(" [Q] : Quit FCC software")
        print("=" * 70 + "\n")

    def _build_status_flag(self, detection: Dict[str, Any], debug_info: Dict[str, Any]) -> int:
        status_flag = 0
        if detection["detected"]:
            status_flag |= 0x01
        if not detection.get("fov_truncated", False) and detection.get("outer_detected", False):
            status_flag |= 0x02
        if detection.get("inner_detected", False):
            status_flag |= 0x04
        if debug_info.get("track_scale") == "BLENDED":
            status_flag |= 0x08
        if debug_info.get("docked", False):
            status_flag |= 0x10
        if detection.get("fov_truncated", False):
            status_flag |= 0x20
        if self.controller and self.controller.current_mode == "IBVS_ACTIVE":
            status_flag |= 0x40
        if self.estop_active:
            status_flag |= 0x80
        return status_flag

    def _sync_host_telemetry(
        self,
        detection: Dict[str, Any],
        healthy: bool,
        telem: Dict[str, Any],
    ) -> str:
        """Synchronize FCC operating mode and actuation feedback with host PC telemetry."""
        assert self.controller is not None
        host_docking_state = ""
        if healthy and telem:
            host_docking_state = telem.get("docking_state", "")
            cdpr_status = telem.get("status", "")
            cmd_mode = telem.get("cmd_mode", "")

            if (
                host_docking_state in ("TRACKING", "ACQUIRING")
                or cdpr_status in ("IBVS_DOCKING", "TRACKING", "IBVS_TRACKING")
                or cmd_mode == "IBVS_ACTIVE"
            ):
                self.docked_voice_played = False
                if self.controller.current_mode not in ("IBVS_ACTIVE", "ESTOP") and not self.controller.is_docked:
                    print(f"\n[FCC] >>> Host commanded {host_docking_state or cdpr_status} -> Engaging IBVS_ACTIVE <<<\n")
                    self.controller.set_mode("IBVS_ACTIVE")
            elif host_docking_state == "DOCKED" or cdpr_status == "DOCKED":
                self.controller.is_docked = True
                if self.controller.current_mode == "IBVS_ACTIVE":
                    print("\n[FCC] >>> Host reported DOCKED -> Switching to HOLD_POSE <<<\n")
                    self.controller.set_mode("HOLD_POSE")
                if not self.docked_voice_played:
                    self.docked_voice_played = True
                    DockedAudioNotifier.play()
            elif (
                cdpr_status in ("IDLE", "STANDBY", "ESTOP", "CALIBRATED", "HOMING", "MANUAL")
                or host_docking_state == "IDLE"
            ) and self.controller.current_mode in ("IBVS_ACTIVE", "HOLD_POSE"):
                self.controller.is_docked = False
                self.docked_voice_played = False
                if self.controller.current_mode == "IBVS_ACTIVE":
                    print(f"\n[FCC] >>> Host in {cdpr_status or host_docking_state} -> Dropping to STANDBY <<<\n")
                self.controller.set_mode("STANDBY")

        self.host_workspace_limited = bool(healthy and telem and telem.get("workspace_limited", False))
        self.controller.host_workspace_limited = self.host_workspace_limited
        self.host_cable_hold = bool(healthy and telem and telem.get("cable_hold", False))
        self.controller.host_cable_hold = self.host_cable_hold
        self.controller.host_guidance_phase = str(telem.get("host_guidance_phase", "")) if (healthy and telem) else ""

        if healthy and telem and isinstance(telem.get("actual_pose"), dict):
            ap = telem["actual_pose"]
            if "roll_deg" in ap:
                self.controller.integrated_pose[3] = float(ap["roll_deg"])
            if "pitch_deg" in ap:
                self.controller.integrated_pose[4] = float(ap["pitch_deg"])
            if "yaw_deg" in ap:
                self.controller.integrated_pose[5] = float(ap["yaw_deg"])

        host_tracking = bool(healthy and host_docking_state == "TRACKING")
        if host_tracking and self.last_seen_host_state != "TRACKING" and self.controller.current_mode == "IBVS_ACTIVE":
            self.controller.reset_attitude_budget()
        if healthy and host_docking_state:
            self.last_seen_host_state = host_docking_state

        # Is the host executing our twist right now? Only an EXPLICIT non-tracking report says no.
        # A host that sends no docking_state at all (e.g. one built on CDPRVisionBridge.
        # send_cdpr_telemetry, or a lost return path) must be assumed to execute the commands:
        # calling notify_command_not_applied() every frame restarts the jerk-limited S-curve from
        # rest on every cycle, which caps the output at j_max * dt^2 = 0.44 mm/s and the platform
        # only crawls (see sim_docking_trials.py --no-host-state).
        cdpr_status_now = str(telem.get("status", "")) if (healthy and telem) else ""
        explicit_not_applied = bool(healthy and telem) and (
            (bool(host_docking_state) and host_docking_state != "TRACKING")
            or (not host_docking_state and cdpr_status_now in self.HOST_IDLE_STATES)
        )
        if self.controller.current_mode == "IBVS_ACTIVE" and explicit_not_applied:
            self.controller.notify_command_not_applied()

        if self.config.auto_engage and detection["detected"] and self.controller.current_mode == "STANDBY":
            if not healthy or host_docking_state in ("TRACKING", "ACQUIRING"):
                print("\n[FCC] >>> Target detected with auto-engage enabled -> Engaging IBVS_ACTIVE <<<\n")
                self.controller.set_mode("IBVS_ACTIVE")

        return host_docking_state

    def _handle_gui_key(self, key: int) -> bool:
        """Process OpenCV GUI keyboard shortcut. Returns False to request exit."""
        assert self.controller is not None
        if key in (ord("q"), 27):
            return False
        if key in (ord("h"), ord("H")):
            self.controller.set_mode("START_HOMING")
        elif key in (ord("a"), ord("A")):
            self.controller.set_mode("IBVS_ACTIVE")
        elif key in (ord("p"), ord("P")):
            self.controller.set_mode("HOLD_POSE")
        elif key in (ord("l"), ord("L")):
            self.controller.set_mode("RETURN_TO_FLOOR")
        elif key in (ord("e"), ord("E")):
            self.estop_active = True
            self.controller.set_mode("ESTOP")
            print("\n[FCC] !!! EMERGENCY STOP TRIGGERED !!!\n")
        return True

    def run(self) -> int:
        """Execute main real-time FCC vision + IBVS + telemetry loop."""
        if not self.initialize():
            return 1

        assert self.camera is not None
        assert self.detector is not None
        assert self.controller is not None
        assert self.comms is not None

        loop_dt = 1.0 / max(1.0, float(self.config.rate))
        self.prev_loop_time = time.time()

        try:
            while True:
                t_start = time.time()

                # A. Ingest latest unique camera frame
                ret, frame, frame_ts = self.camera.read()
                if not ret or frame is None or frame_ts == self.last_frame_ts:
                    time.sleep(0.003)
                    continue
                self.last_frame_ts = frame_ts

                # B. Detect target constellation and depth
                detection = self.detector.detect(frame)
                detection["frame_ts"] = frame_ts

                # C. Execute IBVS Guidance Step
                twist_cmd, debug_info = self.controller.compute_control_step(detection, t_start)

                if self.estop_active:
                    twist_cmd = np.zeros(6, dtype=np.float64)

                # If docked condition achieved, automatically zero velocities and hold pose
                if debug_info.get("docked", False):
                    twist_cmd = np.zeros(6, dtype=np.float64)
                    if not self.docked_voice_played:
                        self.docked_voice_played = True
                        print("\n" + "=" * 65)
                        print("  >>> [FCC] DOCKED! DOCKED! DOCKED! -- ALIGNMENT ACHIEVED! <<<")
                        print("  Audible voice alert triggered. Switching to HOLD_POSE.")
                        print("  Zero velocity commanded (All winch motors 1..8 halted).")
                        print("=" * 65 + "\n")
                        DockedAudioNotifier.play()
                    if self.controller.current_mode == "IBVS_ACTIVE":
                        self.controller.set_mode("HOLD_POSE")

                # D. Transmit Command Packet to GRAVITAS Host PC (UDP + Binary UART DMA)
                dx_m = float(debug_info.get("dist_x_mm", detection.get("dist_x_mm", 0.0)))
                dy_m = float(debug_info.get("dist_y_mm", detection.get("dist_y_mm", 0.0)))
                dz_m = float(debug_info.get("dist_z_mm", debug_info.get("standoff_z_mm", detection.get("dist_z_mm", 0.0))))
                d3_m = float(debug_info.get("dist_3d_mm", np.sqrt(dx_m ** 2 + dy_m ** 2 + dz_m ** 2)))

                vision_status = {
                    "target_detected": bool(detection["detected"]),
                    "confidence": round(float(detection["confidence"]), 3),
                    "tracking_error_px": round(float(debug_info.get("tracking_error_px", 0.0)), 2),
                    "standoff_z_mm": round(float(debug_info.get("standoff_z_mm", dz_m)), 1),
                    "standoff_target_mm": round(float(debug_info.get("standoff_target_mm", self.config.standoff)), 1),
                    "standoff_tol_mm": round(float(debug_info.get("standoff_tolerance_mm", self.config.standoff_tol)), 1),
                    "lateral_tol_mm": round(float(self.config.lateral_tol), 1),
                    "standoff_in_tolerance": bool(debug_info.get("standoff_in_tolerance", False)),
                    "docked": bool(debug_info.get("docked", False)),
                    "dist_x_mm": round(dx_m, 1),
                    "dist_y_mm": round(dy_m, 1),
                    "dist_z_mm": round(dz_m, 1),
                    "dist_3d_mm": round(d3_m, 1),
                    "dist_vec_mm": [round(dx_m, 1), round(dy_m, 1), round(dz_m, 1)],
                    "fcc_mode": self.controller.current_mode,
                    "control_law": str(self.config.control_law).upper(),
                    "guidance_phase": str(debug_info.get("guidance_phase", "")),
                    "yaw_rel_deg": None if debug_info.get("yaw_rel_deg") is None else round(float(debug_info["yaw_rel_deg"]), 2),
                    "pitch_rel_deg": None if debug_info.get("pitch_rel_deg") is None else round(float(debug_info["pitch_rel_deg"]), 2),
                    "roll_rel_deg": None if debug_info.get("roll_rel_deg") is None else round(float(debug_info["roll_rel_deg"]), 2),
                    "att_flush": bool(debug_info.get("att_flush", True)),
                    "meas_age_ms": round(float(debug_info.get("measurement_age_ms", 0.0)), 1),
                    "hard_stop": bool(debug_info.get("hard_stop", False)),
                }

                self.comms.send_command(
                    mode=self.controller.current_mode,
                    control_type="TWIST",
                    twist=twist_cmd,
                    pose=None,
                    vision_status=vision_status,
                    estop=self.estop_active,
                )

                status_flag = self._build_status_flag(detection, debug_info)
                wrench_Fu = debug_info.get("wrench_Fu", np.zeros(6))
                standoff_z = float(detection.get("standoff_z", self.config.standoff / 1000.0))
                self.comms.send_binary_telemetry(wrench_Fu, standoff_z, status_flag)

                # E. Ingest Host PC Telemetry & Synchronize Mode
                healthy, telem, rtt = self.comms.get_telemetry()
                host_docking_state = self._sync_host_telemetry(detection, healthy, telem)

                # F. HUD Composition & Web Streaming
                hud = self.hud_renderer.render(
                    detection=detection,
                    debug_info=debug_info,
                    vision_status=vision_status,
                    controller=self.controller,
                    twist_cmd=twist_cmd,
                    dx_m=dx_m,
                    dy_m=dy_m,
                    dz_m=dz_m,
                    healthy=healthy,
                    telem=telem,
                    rtt=rtt,
                    host_docking_state=host_docking_state,
                    host_workspace_limited=self.host_workspace_limited,
                    host_cable_hold=self.host_cable_hold,
                )

                if self.web_server:
                    self.web_server.update_frame(hud)
                    if hasattr(self.web_server, "update_telemetry"):
                        self.web_server.update_telemetry(vision_status)

                is_dock = bool(debug_info.get("docked", False)) or (healthy and host_docking_state == "DOCKED")
                if self.config.enable_gui:
                    cv2.imshow("GRAVITAS FCC HUD", hud)
                    key = cv2.waitKey(1) & 0xFF
                    if not self._handle_gui_key(key):
                        break
                elif int(t_start * 2) != int(self.prev_loop_time * 2):
                    phase_str = debug_info.get("guidance_phase", "N/A")
                    print(
                        f"[FCC] Mode: {self.controller.current_mode:<11} | "
                        f"Phase: {phase_str:<14} | "
                        f"Dist: [{dx_m:+5.1f}, {dy_m:+5.1f}, {dz_m:5.1f}] mm (3D: {d3_m:5.1f}) | "
                        f"Err: {vision_status['tracking_error_px']:>5.1f} px | "
                        f"Docked: {is_dock} | RTT: {rtt:>4.1f} ms"
                    )

                if self.logger:
                    self.logger.log_row(
                        t_start=t_start,
                        mode=self.controller.current_mode,
                        detection=detection,
                        debug_info=debug_info,
                        dx_m=dx_m,
                        dy_m=dy_m,
                        dz_m=dz_m,
                        d3_m=d3_m,
                        twist_cmd=twist_cmd,
                        rtt=rtt,
                        host_docking_state=host_docking_state,
                        host_workspace_limited=self.host_workspace_limited,
                    )

                self.prev_loop_time = t_start
                elapsed = time.time() - t_start
                time.sleep(max(0.0, loop_dt - elapsed))

        except KeyboardInterrupt:
            print("\n[FCC] Exiting on keyboard interrupt...")
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        """Gracefully close logger, web server, communications, and camera."""
        print("[FCC] Shutting down subsystems...")
        if self.logger:
            self.logger.close()
        if self.web_server:
            self.web_server.stop()
        if self.comms:
            self.comms.stop()
        if self.camera:
            self.camera.stop()
        if self.config.enable_gui:
            cv2.destroyAllWindows()
        print("[FCC] System safely halted.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for the GRAVITAS Jetson FCC runner."""
    config = FCCRunnerConfig.from_cli(argv)
    app = FCCRunnerApplication(config)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
