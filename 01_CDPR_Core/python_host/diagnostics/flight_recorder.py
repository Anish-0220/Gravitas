"""
flight_recorder.py  --  CSV Flight Data Recorder for CDPR Hardware Debugging.

Records per-tick telemetry for all 8 motor axes on every control loop iteration.
Each run creates a timestamped CSV file in the logs/ directory.

Columns logged:
    - Timestamp (seconds since recording start)
    - System mode (IDLE / HOMING / MISSION / ESTOP / CALIBRATED)
    - Reference pose (X, Y, Z, Roll, Pitch, Yaw)
    - Simulated pose (X, Y, Z, Roll, Pitch, Yaw)
    - Per-axis (M1..M8): target_mm, measured_mm, error_mm, tension_N, raw_ticks
    - Comms diagnostics: rx_rate_hz, tx_count, rx_count, rx_errors
"""

from __future__ import annotations

import csv
import os
import time
from datetime import datetime
from typing import Optional

import numpy as np


class FlightDataRecorder:
    """
    Append-only CSV logger that captures every control loop iteration.
    Creates a new timestamped file each time recording starts.
    """

    MOTOR_NAMES = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]

    def __init__(self, log_dir: str = "logs") -> None:
        self._log_dir = log_dir
        self._csv_file = None
        self._csv_writer: Optional[csv.writer] = None
        self._start_time: float = 0.0
        self._row_count: int = 0
        self._filepath: str = ""

    @property
    def is_recording(self) -> bool:
        return self._csv_file is not None

    @property
    def filepath(self) -> str:
        return self._filepath

    @property
    def row_count(self) -> int:
        return self._row_count

    def start(self) -> str:
        """Begin a new recording session. Returns the filepath."""
        os.makedirs(self._log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._filepath = os.path.join(self._log_dir, f"flight_{timestamp}.csv")
        self._csv_file = open(self._filepath, "w", newline="", buffering=1)
        self._csv_writer = csv.writer(self._csv_file)
        self._start_time = time.perf_counter()
        self._row_count = 0

        # Build header
        headers = [
            "time_s",
            "mode",
            # Reference (desired) pose
            "ref_x_mm", "ref_y_mm", "ref_z_mm",
            "ref_roll_deg", "ref_pitch_deg", "ref_yaw_deg",
            # Simulated (plant model) pose
            "sim_x_mm", "sim_y_mm", "sim_z_mm",
            "sim_roll_deg", "sim_pitch_deg", "sim_yaw_deg",
        ]
        # Per-motor columns
        for m in self.MOTOR_NAMES:
            headers.extend([
                f"{m}_target_mm",
                f"{m}_measured_mm",
                f"{m}_error_mm",
                f"{m}_tension_N",
                f"{m}_ticks",
            ])
        # Comms diagnostics
        headers.extend([
            "rx_rate_hz", "tx_count", "rx_count", "rx_errors",
        ])
        # IBVS Vision Docking Telemetry
        headers.extend([
            "ibvs_docking_state",
            "ibvs_fcc_mode",
            "ibvs_cmd_mode",
            "ibvs_target_detected",
            "ibvs_confidence",
            "ibvs_tracking_error_px",
            "ibvs_standoff_z_mm",
            "ibvs_docked",
            "ibvs_vx_mms",
            "ibvs_vy_mms",
            "ibvs_vz_mms",
            "ibvs_wx_dps",
            "ibvs_wy_dps",
            "ibvs_wz_dps",
            "ibvs_guidance_phase",
            "ibvs_workspace_limited",
            "ibvs_tension_margin_n",
            "ibvs_dist_x_mm",
            "ibvs_dist_y_mm",
            "ibvs_applied_vx_mms",
            "ibvs_applied_vy_mms",
            "ibvs_applied_vz_mms",
        ])
        self._csv_writer.writerow(headers)
        print(f"[FlightRecorder] Recording started -> {self._filepath}")
        return self._filepath

    def log(
        self,
        mode: str,
        x_desired: np.ndarray,
        sim_position: np.ndarray,
        sim_orientation: np.ndarray,
        tensions: np.ndarray,
        target_lengths: np.ndarray,
        measured_lengths: np.ndarray,
        ticks: np.ndarray,
        comms_diag: dict,
        ibvs_diag: Optional[dict] = None,
    ) -> None:
        """Append one row of telemetry data."""
        if self._csv_writer is None:
            return

        t = time.perf_counter() - self._start_time

        row = [
            f"{t:.4f}",
            mode,
            # Reference pose (mm, deg)
            f"{x_desired[0]*1000:.2f}", f"{x_desired[1]*1000:.2f}", f"{x_desired[2]*1000:.2f}",
            f"{np.degrees(x_desired[3]):.2f}", f"{np.degrees(x_desired[4]):.2f}", f"{np.degrees(x_desired[5]):.2f}",
            # Simulated pose (mm, deg)
            f"{sim_position[0]*1000:.2f}", f"{sim_position[1]*1000:.2f}", f"{sim_position[2]*1000:.2f}",
            f"{np.degrees(sim_orientation[0]):.2f}", f"{np.degrees(sim_orientation[1]):.2f}", f"{np.degrees(sim_orientation[2]):.2f}",
        ]

        # Per-motor data
        target_mm = target_lengths * 1000.0
        measured_mm = measured_lengths * 1000.0
        error_mm = target_mm - measured_mm

        for i in range(8):
            row.extend([
                f"{target_mm[i]:.2f}",
                f"{measured_mm[i]:.2f}",
                f"{error_mm[i]:.2f}",
                f"{tensions[i]:.2f}",
                f"{int(ticks[i])}",
            ])

        # Comms
        row.extend([
            f"{comms_diag.get('rx_rate_hz', 0.0):.1f}",
            f"{comms_diag.get('tx_count', 0)}",
            f"{comms_diag.get('rx_count', 0)}",
            f"{comms_diag.get('rx_errors', 0)}",
        ])

        # IBVS Vision Docking telemetry
        if ibvs_diag is not None:
            twist = ibvs_diag.get("twist", np.zeros(6))
            applied = ibvs_diag.get("applied_twist", twist)
            margin_n = ibvs_diag.get("tension_margin_n", None)
            row.extend([
                str(ibvs_diag.get("docking_state", "")),
                str(ibvs_diag.get("fcc_mode", "")),
                str(ibvs_diag.get("cmd_mode", "")),
                "1" if ibvs_diag.get("target_detected", False) else "0",
                f"{float(ibvs_diag.get('confidence', 0.0)):.2f}",
                f"{float(ibvs_diag.get('tracking_error_px', 0.0)):.2f}",
                f"{float(ibvs_diag.get('standoff_z_mm', 0.0)):.1f}",
                "1" if ibvs_diag.get("docked", False) else "0",
                f"{float(twist[0]) * 1000.0:.2f}",
                f"{float(twist[1]) * 1000.0:.2f}",
                f"{float(twist[2]) * 1000.0:.2f}",
                f"{float(twist[3]):.2f}",
                f"{float(twist[4]):.2f}",
                f"{float(twist[5]):.2f}",
                str(ibvs_diag.get("guidance_phase", "")),
                "1" if ibvs_diag.get("workspace_limited", False) else "0",
                "" if margin_n is None else f"{float(margin_n):.2f}",
                f"{float(ibvs_diag.get('dist_x_mm', 0.0)):.1f}",
                f"{float(ibvs_diag.get('dist_y_mm', 0.0)):.1f}",
                f"{float(applied[0]) * 1000.0:.2f}",
                f"{float(applied[1]) * 1000.0:.2f}",
                f"{float(applied[2]) * 1000.0:.2f}",
            ])
        else:
            row.extend([
                "", "", "", "0", "0.00", "0.00", "0.0", "0",
                "0.00", "0.00", "0.00", "0.00", "0.00", "0.00",
                "", "0", "", "0.0", "0.0", "0.00", "0.00", "0.00",
            ])

        self._csv_writer.writerow(row)
        self._row_count += 1

    def stop(self) -> None:
        """Flush and close the current recording."""
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
            print(f"[FlightRecorder] Recording stopped. {self._row_count} rows saved to {self._filepath}")
