"""
jetson_tab.py  –  Dedicated Jetson FCC Vision, Live Video Stream & Docking Monitor Tab.

Provides:
    • MJPEGStreamWorker   -- High-performance threaded MJPEG stream reader decoding
                             frames from the Jetson HTTP server (http://<ip>:8080/stream.mjpg)
                             with zero-copy Qt rendering.
    • play_docked_sound   -- Asynchronous voice alert speaking "Docked! Docked! Docked!"
                             via Windows SAPI speech synthesis with audio chime fallback.
    • JetsonVisionTab     -- Full-featured GUI tab with video viewport, port configuration,
                             live 6-DOF twist readouts, tracking error, standoff telemetry,
                             and celebration banner on docking convergence.
"""

from __future__ import annotations

import os
import sys
import time
import shutil
import socket
import urllib.request
import urllib.error
import threading
from typing import Optional, Dict, Any, Tuple
import numpy as np
import cv2

from PyQt5 import QtWidgets, QtCore, QtGui

from python_host.config import CDPRConfig, DEFAULT_CONFIG


# ─────────────────────────────────────────────────────────────────────────────
#  Theme Constants (Matching Dashboard UITheme)
# ─────────────────────────────────────────────────────────────────────────────
class TabTheme:
    BG = "#0d1117"
    PANEL = "#161b22"
    BORDER = "#30363d"
    TEXT = "#c9d1d9"
    ACCENT = "#58a6ff"
    GREEN = "#3fb950"
    YELLOW = "#d29922"
    RED = "#f85149"
    ORANGE = "#db6d28"
    PURPLE = "#a371f7"


# ─────────────────────────────────────────────────────────────────────────────
#  Audible "Docked! Docked! Docked!" Voice Alert
# ─────────────────────────────────────────────────────────────────────────────
class DockedAudioNotifier:
    """
    Thread-safe asynchronous audio alert speaking 'Docked! Docked! Docked!' via
    Windows SAPI speech synthesis with musical chime fallback so GUI never blocks.
    """

    _lock = threading.Lock()
    _last_played_ts: float = 0.0
    _cooldown_s: float = 2.5

    @classmethod
    def play(cls) -> None:
        """Play audible docking voice announcement and chime in a daemon thread."""
        with cls._lock:
            now = time.time()
            if (now - cls._last_played_ts) < cls._cooldown_s:
                return
            cls._last_played_ts = now

        def _worker():
            # 1. Try Windows SAPI Speech Synthesis via PowerShell
            try:
                import subprocess
                cmd = (
                    "powershell -WindowStyle Hidden -Command "
                    "\"(New-Object -ComObject SAPI.SpVoice).Speak('Docked! Docked! Docked!')\""
                )
                subprocess.run(cmd, shell=True, capture_output=True, timeout=6)
            except Exception:
                pass

            # 2. Also play a pleasant musical arpeggio chime via winsound
            try:
                import winsound
                # C5, E5, G5, C6 triumphant ascending arpeggio
                notes = [(523, 100), (659, 100), (784, 120), (1046, 250)]
                for freq, dur in notes:
                    winsound.Beep(freq, dur)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()


# Backward-compatible module-level alias
play_docked_sound = DockedAudioNotifier.play


# ─────────────────────────────────────────────────────────────────────────────
#  MJPEG Video Stream Worker (Threaded HTTP Reader)
# ─────────────────────────────────────────────────────────────────────────────
class MJPEGStreamWorker(QtCore.QThread):
    """
    Reads continuous multipart/x-mixed-replace MJPEG stream from the Jetson
    HTTP server (http://<jetson_ip>:<port>/stream.mjpg) and emits decoded QImages.
    Supports thread-safe live MP4 video recording to disk.
    """
    frame_ready = QtCore.pyqtSignal(QtGui.QImage)
    connection_status = QtCore.pyqtSignal(bool, str)  # is_online, message
    fps_updated = QtCore.pyqtSignal(float)
    recording_progress = QtCore.pyqtSignal(int, float, str)  # frames, elapsed_s, rel_path

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self._running = True
        self._frame_count = 0
        self._last_fps_time = time.time()

        # Thread-safe video recorder state
        self._rec_lock = threading.Lock()
        self._rec_active: bool = False
        self._rec_writer: Optional[cv2.VideoWriter] = None
        self._rec_filepath: str = ""
        self._rec_mirror_filepath: str = ""
        self._rec_frames: int = 0
        self._rec_start_time: float = 0.0
        self._rec_fps: float = 20.0

    def set_url(self, url: str):
        self.url = url

    def start_recording(self, filepath: str, mirror_filepath: str = "", fps: float = 20.0):
        """Begin recording incoming MJPEG frames to an MP4 file on the worker thread."""
        with self._rec_lock:
            self._close_writer_locked()
            self._rec_filepath = filepath
            self._rec_mirror_filepath = mirror_filepath
            self._rec_frames = 0
            self._rec_start_time = time.time()
            self._rec_fps = max(5.0, min(60.0, float(fps)))
            self._rec_active = True

    def stop_recording(self) -> Tuple[str, int, float]:
        """Finalize and close the active video file, returning (filepath, frames, elapsed_s)."""
        with self._rec_lock:
            filepath = self._rec_filepath
            frames = self._rec_frames
            elapsed = max(0.0, time.time() - self._rec_start_time) if self._rec_start_time > 0 else 0.0
            self._close_writer_locked()
            return filepath, frames, elapsed

    def _close_writer_locked(self):
        self._rec_active = False
        if self._rec_writer is not None:
            try:
                self._rec_writer.release()
            except Exception:
                pass
            self._rec_writer = None
            if (
                self._rec_filepath
                and self._rec_mirror_filepath
                and os.path.exists(self._rec_filepath)
                and os.path.abspath(self._rec_filepath) != os.path.abspath(self._rec_mirror_filepath)
            ):
                try:
                    os.makedirs(os.path.dirname(self._rec_mirror_filepath), exist_ok=True)
                    shutil.copy2(self._rec_filepath, self._rec_mirror_filepath)
                except Exception:
                    pass

    def _write_jpeg_frame(self, jpg_bytes: bytes):
        with self._rec_lock:
            if not self._rec_active or not self._rec_filepath:
                return
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return
            h, w = bgr.shape[:2]
            if self._rec_writer is None:
                os.makedirs(os.path.dirname(self._rec_filepath) or ".", exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(self._rec_filepath, fourcc, self._rec_fps, (w, h))
                if not writer.isOpened():
                    # Fallback to MJPG .avi if mp4v is unavailable
                    avi_path = os.path.splitext(self._rec_filepath)[0] + ".avi"
                    self._rec_filepath = avi_path
                    if self._rec_mirror_filepath:
                        self._rec_mirror_filepath = os.path.splitext(self._rec_mirror_filepath)[0] + ".avi"
                    writer = cv2.VideoWriter(
                        self._rec_filepath,
                        cv2.VideoWriter_fourcc(*"MJPG"),
                        self._rec_fps,
                        (w, h),
                    )
                self._rec_writer = writer
            if self._rec_writer is not None and self._rec_writer.isOpened():
                self._rec_writer.write(bgr)
                self._rec_frames += 1
                frames = self._rec_frames
                elapsed = max(0.0, time.time() - self._rec_start_time)
                fpath = self._rec_filepath
            else:
                return
        if frames == 1 or frames % 5 == 0:
            self.recording_progress.emit(frames, elapsed, fpath)

    def stop(self):
        self._running = False
        self.stop_recording()
        self.wait(1200)

    def run(self):
        while self._running:
            try:
                self.connection_status.emit(False, f"Connecting to {self.url}…")
                req = urllib.request.Request(
                    self.url,
                    headers={"User-Agent": "CDPR-Host-JetsonClient/1.0"}
                )
                with urllib.request.urlopen(req, timeout=3.0) as stream:
                    self.connection_status.emit(True, f"Connected to {self.url}")
                    bytes_buffer = b""
                    fps_t0 = time.time()
                    frames_in_sec = 0

                    while self._running:
                        chunk = stream.read(4096)
                        if not chunk:
                            break
                        bytes_buffer += chunk

                        # Find JPEG markers: SOI (\xff\xd8) and EOI (\xff\xd9) strictly after SOI
                        while True:
                            a = bytes_buffer.find(b"\xff\xd8")
                            if a == -1:
                                if len(bytes_buffer) > 2_000_000:
                                    bytes_buffer = bytes_buffer[-65536:]
                                break
                            if a > 0:
                                bytes_buffer = bytes_buffer[a:]
                                a = 0
                            b = bytes_buffer.find(b"\xff\xd9", a + 2)
                            if b == -1:
                                if len(bytes_buffer) > 2_000_000:
                                    bytes_buffer = b""
                                break

                            jpg_bytes = bytes_buffer[a:b + 2]
                            bytes_buffer = bytes_buffer[b + 2:]

                            # Decode raw JPEG bytes into QImage
                            image = QtGui.QImage.fromData(jpg_bytes)
                            if not image.isNull():
                                self._write_jpeg_frame(jpg_bytes)
                                self.frame_ready.emit(image)
                                frames_in_sec += 1

                            # Update FPS calculation
                            now = time.time()
                            if now - fps_t0 >= 1.0:
                                current_fps = frames_in_sec / (now - fps_t0)
                                self.fps_updated.emit(current_fps)
                                frames_in_sec = 0
                                fps_t0 = now

            except urllib.error.URLError as e:
                if self._running:
                    self.connection_status.emit(False, f"Offline ({e.reason})")
                    time.sleep(1.5)
            except socket.timeout:
                if self._running:
                    self.connection_status.emit(False, "Connection Timed Out — Retrying…")
                    time.sleep(1.0)
            except Exception as e:
                if self._running:
                    self.connection_status.emit(False, f"Error: {e}")
                    time.sleep(1.5)

        self.connection_status.emit(False, "Disconnected")


# ─────────────────────────────────────────────────────────────────────────────
#  Dedicated Jetson Vision & Live Docking Stream Tab
# ─────────────────────────────────────────────────────────────────────────────
class JetsonVisionTab(QtWidgets.QWidget):
    """
    Interactive Jetson Orin Nano Vision & Live Docking Telemetry Tab.
    Provides video feed, network port settings, live 6-DOF twist monitor,
    tracking accuracy displays, and 'Docked!' voice celebrations.
    """
    settings_applied = QtCore.pyqtSignal(str, int, int, int)  # ip, data_port, telem_port, video_port
    recording_state_changed = QtCore.pyqtSignal(bool, str)    # is_recording, status_text

    def __init__(self, config: Optional[CDPRConfig] = None, parent=None):
        super().__init__(parent)
        self.config = config or DEFAULT_CONFIG
        self.stream_worker: Optional[MJPEGStreamWorker] = None
        self._last_docking_state: str = "IDLE"
        self._last_frame: Optional[QtGui.QImage] = None
        self._is_recording: bool = False
        self._active_rec_path: str = ""
        self._active_mirror_path: str = ""
        self._measured_fps: float = 20.0

        self._build_ui()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # ── 1. Top Bar: Jetson IP & Ports Configuration ──────────────────────
        cfg_box = QtWidgets.QGroupBox("🛰️ Jetson Orin Nano Connection & Port Configuration")
        cfg_layout = QtWidgets.QHBoxLayout(cfg_box)
        cfg_layout.setSpacing(8)

        # Jetson IP
        cfg_layout.addWidget(QtWidgets.QLabel("Jetson IP:"))
        self.txt_ip = QtWidgets.QLineEdit(self.config.ibvs_fcc_ip)
        self.txt_ip.setFixedWidth(120)
        self.txt_ip.setToolTip("IP address of the Jetson Orin Nano (192.168.55.1 for USB-C gadget mode)")
        cfg_layout.addWidget(self.txt_ip)

        # Quick IP buttons
        self.btn_preset_usbc = QtWidgets.QPushButton("USB-C (55.1)")
        self.btn_preset_usbc.setToolTip("Set Jetson IP to default USB-C gadget IP 192.168.55.1")
        self.btn_preset_usbc.clicked.connect(lambda: self.txt_ip.setText("192.168.55.1"))
        cfg_layout.addWidget(self.btn_preset_usbc)

        self.btn_preset_local = QtWidgets.QPushButton("Localhost")
        self.btn_preset_local.setToolTip("Set IP to 127.0.0.1 for local loopback testing")
        self.btn_preset_local.clicked.connect(lambda: self.txt_ip.setText("127.0.0.1"))
        cfg_layout.addWidget(self.btn_preset_local)

        cfg_layout.addSpacing(10)

        # Inbound Data Port (From Jetson to Host)
        cfg_layout.addWidget(QtWidgets.QLabel("Data Port (RX):"))
        self.spin_data_port = QtWidgets.QSpinBox()
        self.spin_data_port.setRange(1024, 65535)
        self.spin_data_port.setValue(self.config.ibvs_listen_port)
        self.spin_data_port.setToolTip("UDP port receiving IBVS 6-DOF twist guidance commands from Jetson (default: 5005)")
        cfg_layout.addWidget(self.spin_data_port)

        # Outbound Telemetry Port (From Host to Jetson)
        cfg_layout.addWidget(QtWidgets.QLabel("Telem Port (TX):"))
        self.spin_telem_port = QtWidgets.QSpinBox()
        self.spin_telem_port.setRange(1024, 65535)
        self.spin_telem_port.setValue(self.config.ibvs_telemetry_port)
        self.spin_telem_port.setToolTip("UDP port sending CDPR actual pose & tensions back to Jetson HUD (default: 5006)")
        cfg_layout.addWidget(self.spin_telem_port)

        # Video Stream Port
        cfg_layout.addWidget(QtWidgets.QLabel("Video Port:"))
        self.spin_video_port = QtWidgets.QSpinBox()
        self.spin_video_port.setRange(1024, 65535)
        self.spin_video_port.setValue(8080)
        self.spin_video_port.setToolTip("HTTP port serving live HUD video stream from Jetson (default: 8080)")
        cfg_layout.addWidget(self.spin_video_port)

        cfg_layout.addSpacing(10)

        # Connect Stream Button
        self.btn_toggle_stream = QtWidgets.QPushButton("▶ Connect Stream")
        self.btn_toggle_stream.setStyleSheet(
            f"background-color: #1a5c2d; color: white; font-weight: bold; border: 1px solid {TabTheme.GREEN};"
        )
        self.btn_toggle_stream.clicked.connect(self._toggle_stream)
        cfg_layout.addWidget(self.btn_toggle_stream)

        # Test Audio Button
        self.btn_test_audio = QtWidgets.QPushButton("🔊 Test 'Docked!' Voice")
        self.btn_test_audio.setToolTip("Test the voice announcement 'Docked! Docked! Docked!'")
        self.btn_test_audio.setStyleSheet("background-color: #21262d; color: #58a6ff; font-weight: bold;")
        self.btn_test_audio.clicked.connect(self._test_voice)
        cfg_layout.addWidget(self.btn_test_audio)

        # Snapshot Button
        self.btn_snapshot = QtWidgets.QPushButton("📸 Snapshot")
        self.btn_snapshot.setToolTip("Save current video frame to disk")
        self.btn_snapshot.clicked.connect(self._save_snapshot)
        cfg_layout.addWidget(self.btn_snapshot)

        # Record & Stop Stream Buttons (saves to ./videos_run/)
        self.btn_record = QtWidgets.QPushButton("⏺ Record")
        self.btn_record.setToolTip("Record live video stream into ./videos_run/")
        self.btn_record.setStyleSheet(
            f"background-color: #3d1418; color: #ff7b72; font-weight: bold; border: 1px solid {TabTheme.RED};"
        )
        self.btn_record.clicked.connect(self.start_recording)
        cfg_layout.addWidget(self.btn_record)

        self.btn_stop_record = QtWidgets.QPushButton("⏹ Stop")
        self.btn_stop_record.setToolTip("Stop video stream recording and finalize MP4 in ./videos_run/")
        self.btn_stop_record.setEnabled(False)
        self.btn_stop_record.clicked.connect(self.stop_recording)
        cfg_layout.addWidget(self.btn_stop_record)

        # Open in Browser Button
        self.btn_open_browser = QtWidgets.QPushButton("🌐 Open in Browser")
        self.btn_open_browser.setToolTip("Open live HUD stream directly in your web browser (Chrome/Edge)")
        self.btn_open_browser.setStyleSheet(
            "background-color: #1f2937; color: #38bdf8; font-weight: bold; border: 1px solid #0284c7;"
        )
        self.btn_open_browser.clicked.connect(self._open_in_browser)
        cfg_layout.addWidget(self.btn_open_browser)

        root.addWidget(cfg_box)

        # ── 2. Celebration Banner (Docked! Docked! Docked!) ──────────────────
        self.banner_docked = QtWidgets.QLabel("🎉 DOCKED! DOCKED! DOCKED! — ALIGNMENT ACHIEVED! HOLDING POSE 🎉")
        self.banner_docked.setAlignment(QtCore.Qt.AlignCenter)
        self.banner_docked.setStyleSheet(
            f"background: #122b18; color: {TabTheme.GREEN}; border: 2px solid {TabTheme.GREEN}; "
            f"font-weight: 900; font-size: 15px; padding: 10px; border-radius: 6px; letter-spacing: 1px;"
        )
        self.banner_docked.setVisible(False)
        root.addWidget(self.banner_docked)

        # ── 3. Main Workspace: Video Viewport (Left) + Jetson Data (Right) ────
        main_layout = QtWidgets.QHBoxLayout()
        main_layout.setSpacing(10)

        # ──── Left: Video Stream Viewport ────────────────────────────────────
        video_box = QtWidgets.QGroupBox("📹 Jetson Live HUD Camera Stream (HP w300 720p)")
        video_box_layout = QtWidgets.QVBoxLayout(video_box)
        video_box_layout.setSpacing(6)

        # Status Bar above video
        stream_status_row = QtWidgets.QHBoxLayout()
        self.lbl_stream_badge = QtWidgets.QLabel("🔴 STREAM OFFLINE")
        self.lbl_stream_badge.setStyleSheet(
            f"color: {TabTheme.YELLOW}; font-weight: bold; font-size: 11px; background: {TabTheme.PANEL}; "
            f"padding: 3px 8px; border-radius: 4px; border: 1px solid {TabTheme.BORDER};"
        )
        stream_status_row.addWidget(self.lbl_stream_badge)

        self.lbl_stream_info = QtWidgets.QLabel("Endpoint: http://192.168.55.1:8080/stream.mjpg")
        self.lbl_stream_info.setStyleSheet("color: #8b949e; font-size: 11px;")
        stream_status_row.addWidget(self.lbl_stream_info, stretch=1)

        self.lbl_fps = QtWidgets.QLabel("FPS: 0.0")
        self.lbl_fps.setStyleSheet(f"color: {TabTheme.ACCENT}; font-weight: bold; font-size: 11px; font-family: monospace;")
        stream_status_row.addWidget(self.lbl_fps)

        video_box_layout.addLayout(stream_status_row)

        # Screen Display Label
        self.video_screen = QtWidgets.QLabel()
        self.video_screen.setAlignment(QtCore.Qt.AlignCenter)
        self.video_screen.setMinimumSize(640, 360)
        self.video_screen.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.video_screen.setStyleSheet(
            f"background-color: #05070a; border: 2px solid {TabTheme.BORDER}; border-radius: 6px;"
        )
        self._draw_placeholder()
        video_box_layout.addWidget(self.video_screen, stretch=1)

        main_layout.addWidget(video_box, stretch=3)

        # ──── Right: Jetson Live Data & Telemetry Monitor ────────────────────
        data_col = QtWidgets.QVBoxLayout()
        data_col.setSpacing(10)

        # Group A: Docking Guidance State
        state_box = QtWidgets.QGroupBox("🎯 Guidance & Docking State")
        state_layout = QtWidgets.QVBoxLayout(state_box)
        state_layout.setSpacing(6)

        self.badge_state = QtWidgets.QLabel("⭕ IDLE")
        self.badge_state.setAlignment(QtCore.Qt.AlignCenter)
        self.badge_state.setStyleSheet(
            f"color: #8b949e; font-weight: 900; font-size: 14px; background: {TabTheme.PANEL}; "
            f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.BORDER};"
        )
        state_layout.addWidget(self.badge_state)

        # Grid of key vision parameters
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(4)

        def make_hdr(text):
            lbl = QtWidgets.QLabel(text)
            lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
            return lbl

        def make_val(text="—"):
            lbl = QtWidgets.QLabel(text)
            lbl.setStyleSheet(f"color: {TabTheme.TEXT}; font-size: 11px; font-weight: bold; font-family: monospace;")
            lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            return lbl

        grid.addWidget(make_hdr("Target Lock:"), 0, 0)
        self.val_target = make_val("Not Detected")
        grid.addWidget(self.val_target, 0, 1)

        grid.addWidget(make_hdr("Confidence:"), 1, 0)
        self.val_conf = make_val("0.0 %")
        grid.addWidget(self.val_conf, 1, 1)

        grid.addWidget(make_hdr("Tracking Error:"), 2, 0)
        self.val_err = make_val("— px")
        grid.addWidget(self.val_err, 2, 1)

        grid.addWidget(make_hdr("Standoff Z:"), 3, 0)
        self.val_standoff = make_val("70 mm")
        grid.addWidget(self.val_standoff, 3, 1)

        grid.addWidget(make_hdr("FCC Mode:"), 4, 0)
        self.val_fcc_mode = make_val("STANDBY")
        grid.addWidget(self.val_fcc_mode, 4, 1)

        grid.addWidget(make_hdr("Vision Link:"), 5, 0)
        self.val_link = make_val("Waiting for UDP…")
        grid.addWidget(self.val_link, 5, 1)

        grid.addWidget(make_hdr("Packets Received:"), 6, 0)
        self.val_packets = make_val("0")
        grid.addWidget(self.val_packets, 6, 1)

        state_layout.addLayout(grid)
        data_col.addWidget(state_box)

        # Group B: Commanded 6-DOF Twist from Jetson
        twist_box = QtWidgets.QGroupBox("🕹️ Commanded 6-DOF Twist from Jetson")
        twist_layout = QtWidgets.QVBoxLayout(twist_box)
        twist_layout.setSpacing(4)

        twist_grid = QtWidgets.QGridLayout()
        twist_grid.setSpacing(3)

        self.val_vx = make_val("+0.0 mm/s")
        self.val_vy = make_val("+0.0 mm/s")
        self.val_vz = make_val("+0.0 mm/s")
        self.val_wx = make_val("+0.0 °/s")
        self.val_wy = make_val("+0.0 °/s")
        self.val_wz = make_val("+0.0 °/s")

        twist_grid.addWidget(make_hdr("Vx (Forward):"), 0, 0)
        twist_grid.addWidget(self.val_vx, 0, 1)
        twist_grid.addWidget(make_hdr("Vy (Lat):"), 1, 0)
        twist_grid.addWidget(self.val_vy, 1, 1)
        twist_grid.addWidget(make_hdr("Vz (Vert):"), 2, 0)
        twist_grid.addWidget(self.val_vz, 2, 1)

        twist_grid.addWidget(make_hdr("Wx (Roll):"), 3, 0)
        twist_grid.addWidget(self.val_wx, 3, 1)
        twist_grid.addWidget(make_hdr("Wy (Pitch):"), 4, 0)
        twist_grid.addWidget(self.val_wy, 4, 1)
        twist_grid.addWidget(make_hdr("Wz (Yaw):"), 5, 0)
        twist_grid.addWidget(self.val_wz, 5, 1)

        twist_layout.addLayout(twist_grid)
        data_col.addWidget(twist_box)

        # Group C: Live Incoming Data Monitor (Raw JSON Stream)
        mon_box = QtWidgets.QGroupBox("📡 Live Jetson Inbound Data Monitor (Port 5005)")
        mon_layout = QtWidgets.QVBoxLayout(mon_box)
        mon_layout.setSpacing(4)

        self.txt_data_monitor = QtWidgets.QPlainTextEdit()
        self.txt_data_monitor.setReadOnly(True)
        self.txt_data_monitor.setMaximumHeight(150)
        self.txt_data_monitor.setStyleSheet(
            f"background: #0d1117; color: #58a6ff; font-family: monospace; font-size: 10px; border: 1px solid {TabTheme.BORDER};"
        )
        self.txt_data_monitor.setPlaceholderText("Waiting for incoming UDP packets from Jetson…")
        mon_layout.addWidget(self.txt_data_monitor)

        mon_btn_row = QtWidgets.QHBoxLayout()
        self.chk_pause_mon = QtWidgets.QCheckBox("Pause Monitor")
        mon_btn_row.addWidget(self.chk_pause_mon)

        self.btn_clear_mon = QtWidgets.QPushButton("Clear")
        self.btn_clear_mon.setFixedWidth(60)
        self.btn_clear_mon.clicked.connect(self.txt_data_monitor.clear)
        mon_btn_row.addWidget(self.btn_clear_mon)

        mon_layout.addLayout(mon_btn_row)
        data_col.addWidget(mon_box)

        main_layout.addLayout(data_col, stretch=2)
        root.addLayout(main_layout, stretch=1)

    # ─────────────────────────────────────────────────────────────────────────
    #  Placeholder Screen Drawing
    # ─────────────────────────────────────────────────────────────────────────
    def _draw_placeholder(self):
        """Draws clean radar/target placeholder when stream is offline."""
        pixmap = QtGui.QPixmap(640, 360)
        pixmap.fill(QtGui.QColor("#080b10"))

        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        # Crosshair grid
        cx, cy = 320, 180
        pen_grid = QtGui.QPen(QtGui.QColor("#1e293b"), 1, QtCore.Qt.DashLine)
        painter.setPen(pen_grid)
        painter.drawLine(0, cy, 640, cy)
        painter.drawLine(cx, 0, cx, 360)

        # Concentric radar rings
        pen_circle = QtGui.QPen(QtGui.QColor("#1f3a5f"), 1.5)
        painter.setPen(pen_circle)
        for r in [40, 80, 120, 150]:
            painter.drawEllipse(QtCore.QPoint(cx, cy), r, r)

        # Instruction text
        painter.setPen(QtGui.QPen(QtGui.QColor("#58a6ff")))
        font_title = QtGui.QFont("Segoe UI", 13, QtGui.QFont.Bold)
        painter.setFont(font_title)
        painter.drawText(QtCore.QRect(0, 130, 640, 30), QtCore.Qt.AlignCenter, "🛰️ JETSON FCC VISION STREAM")

        painter.setPen(QtGui.QPen(QtGui.QColor("#8b949e")))
        font_sub = QtGui.QFont("Segoe UI", 10)
        painter.setFont(font_sub)
        painter.drawText(QtCore.QRect(0, 165, 640, 25), QtCore.Qt.AlignCenter, "Click '▶ Connect Stream' above to start live HUD feed")
        painter.drawText(QtCore.QRect(0, 190, 640, 25), QtCore.Qt.AlignCenter, "Target URL: http://192.168.55.1:8080/stream.mjpg")

        painter.end()
        self.video_screen.setPixmap(pixmap)

    # ─────────────────────────────────────────────────────────────────────────
    #  Stream Lifecycle
    # ─────────────────────────────────────────────────────────────────────────
    def _toggle_stream(self):
        if self.stream_worker and self.stream_worker.isRunning():
            self._stop_stream()
        else:
            self._start_stream()

    def _start_stream(self):
        ip = self.txt_ip.text().strip()
        port = self.spin_video_port.value()
        url = f"http://{ip}:{port}/stream.mjpg"

        self.lbl_stream_info.setText(f"Connecting: {url}")
        self.stream_worker = MJPEGStreamWorker(url=url)
        self.stream_worker.frame_ready.connect(self._on_frame_received)
        self.stream_worker.connection_status.connect(self._on_connection_status)
        self.stream_worker.fps_updated.connect(self._on_fps_updated)
        self.stream_worker.recording_progress.connect(self._on_recording_progress)
        if self._is_recording and self._active_rec_path:
            self.stream_worker.start_recording(
                self._active_rec_path,
                mirror_filepath=self._active_mirror_path,
                fps=self._measured_fps,
            )
        self.stream_worker.start()

        self.btn_toggle_stream.setText("⏹ Disconnect Stream")
        self.btn_toggle_stream.setStyleSheet(
            f"background-color: #3b2300; color: #f0883e; font-weight: bold; border: 1px solid #d29922;"
        )

    def _stop_stream(self):
        if self._is_recording:
            self.stop_recording()
        if self.stream_worker:
            self.stream_worker.stop()
            self.stream_worker = None

        self.btn_toggle_stream.setText("▶ Connect Stream")
        self.btn_toggle_stream.setStyleSheet(
            f"background-color: #1a5c2d; color: white; font-weight: bold; border: 1px solid {TabTheme.GREEN};"
        )
        self.lbl_stream_badge.setText("🔴 STREAM OFFLINE")
        self.lbl_stream_badge.setStyleSheet(
            f"color: {TabTheme.YELLOW}; font-weight: bold; font-size: 11px; background: {TabTheme.PANEL}; "
            f"padding: 3px 8px; border-radius: 4px; border: 1px solid {TabTheme.BORDER};"
        )
        self.lbl_fps.setText("FPS: 0.0")
        self._draw_placeholder()

    @QtCore.pyqtSlot(QtGui.QImage)
    def _on_frame_received(self, image: QtGui.QImage):
        """Update live video screen label with aspect-ratio preserved scaling."""
        self._last_frame = image
        pixmap = QtGui.QPixmap.fromImage(image)
        scaled = pixmap.scaled(
            self.video_screen.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation
        )
        self.video_screen.setPixmap(scaled)

    @QtCore.pyqtSlot(bool, str)
    def _on_connection_status(self, is_online: bool, msg: str):
        self.lbl_stream_info.setText(msg)
        if is_online:
            self.lbl_stream_badge.setText("🟢 STREAM LIVE")
            self.lbl_stream_badge.setStyleSheet(
                f"color: {TabTheme.GREEN}; font-weight: bold; font-size: 11px; background: #122b18; "
                f"padding: 3px 8px; border-radius: 4px; border: 1px solid {TabTheme.GREEN};"
            )
        else:
            self.lbl_stream_badge.setText("🔴 OFFLINE")
            self.lbl_stream_badge.setStyleSheet(
                f"color: {TabTheme.YELLOW}; font-weight: bold; font-size: 11px; background: {TabTheme.PANEL}; "
                f"padding: 3px 8px; border-radius: 4px; border: 1px solid {TabTheme.BORDER};"
            )

    @QtCore.pyqtSlot(float)
    def _on_fps_updated(self, fps: float):
        if fps >= 2.0:
            self._measured_fps = float(np.clip(fps, 5.0, 30.0))
        self.lbl_fps.setText(f"FPS: {fps:.1f}")

    @QtCore.pyqtSlot()
    def start_recording(self):
        """Start recording the live Jetson video stream to ./videos_run/."""
        if self._is_recording:
            return
        os.makedirs("videos_run", exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        fname = f"stream_{ts}.mp4"
        self._active_rec_path = os.path.join("videos_run", fname)
        self._active_mirror_path = ""
        self._is_recording = True

        # Ensure stream worker is running even if user clicked Record from Tab 1 (Main Front Page)
        if self.stream_worker is None or not self.stream_worker.isRunning():
            self._start_stream()
        else:
            self.stream_worker.start_recording(
                self._active_rec_path,
                mirror_filepath="",
                fps=self._measured_fps,
            )

        self.btn_record.setEnabled(False)
        self.btn_stop_record.setEnabled(True)
        self.btn_stop_record.setStyleSheet(
            f"background-color: #b62324; color: white; font-weight: bold; border: 1px solid {TabTheme.RED};"
        )
        msg = f"🔴 REC -> videos_run/{fname}"
        self.recording_state_changed.emit(True, msg)

    @QtCore.pyqtSlot()
    def stop_recording(self):
        """Stop active video stream recording and finalize the saved MP4 in ./videos_run/."""
        if not self._is_recording:
            return
        self._is_recording = False
        saved_path = self._active_rec_path
        frames = 0
        elapsed = 0.0
        if self.stream_worker is not None:
            saved_path, frames, elapsed = self.stream_worker.stop_recording()
        self._active_rec_path = ""
        self._active_mirror_path = ""

        self.btn_record.setEnabled(True)
        self.btn_stop_record.setEnabled(False)
        self.btn_stop_record.setStyleSheet("")
        rel_display = saved_path.replace("\\", "/") if saved_path else "videos_run/"
        if frames > 0:
            msg = f"✅ Saved {rel_display} ({frames}f, {elapsed:.1f}s)"
        else:
            msg = f"⚪ Stopped (0 frames received — check Jetson stream)"
        self.recording_state_changed.emit(False, msg)

    @QtCore.pyqtSlot(int, float, str)
    def _on_recording_progress(self, frames: int, elapsed: float, filepath: str):
        if not self._is_recording:
            return
        mins = int(elapsed) // 60
        secs = int(elapsed) % 60
        fname = os.path.basename(filepath)
        msg = f"🔴 REC {mins:02d}:{secs:02d} ({frames}f) -> videos_run/{fname}"
        self.recording_state_changed.emit(True, msg)

    # ─────────────────────────────────────────────────────────────────────────
    #  Audio Alert & Snapshot
    # ─────────────────────────────────────────────────────────────────────────
    def _test_voice(self):
        """Test the voice synthesizer announcement."""
        play_docked_sound()
        self.banner_docked.setVisible(True)
        # Hide banner after 4 seconds
        QtCore.QTimer.singleShot(4000, lambda: self.banner_docked.setVisible(False))

    def _save_snapshot(self):
        """Save currently displayed frame as image."""
        if self._last_frame and not self._last_frame.isNull():
            os.makedirs("snapshots", exist_ok=True)
            filename = f"snapshots/jetson_hud_{int(time.time())}.jpg"
            self._last_frame.save(filename, "JPEG", 95)
            QtWidgets.QToolTip.showText(
                self.btn_snapshot.mapToGlobal(QtCore.QPoint(0, 0)),
                f"Snapshot saved to {filename}"
            )

    def _open_in_browser(self):
        """Open the live HUD stream directly in the default system web browser."""
        import webbrowser
        ip = self.txt_ip.text().strip()
        port = self.spin_video_port.value()
        url = f"http://{ip}:{port}"
        webbrowser.open(url)

    def showEvent(self, event: QtGui.QShowEvent):
        """Automatically connect to video stream when this tab becomes visible."""
        super().showEvent(event)
        if self.stream_worker is None or not self.stream_worker.isRunning():
            self._start_stream()

    # ─────────────────────────────────────────────────────────────────────────
    #  Telemetry Ingestion (from ControlThread docking_signal)
    # ─────────────────────────────────────────────────────────────────────────
    def update_telemetry(self, telem: dict):
        """
        Ingest telemetry dictionary emitted by ControlThread / IBVSBridgeAdapter.
        Updates state displays, twist readouts, raw data monitor, and triggers
        'Docked! Docked! Docked!' voice announcement when docking completes.
        """
        raw_state = telem.get("docking_state", "IDLE")
        is_docked = (raw_state == "DOCKED") or bool(telem.get("docked", False))
        state = "DOCKED" if is_docked else raw_state

        # Auto-connect stream if docking mission or bridge telemetry is active
        if state in ["IDLE", "SEARCHING", "ACQUIRING", "TRACKING", "DOCKED", "BLOCKED"]:
            if self.stream_worker is None or not self.stream_worker.isRunning():
                self._start_stream()

        # 1. Detect transition to DOCKED and trigger audio alert!
        if state == "DOCKED" and self._last_docking_state != "DOCKED":
            play_docked_sound()
            self.banner_docked.setVisible(True)
        elif state != "DOCKED":
            self.banner_docked.setVisible(False)

        self._last_docking_state = state

        # 2. Update state badge
        target_locked = bool(telem.get("target_detected", False))
        idle_style = (
            (f"color: {TabTheme.GREEN}; font-weight: 900; font-size: 14px; background: #122b18; "
             f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.GREEN};",
             "🟢 READY IN FOV (Standby — Click Execute Docking)")
            if target_locked else
            (f"color: #8b949e; font-weight: 900; font-size: 14px; background: {TabTheme.PANEL}; "
             f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.BORDER};",
             "⚪ IDLE (Standby)")
        )
        searching_style = (
            (f"color: {TabTheme.ORANGE}; font-weight: 900; font-size: 14px; background: #2d1a0a; "
             f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.ORANGE};",
             "🎯 TARGET IN FOV (Acquiring…)")
            if target_locked else
            (f"color: {TabTheme.YELLOW}; font-weight: 900; font-size: 14px; background: #2d2410; "
             f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.YELLOW};",
             "⏸ TARGET NOT IN FOV (Holding Stationary)")
        )
        state_styles = {
            "IDLE":      idle_style,
            "SEARCHING": searching_style,
            "ACQUIRING": (f"color: {TabTheme.ORANGE}; font-weight: 900; font-size: 14px; background: #2d1a0a; "
                          f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.ORANGE};",
                          "🎯 ACQUIRING (Stabilizing Lock)"),
            "TRACKING":  (
                (f"color: {TabTheme.GREEN}; font-weight: 900; font-size: 14px; background: #14332a; "
                 f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.GREEN};",
                 f"⏳ VERIFYING DOCK — Holding Stationary ({float(telem.get('dock_verify_elapsed_s', 0.0)):.1f}s / {float(telem.get('dock_verify_hold_s', 3.5)):.1f}s)")
                if telem.get("dock_verifying", False) else
                (f"color: {TabTheme.ACCENT}; font-weight: 900; font-size: 14px; background: #1f3a5f; "
                 f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.ACCENT};",
                 "📡 TRACKING (IBVS Active)")
            ),
            "DOCKED":    (f"color: {TabTheme.GREEN}; font-weight: 900; font-size: 14px; background: #122b18; "
                          f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.GREEN};",
                          "✅ DOCKED (Alignment Achieved)"),
            "BLOCKED":   (f"color: {TabTheme.RED}; font-weight: 900; font-size: 14px; background: #2d1115; "
                          f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.RED};",
                          "⚠ BLOCKED (Obstruction — Motors Halted)"),
        }
        style, text = state_styles.get(state, (
            f"color: #8b949e; font-weight: 900; font-size: 14px; background: {TabTheme.PANEL}; "
            f"padding: 8px; border-radius: 5px; border: 1px solid {TabTheme.BORDER};",
            f"⭕ {state}"
        ))
        self.badge_state.setText(text)
        self.badge_state.setStyleSheet(style)

        # 3. Vision parameters
        target_locked = telem.get("target_detected", False)
        if target_locked:
            self.val_target.setText("🟢 LOCKED")
            self.val_target.setStyleSheet(f"color: {TabTheme.GREEN}; font-size: 11px; font-weight: bold;")
        else:
            self.val_target.setText("🔴 Searching…")
            self.val_target.setStyleSheet(f"color: {TabTheme.YELLOW}; font-size: 11px; font-weight: bold;")

        conf = telem.get("confidence", 0.0) * 100.0
        self.val_conf.setText(f"{conf:.1f} %")

        err = telem.get("tracking_error_px", 0.0)
        self.val_err.setText(f"{err:.1f} px")
        if err < 3.5:
            self.val_err.setStyleSheet(f"color: {TabTheme.GREEN}; font-size: 11px; font-weight: bold; font-family: monospace;")
        elif err < 15.0:
            self.val_err.setStyleSheet(f"color: {TabTheme.YELLOW}; font-size: 11px; font-weight: bold; font-family: monospace;")
        else:
            self.val_err.setStyleSheet(f"color: {TabTheme.RED}; font-size: 11px; font-weight: bold; font-family: monospace;")

        standoff = telem.get("standoff_z_mm", 70.0)
        self.val_standoff.setText(f"{standoff:.0f} mm")

        self.val_fcc_mode.setText(telem.get("fcc_mode", "STANDBY"))

        healthy = telem.get("link_healthy", False)
        age_ms = telem.get("age_ms", 999999)
        if healthy:
            self.val_link.setText(f"🟢 OK ({age_ms} ms)")
            self.val_link.setStyleSheet(f"color: {TabTheme.GREEN}; font-size: 11px; font-weight: bold;")
        else:
            self.val_link.setText(f"🔴 STALE ({age_ms} ms)")
            self.val_link.setStyleSheet(f"color: {TabTheme.RED}; font-size: 11px; font-weight: bold;")

        self.val_packets.setText(f"{telem.get('packet_count', 0):,}")

        # 4. Twist commands
        twist = telem.get("twist", np.zeros(6))
        vx, wz = 0.0, 0.0
        if hasattr(twist, "__len__") and len(twist) >= 6:
            vx = float(twist[0]) * 1000.0
            vy = float(twist[1]) * 1000.0
            vz = float(twist[2]) * 1000.0
            wx = float(twist[3])
            wy = float(twist[4])
            wz = float(twist[5])
            self.val_vx.setText(f"{vx:+5.1f} mm/s")
            self.val_vy.setText(f"{vy:+5.1f} mm/s")
            self.val_vz.setText(f"{vz:+5.1f} mm/s")
            self.val_wx.setText(f"{wx:+4.1f} °/s")
            self.val_wy.setText(f"{wy:+4.1f} °/s")
            self.val_wz.setText(f"{wz:+4.1f} °/s")

        # 5. Live incoming data monitor (append formatted line if not paused)
        if not self.chk_pause_mon.isChecked():
            ts = time.strftime("%H:%M:%S")
            law = telem.get("fcc_control_law", "")
            g_phase = telem.get("fcc_guidance_phase") or telem.get("guidance_phase", "")
            phase_tag = f" | {law}:{g_phase}" if law else (f" | {g_phase}" if g_phase else "")
            line = (
                f"[{ts}] State: {state:<9} | Target: {str(target_locked):<5} | "
                f"Err: {err:4.1f}px | Z: {standoff:3.0f}mm | "
                f"Vx: {vx:+5.1f}mm/s | Wz: {wz:+4.1f}°/s{phase_tag}"
            )
            self.txt_data_monitor.appendPlainText(line)
            # Cap scrollback buffer to 200 lines
            if self.txt_data_monitor.blockCount() > 200:
                cursor = self.txt_data_monitor.textCursor()
                cursor.movePosition(QtGui.QTextCursor.Start)
                cursor.select(QtGui.QTextCursor.BlockUnderCursor)
                cursor.removeSelectedText()
                cursor.deleteChar()

    def shutdown(self):
        """Clean shutdown of stream reader."""
        self._stop_stream()
