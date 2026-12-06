"""
dashboard.py  –  Object-Oriented PyQt5 + pyqtgraph 3D Operator Dashboard for the CDPR.

Provides:
    • CDPRViewport           (3D OpenGL rendering of 500 mm frame, payload & straight cables)
    • TensionGaugeWidget     (Individual vertical tension bar with dynamic threshold colors)
    • TensionMonitorPanel    (8-channel tension monitor with slack alarm banner)
    • SetpointPanel          (6-DOF XYZ-RPY manual setpoint sliders with Send/Reset)
    • TrajectoryControlPanel (Mission trajectory selection and execution controls)
    • ActuatorStatusPanel    (8-channel deployed cable length & motor status display)
    • SystemStatusPanel      (Serial connection, telemetry diagnostics, and ESTOP)
    • DashboardWindow        (Root application window coordinating all components)
"""

from __future__ import annotations

from typing import Optional, List
import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from python_host.config import (
    CDPRConfig, DEFAULT_CONFIG,
    FRAME_SIDE, EE_WIDTH, EE_DEPTH, EE_HEIGHT,
    ANCHOR_POINTS, E_LOCAL, NUM_CABLES,
    T_MIN, T_MAX, T_WARN, SPOOL_RADIUS, MOTOR_RPM,
)
from python_host.control.kinematics import CDPRKinematics
from python_host.control.trajectory import (
    TrajectoryManager, AttitudeValidationTrajectory, FourStageMissionTrajectory, HoverTrajectory,
)
from python_host.control.gamepad_controller import GamepadState, GamepadController
from python_host.gui.jetson_tab import JetsonVisionTab



class UITheme:
    """Dark-mode theme color palette and stylesheet tokens."""

    BG        = "#0d1117"
    PANEL     = "#161b22"
    BORDER    = "#30363d"
    TEXT      = "#c9d1d9"
    ACCENT    = "#58a6ff"
    GREEN     = "#3fb950"
    YELLOW    = "#d29922"
    RED       = "#f85149"
    ORANGE    = "#db6d28"

    STYLESHEET = f"""
        QMainWindow {{ background-color: {BG}; }}
        QWidget    {{ background-color: {BG}; color: {TEXT}; font-family: 'Segoe UI', 'Inter', sans-serif; font-size: 13px; }}
        QTabWidget::pane {{ border: 1px solid {BORDER}; background: {BG}; border-radius: 6px; }}
        QTabBar::tab {{ background: {PANEL}; color: #8b949e; border: 1px solid {BORDER}; padding: 9px 20px; margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; font-weight: bold; font-size: 13px; }}
        QTabBar::tab:selected {{ background: #1f3a5f; color: {ACCENT}; border-bottom-color: #1f3a5f; }}
        QTabBar::tab:hover {{ background: #21262d; color: {TEXT}; }}
        QGroupBox  {{ border: 1px solid {BORDER}; border-radius: 6px; margin-top: 10px; padding: 12px; padding-top: 22px; font-weight: bold; }}
        QGroupBox::title {{ subcontrol-position: top left; padding: 2px 8px; color: {ACCENT}; }}
        QLabel     {{ color: {TEXT}; }}
        QPushButton {{
            background-color: {PANEL}; border: 1px solid {BORDER}; border-radius: 4px;
            padding: 6px 16px; color: {TEXT}; font-weight: 600;
        }}
        QPushButton:hover  {{ background-color: #21262d; border-color: {ACCENT}; }}
        QPushButton#estop  {{ background-color: #b62324; border-color: #da3633; color: white; font-size: 15px; font-weight: 900; }}
        QPushButton#estop:hover {{ background-color: #da3633; }}
        QPushButton#send   {{ background-color: #1a5c2d; border-color: {GREEN}; color: white; font-weight: 700; }}
        QPushButton#send:hover {{ background-color: #238636; }}
        QPushButton#reset  {{ background-color: #30363d; border-color: {ACCENT}; color: {ACCENT}; font-weight: 700; }}
        QPushButton#reset:hover {{ background-color: #21262d; }}
        QPushButton#mission {{ background-color: #1f3a5f; border-color: {ACCENT}; color: white; font-weight: 700; }}
        QPushButton#mission:hover {{ background-color: #2b5082; }}
        QSlider::groove:horizontal {{ background: {BORDER}; height: 6px; border-radius: 3px; }}
        QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; height: 14px; margin: -4px 0; border-radius: 7px; }}
        QProgressBar {{ border: 1px solid {BORDER}; border-radius: 3px; text-align: center; background: {PANEL}; }}
        QProgressBar::chunk {{ background-color: {GREEN}; border-radius: 2px; }}
        QComboBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 4px; padding: 4px 8px; color: {TEXT}; }}
        QLineEdit {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 4px; padding: 4px 8px; color: {TEXT}; }}
        QSpinBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 4px; padding: 3px 6px; color: {TEXT}; }}
    """


class CDPRViewport(gl.GLViewWidget):
    """
    Hardware-accelerated 3D OpenGL viewport rendering 500 mm frame, payload, and 8 cables.
    """

    def __init__(self, config: Optional[CDPRConfig] = None, parent=None):
        super().__init__(parent)
        self.config = config or DEFAULT_CONFIG
        self.kinematics = CDPRKinematics(config=self.config)

        self.setBackgroundColor(pg.mkColor(UITheme.BG))
        self.setCameraPosition(distance=0.95, elevation=25, azimuth=45)
        self.setMinimumSize(420, 380)

        self._build_frame()
        self._build_end_effector()
        self._build_cables()
        self._build_grid()

        # On-screen 2D HUD Axis Legend in top-left corner
        self.axis_legend = QtWidgets.QLabel(self)
        self.axis_legend.setText(
            "<span style='color:#ff4d4f; font-weight:bold;'>■ X</span> &nbsp; "
            "<span style='color:#52c41a; font-weight:bold;'>■ Y</span> &nbsp; "
            "<span style='color:#1890ff; font-weight:bold;'>■ Z</span>"
        )
        self.axis_legend.setStyleSheet(
            "background-color: rgba(22, 27, 34, 200); border: 1px solid #30363d; "
            "border-radius: 4px; padding: 4px 8px; font-size: 11px;"
        )
        self.axis_legend.move(10, 10)

    def _build_frame(self):
        A = self.kinematics.anchor_points
        top = [0, 1, 2, 3, 0]
        bot = [4, 5, 6, 7, 4]

        # Frame edges connecting outer anchors for Motors 1..8:
        # Top ring: M1 (Top FL) -> M6 (Top FR) -> M5 (Top BR) -> M2 (Top BL) -> M1
        top = [0, 5, 4, 1, 0]
        # Bottom ring: M4 (Bot FL) -> M8 (Bot FR) -> M7 (Bot BR) -> M3 (Bot BL) -> M4
        bot = [3, 7, 6, 2, 3]

        pts_top = np.array([A[i] for i in top], dtype=np.float32)
        self.addItem(gl.GLLinePlotItem(pos=pts_top, color=(0.6, 0.6, 0.6, 1.0), width=2.5, antialias=True))

        pts_bot = np.array([A[i] for i in bot], dtype=np.float32)
        self.addItem(gl.GLLinePlotItem(pos=pts_bot, color=(0.6, 0.6, 0.6, 1.0), width=2.5, antialias=True))

        # Vertical corner pillars connecting Top to Bottom matching pairs:
        # M1 (Top FL) to M4 (Bot FL): [0, 3]
        # M6 (Top FR) to M8 (Bot FR): [5, 7]
        # M5 (Top BR) to M7 (Bot BR): [4, 6]
        # M2 (Top BL) to M3 (Bot BL): [1, 2]
        pillars = [(0, 3), (5, 7), (4, 6), (1, 2)]
        for p1, p2 in pillars:
            pillar = np.array([A[p1], A[p2]], dtype=np.float32)
            self.addItem(gl.GLLinePlotItem(pos=pillar, color=(0.5, 0.5, 0.5, 0.8), width=1.8, antialias=True))

        self.addItem(gl.GLScatterPlotItem(pos=A.astype(np.float32), color=(1, 0.4, 0.2, 1), size=8))

        # ── Corner Labels M1..M8 in 3D Space ─────────────────────────────────
        corner_names = [
            "M1 (Top FL)",
            "M2 (Top BL)",
            "M3 (Bot BL)",
            "M4 (Bot FL)",
            "M5 (Top BR)",
            "M6 (Top FR)",
            "M7 (Bot BR)",
            "M8 (Bot FR)",
        ]
        font = QtGui.QFont("Segoe UI", 9, QtGui.QFont.Bold)
        for i, name in enumerate(corner_names):
            pos_offset = A[i] * 1.10
            txt = gl.GLTextItem(
                pos=pos_offset,
                text=name,
                color=(255, 180, 60, 255),
                font=font,
            )
            self.addItem(txt)

        # ── RGB Coordinate Axes (Red=+X, Green=+Y, Blue=+Z) ──────────────────
        axis = gl.GLAxisItem()
        axis.setSize(0.12, 0.12, 0.12)
        self.addItem(axis)

        # ── 3D Axis Labels (X, Y, Z) ─────────────────────────────────────────
        axis_font = QtGui.QFont("Segoe UI", 10, QtGui.QFont.Bold)
        axis_labels = [
            ([0.14, 0.0, 0.0], "+X", (255, 75, 75, 255)),    # Red for +X
            ([0.0, 0.14, 0.0], "+Y", (75, 230, 95, 255)),    # Green for +Y
            ([0.0, 0.0, 0.14], "+Z", (80, 160, 255, 255)),   # Blue for +Z
        ]
        for pos, text, col in axis_labels:
            txt_item = gl.GLTextItem(
                pos=np.array(pos, dtype=np.float32),
                text=text,
                color=col,
                font=axis_font,
            )
            self.addItem(txt_item)

    def _build_end_effector(self):
        verts = self.kinematics.ee_local.astype(np.float32)
        self._ee_faces = np.array([
            [0, 5, 4], [0, 4, 1],  # top (+z): M1, M6, M5, M2
            [3, 7, 6], [3, 6, 2],  # bottom (-z): M4, M8, M7, M3
            [0, 5, 7], [0, 7, 3],  # front (+y): M1, M6, M8, M4
            [1, 4, 6], [1, 6, 2],  # back (-y): M2, M5, M7, M3
            [0, 1, 2], [0, 2, 3],  # left (-x): M1, M2, M3, M4
            [5, 4, 6], [5, 6, 7],  # right (+x): M6, M5, M7, M8
        ], dtype=np.uint32)
        self._ee_colors = np.tile([0.34, 0.53, 1.0, 0.35], (len(self._ee_faces), 1)).astype(np.float32)

        self._ee_mesh = gl.GLMeshItem(
            vertexes=verts, faces=self._ee_faces, faceColors=self._ee_colors,
            smooth=False, drawEdges=True, edgeColor=(0.34, 0.69, 1.0, 0.9),
        )
        self.addItem(self._ee_mesh)
        self._ee_scatter = gl.GLScatterPlotItem(pos=verts, color=(0.2, 0.8, 1, 1), size=5)
        self.addItem(self._ee_scatter)

    def _build_cables(self):
        self._cable_lines: List[gl.GLLinePlotItem] = []
        self._swivel_arm_lines: List[gl.GLLinePlotItem] = []
        B0 = self.kinematics.compute_exit_tangent_points(np.zeros(3), np.eye(3))
        E = self.kinematics.ee_local
        has_swivel = getattr(self.kinematics, "use_swivel_pulleys", False)
        swivel_axes = getattr(self.kinematics, "swivel_axes", B0)
        for i in range(self.config.num_cables):
            if has_swivel:
                arm_pts = np.array([swivel_axes[i], B0[i]], dtype=np.float32)
                arm_line = gl.GLLinePlotItem(pos=arm_pts, color=(0.75, 0.55, 0.25, 0.85), width=2.2, antialias=True)
                self.addItem(arm_line)
                self._swivel_arm_lines.append(arm_line)
            pts = np.array([B0[i], E[i]], dtype=np.float32)
            line = gl.GLLinePlotItem(pos=pts, color=(0.3, 0.9, 0.3, 0.9), width=1.4, antialias=True)
            self.addItem(line)
            self._cable_lines.append(line)

    def _build_grid(self):
        grid = gl.GLGridItem()
        grid.setSize(0.5, 0.5, 0.5)
        grid.setSpacing(0.05, 0.05, 0.05)
        grid.setColor((80, 80, 80, 40))
        self.addItem(grid)

    def update_pose(self, P: np.ndarray, theta: np.ndarray, tensions: Optional[np.ndarray] = None):
        R = self.kinematics.euler_to_rotation_matrix(theta)
        E_global = (R @ self.kinematics.ee_local.T + P.reshape(3, 1)).T.astype(np.float32)

        self._ee_mesh.setMeshData(vertexes=E_global, faces=self._ee_faces, faceColors=self._ee_colors)
        self._ee_scatter.setData(pos=E_global)

        B = self.kinematics.compute_exit_tangent_points(P, R).astype(np.float32)
        if self._swivel_arm_lines:
            swivel_axes = self.kinematics.swivel_axes.astype(np.float32)
            for i, arm_line in enumerate(self._swivel_arm_lines):
                arm_line.setData(pos=np.array([swivel_axes[i], B[i]], dtype=np.float32))
        for i in range(self.config.num_cables):
            pts = np.array([B[i], E_global[i]], dtype=np.float32)
            if tensions is not None:
                T = tensions[i]
                if T < self.config.tension_min_n:
                    color = (1.0, 0.2, 0.2, 1.0)     # Slack (Red)
                elif T > self.config.tension_warn_n:
                    color = (1.0, 0.65, 0.0, 1.0)    # Warning (Orange)
                else:
                    color = (0.25, 0.73, 0.32, 0.9)   # Nominal (Green)
            else:
                color = (0.4, 0.4, 0.4, 0.8)
            self._cable_lines[i].setData(pos=pts, color=color)


class TensionGaugeWidget(QtWidgets.QWidget):
    """A vertical tension gauge with numerical readouts and dynamic color styling."""

    def __init__(self, index: int, max_tension: float = 50.0, parent=None):
        super().__init__(parent)
        self.index = index
        self.max_tension = max_tension

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        self.label_value = QtWidgets.QLabel("0.0 N")
        self.label_value.setAlignment(QtCore.Qt.AlignCenter)
        self.label_value.setStyleSheet(f"font-size: 12px; font-weight: bold; color: {UITheme.GREEN};")
        layout.addWidget(self.label_value)

        self.bar = QtWidgets.QProgressBar()
        self.bar.setOrientation(QtCore.Qt.Vertical)
        self.bar.setRange(0, int(self.max_tension))
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(28)
        self.bar.setMinimumHeight(135)
        layout.addWidget(self.bar, alignment=QtCore.Qt.AlignHCenter)

        labels = [
            "M1 (T-FL)", "M2 (T-BL)", "M3 (B-BL)", "M4 (B-FL)",
            "M5 (T-BR)", "M6 (T-FR)", "M7 (B-BR)", "M8 (B-FR)",
        ]
        lbl_text = labels[index] if index < len(labels) else f"M{index+1}"
        self.label_name = QtWidgets.QLabel(lbl_text)
        self.label_name.setAlignment(QtCore.Qt.AlignCenter)
        self.label_name.setStyleSheet("font-size: 10px; font-weight: bold; color: #8b949e;")
        layout.addWidget(self.label_name)

    def set_tension(self, value: float):
        clamped = max(0.0, min(value, self.max_tension))
        self.bar.setValue(int(clamped))
        self.label_value.setText(f"{value:.1f}")

        if value < T_MIN:
            color = UITheme.RED
        elif value > T_WARN:
            color = UITheme.ORANGE
        else:
            color = UITheme.GREEN

        self.label_value.setStyleSheet(f"font-size: 12px; font-weight: bold; color: {color};")
        self.bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {color}; border-radius: 2px; }}"
            f"QProgressBar {{ border: 1px solid {UITheme.BORDER}; border-radius: 3px; background: {UITheme.PANEL}; }}"
        )


class TensionMonitorPanel(QtWidgets.QGroupBox):
    """8-channel tension gauge monitor with slack warning alarm banner."""

    def __init__(self, num_cables: int = 8, parent=None):
        super().__init__("Cable Tensions (N)", parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(4)

        bars_layout = QtWidgets.QHBoxLayout()
        bars_layout.setSpacing(4)
        self.gauges: List[TensionGaugeWidget] = []
        for i in range(num_cables):
            gauge = TensionGaugeWidget(i, max_tension=T_MAX)
            bars_layout.addWidget(gauge)
            self.gauges.append(gauge)

        layout.addLayout(bars_layout)

        self.slack_alarm = QtWidgets.QLabel("")
        self.slack_alarm.setAlignment(QtCore.Qt.AlignCenter)
        self.slack_alarm.setStyleSheet("background-color: transparent;")
        layout.addWidget(self.slack_alarm)

    def update_tensions(self, tensions: np.ndarray):
        slack = []
        for i, gauge in enumerate(self.gauges):
            t = float(tensions[i])
            gauge.set_tension(t)
            if t < T_MIN:
                slack.append(i)

        if slack:
            names = ", ".join(f"C{c}" for c in slack)
            self.slack_alarm.setText(f"⚠ SLACK ALARM: {names}")
            self.slack_alarm.setStyleSheet(
                f"background-color: #3b1010; color: {UITheme.RED}; font-size: 13px; font-weight: 900; padding: 4px; border-radius: 4px;"
            )
        else:
            self.slack_alarm.setText("")
            self.slack_alarm.setStyleSheet("background-color: transparent;")


class SetpointPanel(QtWidgets.QGroupBox):
    """6-DOF Setpoint slider controls (X/Y/Z in mm, Roll/Pitch/Yaw in degrees)."""

    setpoint_changed = QtCore.pyqtSignal(np.ndarray)

    def __init__(self, frame_side_m: float = 0.500, parent=None):
        super().__init__("Setpoint (Workspace ±250 mm / ±30°)", parent)
        self.frame_side_m = frame_side_m
        self._pending = np.zeros(6, dtype=np.float64)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setSpacing(6)

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)

        half_s_mm = (frame_side_m / 2.0) * 1000.0  # 250 mm
        labels = ["X (mm)", "Y (mm)", "Z (mm)", "Roll (°)", "Pitch (°)", "Yaw (°)"]
        ranges = [(-half_s_mm, half_s_mm)] * 3 + [(-30, 30)] * 3

        self.sliders: List[QtWidgets.QSlider] = []
        self.val_labels: List[QtWidgets.QLabel] = []

        for i, (name, (lo, hi)) in enumerate(zip(labels, ranges)):
            lbl = QtWidgets.QLabel(name)
            grid.addWidget(lbl, i // 3, (i % 3) * 3)

            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(int(lo), int(hi))
            slider.setValue(0)
            grid.addWidget(slider, i // 3, (i % 3) * 3 + 1)

            val_lbl = QtWidgets.QLabel("0")
            val_lbl.setFixedWidth(42)
            val_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            val_lbl.setStyleSheet(f"color: {UITheme.ACCENT}; font-weight: bold;")
            grid.addWidget(val_lbl, i // 3, (i % 3) * 3 + 2)

            slider.valueChanged.connect(lambda v, idx=i, l=val_lbl: self._on_slider(idx, v, l))
            self.sliders.append(slider)
            self.val_labels.append(val_lbl)

        outer.addLayout(grid)

        # Button Row
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)

        self.btn_send = QtWidgets.QPushButton("▶ Send Setpoint")
        self.btn_send.setObjectName("send")
        self.btn_send.setMinimumHeight(32)
        btn_row.addWidget(self.btn_send)

        self.btn_reset = QtWidgets.QPushButton("⟲ Reset to Centre")
        self.btn_reset.setObjectName("reset")
        self.btn_reset.setMinimumHeight(32)
        btn_row.addWidget(self.btn_reset)

        self.motion_label = QtWidgets.QLabel("AT ORIGIN")
        self.motion_label.setAlignment(QtCore.Qt.AlignCenter)
        self.motion_label.setStyleSheet(
            f"color: {UITheme.GREEN}; font-weight: 900; font-size: 12px; border: 1px solid {UITheme.GREEN}; border-radius: 4px; padding: 4px 8px;"
        )
        btn_row.addWidget(self.motion_label)

        outer.addLayout(btn_row)

        self.pending_label = QtWidgets.QLabel("Pending: [0, 0, 0 mm, 0°, 0°, 0°]")
        self.pending_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        outer.addWidget(self.pending_label)

    def _on_slider(self, idx: int, value: int, label: QtWidgets.QLabel):
        label.setText(str(value))
        if idx < 3:
            self._pending[idx] = value / 1000.0
        else:
            self._pending[idx] = np.radians(float(value))

        mm = self._pending[:3] * 1000.0
        deg = np.degrees(self._pending[3:6])
        self.pending_label.setText(
            f"Pending: [{mm[0]:.0f}, {mm[1]:.0f}, {mm[2]:.0f} mm,  "
            f"{deg[0]:.0f}°, {deg[1]:.0f}°, {deg[2]:.0f}°]"
        )

    def get_pending_setpoint(self) -> np.ndarray:
        return self._pending.copy()

    def reset_sliders(self):
        self._pending[:] = 0.0
        for s in self.sliders:
            s.blockSignals(True)
            s.setValue(0)
            s.blockSignals(False)
        for l in self.val_labels:
            l.setText("0")
        self.pending_label.setText("Pending: [0, 0, 0 mm, 0°, 0°, 0°]")

    def update_setpoint_from_gamepad(self, pose: np.ndarray):
        """Update slider positions to mirror real-time gamepad setpoint."""
        self._pending[:] = pose[:6]
        for i, s in enumerate(self.sliders):
            s.blockSignals(True)
            if i < 3:
                val = int(pose[i] * 1000.0)
                s.setValue(val)
                self.val_labels[i].setText(str(val))
            else:
                deg = int(np.degrees(pose[i]))
                s.setValue(deg)
                self.val_labels[i].setText(str(deg))
            s.blockSignals(False)

        mm = self._pending[:3] * 1000.0
        deg = np.degrees(self._pending[3:6])
        self.pending_label.setText(
            f"Active: [{mm[0]:.0f}, {mm[1]:.0f}, {mm[2]:.0f} mm,  "
            f"{deg[0]:.0f}°, {deg[1]:.0f}°, {deg[2]:.0f}°]"
        )


class JoystickCrosshairWidget(QtWidgets.QWidget):
    """2D graphic widget rendering real-time joystick puck displacement inside circular boundary."""

    def __init__(self, title: str = "Stick", parent=None):
        super().__init__(parent)
        self.title = title
        self._x = 0.0
        self._y = 0.0
        self.setFixedSize(110, 110)

    def set_deflection(self, x: float, y: float):
        self._x = float(np.clip(x, -1.0, 1.0))
        self._y = float(np.clip(y, -1.0, 1.0))
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        w = self.width()
        h = self.height()
        cx = w / 2.0
        cy = (h - 16.0) / 2.0
        radius = min(cx, cy) - 6.0

        # Background base
        painter.setBrush(QtGui.QBrush(QtGui.QColor(UITheme.PANEL)))
        painter.setPen(QtGui.QPen(QtGui.QColor(UITheme.BORDER), 1.5))
        painter.drawEllipse(QtCore.QPointF(cx, cy), radius, radius)

        # Concentric deadzone ring
        painter.setPen(QtGui.QPen(QtGui.QColor(UITheme.BORDER), 1.0, QtCore.Qt.DotLine))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawEllipse(QtCore.QPointF(cx, cy), radius * 0.15, radius * 0.15)

        # Reticle Crosshair
        painter.setPen(QtGui.QPen(QtGui.QColor(70, 80, 95, 180), 1.0, QtCore.Qt.DashLine))
        painter.drawLine(QtCore.QPointF(cx - radius, cy), QtCore.QPointF(cx + radius, cy))
        painter.drawLine(QtCore.QPointF(cx, cy - radius), QtCore.QPointF(cx, cy + radius))

        # Stick puck position
        puck_x = cx + self._x * (radius * 0.85)
        puck_y = cy - self._y * (radius * 0.85)

        # Dynamic color based on deflection magnitude
        mag = np.hypot(self._x, self._y)
        if mag > 0.05:
            puck_col = QtGui.QColor(UITheme.ACCENT)
        else:
            puck_col = QtGui.QColor(UITheme.TEXT)

        # Outer glow
        glow = QtGui.QColor(puck_col)
        glow.setAlpha(60)
        painter.setBrush(QtGui.QBrush(glow))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawEllipse(QtCore.QPointF(puck_x, puck_y), 11.0, 11.0)

        # Center puck dot
        painter.setBrush(QtGui.QBrush(puck_col))
        painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.2))
        painter.drawEllipse(QtCore.QPointF(puck_x, puck_y), 6.5, 6.5)

        # Subtitle label
        painter.setPen(QtGui.QColor(UITheme.TEXT))
        painter.setFont(QtGui.QFont("Segoe UI", 8, QtGui.QFont.Bold))
        painter.drawText(QtCore.QRectF(0, h - 16, w, 16), QtCore.Qt.AlignCenter, self.title)


class GamepadMonitorPanel(QtWidgets.QGroupBox):
    """
    Real-time Dual-Joystick controller visualizer, connection status, homing, and sensitivity tuning.
    """

    rescan_requested = QtCore.pyqtSignal()
    homing_requested = QtCore.pyqtSignal()
    landing_requested = QtCore.pyqtSignal()
    sensitivity_changed = QtCore.pyqtSignal(float, float)  # trans_mps, rot_radps

    def __init__(self, parent=None):
        super().__init__("🎮 Dual-Joystick Controller & Rig Homing", parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(6)

        # Header Status Bar
        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(6)

        self.badge_status = QtWidgets.QLabel("🎮 Detecting Controller…")
        self.badge_status.setStyleSheet(
            f"color: {UITheme.YELLOW}; font-weight: bold; font-size: 11px; background: {UITheme.PANEL}; padding: 3px 8px; border-radius: 4px; border: 1px solid {UITheme.BORDER};"
        )
        top_row.addWidget(self.badge_status, stretch=1)

        self.btn_rescan = QtWidgets.QPushButton("🔄 Rescan")
        self.btn_rescan.setFixedHeight(26)
        self.btn_rescan.clicked.connect(self.rescan_requested.emit)
        top_row.addWidget(self.btn_rescan)

        self.btn_home = QtWidgets.QPushButton("🏠 Lift")
        self.btn_home.setFixedHeight(26)
        self.btn_home.setToolTip("Lift from ground to center calibration pose")
        self.btn_home.setStyleSheet(f"background-color: #1f3a5f; color: white; font-weight: bold; border-color: {UITheme.ACCENT};")
        self.btn_home.clicked.connect(self.homing_requested.emit)
        top_row.addWidget(self.btn_home)

        self.btn_land = QtWidgets.QPushButton("🛬 Land")
        self.btn_land.setFixedHeight(26)
        self.btn_land.setToolTip("Controlled return to center and floor landing descent")
        self.btn_land.setStyleSheet("background-color: #3b2300; color: #f0883e; font-weight: bold; border-color: #d29922;")
        self.btn_land.clicked.connect(self.landing_requested.emit)
        top_row.addWidget(self.btn_land)
        layout.addLayout(top_row)

        # Dual Stick Widgets Row
        sticks_row = QtWidgets.QHBoxLayout()
        sticks_row.setAlignment(QtCore.Qt.AlignCenter)
        sticks_row.setSpacing(20)

        self.stick_left = JoystickCrosshairWidget(title="Left: X / Y Trans")
        sticks_row.addWidget(self.stick_left)

        self.stick_right = JoystickCrosshairWidget(title="Right: Yaw / Z")
        sticks_row.addWidget(self.stick_right)

        layout.addLayout(sticks_row)

        # Sensitivity Tuning Sliders Row
        sens_box = QtWidgets.QHBoxLayout()
        sens_box.setSpacing(8)

        sens_box.addWidget(QtWidgets.QLabel("Speed:"))
        self.slider_trans = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_trans.setRange(10, 80)  # 10 to 80 mm/s
        self.slider_trans.setValue(35)
        sens_box.addWidget(self.slider_trans)

        self.lbl_trans_val = QtWidgets.QLabel("35 mm/s")
        self.lbl_trans_val.setFixedWidth(52)
        self.lbl_trans_val.setStyleSheet(f"color: {UITheme.ACCENT}; font-size: 11px; font-weight: bold;")
        sens_box.addWidget(self.lbl_trans_val)

        sens_box.addWidget(QtWidgets.QLabel("Rot:"))
        self.slider_rot = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_rot.setRange(5, 45)  # 5 to 45 deg/s
        self.slider_rot.setValue(15)
        sens_box.addWidget(self.slider_rot)

        self.lbl_rot_val = QtWidgets.QLabel("15°/s")
        self.lbl_rot_val.setFixedWidth(40)
        self.lbl_rot_val.setStyleSheet(f"color: {UITheme.ACCENT}; font-size: 11px; font-weight: bold;")
        sens_box.addWidget(self.lbl_rot_val)

        self.slider_trans.valueChanged.connect(self._on_sens_slider_changed)
        self.slider_rot.valueChanged.connect(self._on_sens_slider_changed)

        layout.addLayout(sens_box)

        # Speed Multiplier & Pose Telemetry Row
        status_row = QtWidgets.QHBoxLayout()
        self.speed_badge = QtWidgets.QLabel("Speed: ⚡ Normal (1.0x)")
        self.speed_badge.setStyleSheet(
            f"color: {UITheme.GREEN}; font-weight: bold; font-size: 11px; background: {UITheme.PANEL}; padding: 2px 6px; border-radius: 3px;"
        )
        status_row.addWidget(self.speed_badge)

        self.pose_readout = QtWidgets.QLabel("Target: [0, 0, 0 mm | 0°, 0°, 0°]")
        self.pose_readout.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.pose_readout.setStyleSheet(f"color: {UITheme.ACCENT}; font-weight: bold; font-size: 11px;")
        status_row.addWidget(self.pose_readout)
        layout.addLayout(status_row)

        # Controller Mapping Guide Text
        guide = QtWidgets.QLabel("🎮 Left: X/Y  •  Right: Z/Yaw  •  D-Pad: Roll/Pitch  •  A: Zero  •  B: ESTOP  •  LB: Creep  •  RB: Turbo")
        guide.setStyleSheet("color: #6e7681; font-size: 10px; font-style: italic;")
        guide.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(guide)

    def _on_sens_slider_changed(self):
        v_trans = self.slider_trans.value()
        v_rot = self.slider_rot.value()
        self.lbl_trans_val.setText(f"{v_trans} mm/s")
        self.lbl_rot_val.setText(f"{v_rot}°/s")
        self.sensitivity_changed.emit(v_trans / 1000.0, np.radians(float(v_rot)))

    def update_gamepad_state(self, state: GamepadState, target_pose: np.ndarray):
        """Update live crosshairs, device status, and target coordinate text."""
        if state.is_connected:
            self.badge_status.setText(f"🎮 Connected: {state.device_name}")
            self.badge_status.setStyleSheet(
                f"color: {UITheme.GREEN}; font-weight: bold; font-size: 11px; background: #122b18; padding: 3px 8px; border-radius: 4px; border: 1px solid {UITheme.GREEN};"
            )
        else:
            self.badge_status.setText(f"🎮 {state.device_name}")
            self.badge_status.setStyleSheet(
                f"color: {UITheme.YELLOW}; font-weight: bold; font-size: 11px; background: {UITheme.PANEL}; padding: 3px 8px; border-radius: 4px; border: 1px solid {UITheme.BORDER};"
            )

        self.stick_left.set_deflection(state.left_stick_x, state.left_stick_y)
        self.stick_right.set_deflection(state.right_stick_x, state.right_stick_y)

        if state.btn_rb:
            self.speed_badge.setText("Speed: 🚀 Turbo (2.0x)")
            self.speed_badge.setStyleSheet(f"color: {UITheme.ORANGE}; font-weight: bold; font-size: 11px;")
        elif state.btn_lb:
            self.speed_badge.setText("Speed: 🐢 Creep (0.25x)")
            self.speed_badge.setStyleSheet(f"color: {UITheme.ACCENT}; font-weight: bold; font-size: 11px;")
        else:
            self.speed_badge.setText("Speed: ⚡ Normal (1.0x)")
            self.speed_badge.setStyleSheet(f"color: {UITheme.GREEN}; font-weight: bold; font-size: 11px;")

        mm = target_pose[:3] * 1000.0
        deg = np.degrees(target_pose[3:6])
        self.pose_readout.setText(
            f"Target: [{mm[0]:.0f}, {mm[1]:.0f}, {mm[2]:.0f} mm | "
            f"{deg[0]:.0f}°, {deg[1]:.0f}°, {deg[2]:.0f}°]"
        )


class TrajectoryControlPanel(QtWidgets.QGroupBox):
    """Mission trajectory selection and manual calibration controls."""

    def __init__(self, parent=None):
        super().__init__("Autonomous Mission & Calibration", parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(6)

        # Action Buttons: Lift-to-Centre & Return-to-Floor Landing
        calib_row = QtWidgets.QHBoxLayout()
        calib_row.setSpacing(6)
        self.btn_calibrate = QtWidgets.QPushButton("🏠 Lift to Centre (Calibrate)")
        self.btn_calibrate.setMinimumHeight(34)
        self.btn_calibrate.setStyleSheet(
            f"background-color: #1f3a5f; color: white; font-weight: bold; font-size: 11px; border: 1px solid {UITheme.ACCENT}; border-radius: 4px;"
        )
        calib_row.addWidget(self.btn_calibrate)

        self.btn_land = QtWidgets.QPushButton("🛬 Return to Floor & Land")
        self.btn_land.setMinimumHeight(34)
        self.btn_land.setStyleSheet(
            "background-color: #3b2300; color: #f0883e; font-weight: bold; font-size: 11px; border: 1px solid #d29922; border-radius: 4px;"
        )
        calib_row.addWidget(self.btn_land)
        layout.addLayout(calib_row)

        # Mission Profile Selector Row
        mission_row = QtWidgets.QHBoxLayout()
        mission_row.setSpacing(6)
        self.combo = QtWidgets.QComboBox()
        self.combo.addItem("4-Stage Mission Profile (60s)", "four_stage_mission")
        self.combo.addItem("Attitude Validation Profile (50s)", "attitude_validation")
        self.combo.addItem("Hardware Homing Lift-Off (7.0s)", "homing")
        self.combo.addItem("Return to Floor & Land (13.0s)", "landing")
        self.combo.addItem("Manual Setpoint Hover", "hover")
        self.combo.addItem("🎯 IBVS Vision Docking", "ibvs_docking")
        mission_row.addWidget(self.combo, stretch=1)

        self.btn_mission = QtWidgets.QPushButton("🚀 Execute Mission")
        self.btn_mission.setObjectName("mission")
        self.btn_mission.setMinimumHeight(30)
        mission_row.addWidget(self.btn_mission)

        self.status_label = QtWidgets.QLabel("READY")
        self.status_label.setStyleSheet("color: #8b949e; font-weight: bold; font-size: 11px;")
        mission_row.addWidget(self.status_label)

        layout.addLayout(mission_row)


class StreamRecorderPanel(QtWidgets.QGroupBox):
    """
    Compact two-button Video Stream Recorder section on the main front page.
    Records the live Jetson camera stream into ./videos_run/.
    """

    record_requested = QtCore.pyqtSignal()
    stop_requested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("🎥 Video Stream Recording (videos_run)", parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setSpacing(8)

        self.btn_record = QtWidgets.QPushButton("⏺ Record")
        self.btn_record.setMinimumHeight(32)
        self.btn_record.setToolTip("Start recording live camera stream to ./videos_run/")
        self.btn_record.setStyleSheet(
            f"background-color: #3d1418; color: #ff7b72; font-weight: bold; font-size: 12px; "
            f"border: 1px solid {UITheme.RED}; border-radius: 4px; padding: 4px 14px;"
        )
        self.btn_record.clicked.connect(self.record_requested.emit)
        layout.addWidget(self.btn_record)

        self.btn_stop = QtWidgets.QPushButton("⏹ Stop")
        self.btn_stop.setMinimumHeight(32)
        self.btn_stop.setToolTip("Stop recording and save MP4 file to ./videos_run/")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet(
            f"background-color: {UITheme.PANEL}; color: #8b949e; font-weight: bold; font-size: 12px; "
            f"border: 1px solid {UITheme.BORDER}; border-radius: 4px; padding: 4px 14px;"
        )
        self.btn_stop.clicked.connect(self.stop_requested.emit)
        layout.addWidget(self.btn_stop)

        self.lbl_status = QtWidgets.QLabel("⚪ Ready (./videos_run/)")
        self.lbl_status.setStyleSheet("color: #8b949e; font-weight: bold; font-size: 11px;")
        layout.addWidget(self.lbl_status, stretch=1)

    @QtCore.pyqtSlot(bool, str)
    def update_recording_state(self, is_recording: bool, status_text: str):
        self.btn_record.setEnabled(not is_recording)
        self.btn_stop.setEnabled(is_recording)
        self.lbl_status.setText(status_text)
        if is_recording:
            self.btn_record.setStyleSheet(
                f"background-color: {UITheme.PANEL}; color: #6e7681; font-weight: bold; font-size: 12px; "
                f"border: 1px solid {UITheme.BORDER}; border-radius: 4px; padding: 4px 14px;"
            )
            self.btn_stop.setStyleSheet(
                f"background-color: #b62324; color: white; font-weight: bold; font-size: 12px; "
                f"border: 1px solid {UITheme.RED}; border-radius: 4px; padding: 4px 14px;"
            )
            self.lbl_status.setStyleSheet(f"color: {UITheme.RED}; font-weight: bold; font-size: 11px;")
        else:
            self.btn_record.setStyleSheet(
                f"background-color: #3d1418; color: #ff7b72; font-weight: bold; font-size: 12px; "
                f"border: 1px solid {UITheme.RED}; border-radius: 4px; padding: 4px 14px;"
            )
            self.btn_stop.setStyleSheet(
                f"background-color: {UITheme.PANEL}; color: #8b949e; font-weight: bold; font-size: 12px; "
                f"border: 1px solid {UITheme.BORDER}; border-radius: 4px; padding: 4px 14px;"
            )
            color = UITheme.GREEN if status_text.startswith("✅") else "#8b949e"
            self.lbl_status.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 11px;")


class ActuatorStatusPanel(QtWidgets.QGroupBox):
    """
    8-Channel Actuator Cable Length Feedback & MCU Encoder Tracking Panel.
    Displays Target Length (L_target), Measured Real-Time Length (L_actual),
    Tracking Error (Delta L = L_target - L_actual), and Raw Encoder Ticks.
    """

    def __init__(self, num_cables: int = 8, parent=None):
        super().__init__("Actuator Cable Lengths & Real-Time MCU Feedback", parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(3)

        # Header Row
        header_layout = QtWidgets.QHBoxLayout()
        header_layout.setSpacing(6)

        lbl_h_id = QtWidgets.QLabel("Motor")
        lbl_h_id.setFixedWidth(68)
        lbl_h_id.setStyleSheet("font-size: 10px; font-weight: bold; color: #8b949e;")
        header_layout.addWidget(lbl_h_id)

        lbl_h_target = QtWidgets.QLabel("Target")
        lbl_h_target.setFixedWidth(64)
        lbl_h_target.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        lbl_h_target.setStyleSheet("font-size: 10px; font-weight: bold; color: #8b949e;")
        header_layout.addWidget(lbl_h_target)

        lbl_h_meas = QtWidgets.QLabel("MCU Measured")
        lbl_h_meas.setFixedWidth(84)
        lbl_h_meas.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        lbl_h_meas.setStyleSheet(f"font-size: 10px; font-weight: bold; color: {UITheme.ACCENT};")
        header_layout.addWidget(lbl_h_meas)

        lbl_h_err = QtWidgets.QLabel("Error ΔL")
        lbl_h_err.setFixedWidth(62)
        lbl_h_err.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        lbl_h_err.setStyleSheet("font-size: 10px; font-weight: bold; color: #8b949e;")
        header_layout.addWidget(lbl_h_err)

        lbl_h_ticks = QtWidgets.QLabel("Ticks")
        lbl_h_ticks.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        lbl_h_ticks.setStyleSheet("font-size: 10px; font-weight: bold; color: #8b949e;")
        header_layout.addWidget(lbl_h_ticks)

        layout.addLayout(header_layout)

        # 8 Rows for Motors M1..M8
        motor_tags = [
            ("M1", "TOP FL", UITheme.ACCENT),
            ("M2", "TOP BL", UITheme.ACCENT),
            ("M3", "BOT BL", UITheme.YELLOW),
            ("M4", "BOT FL", UITheme.YELLOW),
            ("M5", "TOP BR", UITheme.ACCENT),
            ("M6", "TOP FR", UITheme.ACCENT),
            ("M7", "BOT BR", UITheme.YELLOW),
            ("M8", "BOT FR", UITheme.YELLOW),
        ]
        self.rows = []
        for i in range(num_cables):
            row_layout = QtWidgets.QHBoxLayout()
            row_layout.setSpacing(6)

            m_num, m_loc, color_tag = motor_tags[i] if i < len(motor_tags) else (f"M{i+1}", "ACT", UITheme.ACCENT)
            lbl_id = QtWidgets.QLabel(f"{m_num} [{m_loc}]")
            lbl_id.setFixedWidth(68)
            lbl_id.setStyleSheet(f"font-size: 10px; font-weight: bold; color: {color_tag};")
            row_layout.addWidget(lbl_id)

            lbl_target = QtWidgets.QLabel("—")
            lbl_target.setFixedWidth(64)
            lbl_target.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            lbl_target.setStyleSheet("font-size: 11px; font-weight: 600; color: #c9d1d9;")
            row_layout.addWidget(lbl_target)

            lbl_meas = QtWidgets.QLabel("—")
            lbl_meas.setFixedWidth(84)
            lbl_meas.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            lbl_meas.setStyleSheet(f"font-size: 11px; font-weight: bold; color: {UITheme.GREEN};")
            row_layout.addWidget(lbl_meas)

            lbl_err = QtWidgets.QLabel("—")
            lbl_err.setFixedWidth(62)
            lbl_err.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            lbl_err.setStyleSheet("font-size: 11px; font-weight: bold; color: #8b949e;")
            row_layout.addWidget(lbl_err)

            lbl_ticks = QtWidgets.QLabel("—")
            lbl_ticks.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            lbl_ticks.setStyleSheet("font-size: 11px; color: #8b949e; font-family: monospace;")
            row_layout.addWidget(lbl_ticks)

            layout.addLayout(row_layout)
            self.rows.append({
                "target": lbl_target,
                "meas": lbl_meas,
                "err": lbl_err,
                "ticks": lbl_ticks,
            })

        info = QtWidgets.QLabel("Scale: 0.0393 mm/tick • Top (M1,M2,M5,M6)=279.0mm • Bottom (M3,M4,M7,M8)=138.9mm")
        info.setStyleSheet("color: #6e7681; font-size: 10px; font-style: italic;")
        info.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(info)

    def update_lengths(self, lengths_m: np.ndarray):
        """Fallback updater for target lengths only."""
        for i, row in enumerate(self.rows):
            if i < len(lengths_m):
                row["target"].setText(f"{float(lengths_m[i]) * 1000.0:.1f} mm")

    def update_feedback(self, target_lengths_m: np.ndarray, measured_lengths_m: np.ndarray, ticks: np.ndarray):
        """Update live target lengths, MCU measured lengths, tracking errors, and raw ticks."""
        for i in range(len(self.rows)):
            t_mm = float(target_lengths_m[i]) * 1000.0 if i < len(target_lengths_m) else 0.0
            m_mm = float(measured_lengths_m[i]) * 1000.0 if i < len(measured_lengths_m) else 0.0
            err_mm = t_mm - m_mm
            raw_ticks = int(ticks[i]) if i < len(ticks) else 0

            self.rows[i]["target"].setText(f"{t_mm:.1f} mm")
            self.rows[i]["meas"].setText(f"{m_mm:.1f} mm")
            self.rows[i]["ticks"].setText(f"{raw_ticks:+d}")

            self.rows[i]["err"].setText(f"{err_mm:+.1f} mm")
            if abs(err_mm) <= 1.0:
                self.rows[i]["err"].setStyleSheet(f"font-size: 11px; font-weight: bold; color: {UITheme.GREEN};")
            elif abs(err_mm) <= 5.0:
                self.rows[i]["err"].setStyleSheet(f"font-size: 11px; font-weight: bold; color: {UITheme.YELLOW};")
            else:
                self.rows[i]["err"].setStyleSheet(f"font-size: 11px; font-weight: bold; color: {UITheme.RED};")


class SystemStatusPanel(QtWidgets.QGroupBox):
    """Serial communication, diagnostics, and Emergency Stop controls."""

    def __init__(self, parent=None):
        super().__init__("Hardware Link & Diagnostics", parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(6)

        port_row = QtWidgets.QHBoxLayout()
        self.port_combo = QtWidgets.QComboBox()
        self.port_combo.setMinimumWidth(110)
        port_row.addWidget(QtWidgets.QLabel("Port:"))
        port_row.addWidget(self.port_combo, stretch=1)

        self.btn_rescan_ports = QtWidgets.QPushButton("🔄")
        self.btn_rescan_ports.setFixedWidth(28)
        self.btn_rescan_ports.setToolTip("Rescan Serial COM Ports")
        port_row.addWidget(self.btn_rescan_ports)

        self.btn_connect = QtWidgets.QPushButton("Connect")
        port_row.addWidget(self.btn_connect)
        layout.addLayout(port_row)

        self.badge_connection = QtWidgets.QLabel("🔴 OFFLINE (SIMULATION MODE)")
        self.badge_connection.setAlignment(QtCore.Qt.AlignCenter)
        self.badge_connection.setStyleSheet(
            f"color: {UITheme.YELLOW}; font-weight: bold; font-size: 11px; background: {UITheme.PANEL}; padding: 4px 8px; border-radius: 4px; border: 1px solid {UITheme.BORDER};"
        )
        layout.addWidget(self.badge_connection)

        self.lbl_telemetry_stats = QtWidgets.QLabel("Telemetry: RX 0 pkts (0.0 Hz) • TX 0 pkts")
        self.lbl_telemetry_stats.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.lbl_telemetry_stats.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.lbl_telemetry_stats)

        self.lbl_heartbeat = QtWidgets.QLabel("Heartbeat: —")
        self.lbl_heartbeat.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.lbl_heartbeat.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.lbl_heartbeat)

        # Flight Lifecycle Buttons: Calibration Lift & Controlled Floor Landing
        flight_row = QtWidgets.QHBoxLayout()
        flight_row.setSpacing(6)

        self.btn_calibrate = QtWidgets.QPushButton("🏠 Lift to Centre")
        self.btn_calibrate.setObjectName("calibrate")
        self.btn_calibrate.setMinimumHeight(40)
        self.btn_calibrate.setStyleSheet(
            f"background-color: #1a5c2d; border: 2px solid {UITheme.GREEN}; color: white; font-weight: bold; font-size: 12px; border-radius: 4px; padding: 4px 6px;"
        )
        flight_row.addWidget(self.btn_calibrate)

        self.btn_land = QtWidgets.QPushButton("🛬 Land on Floor")
        self.btn_land.setObjectName("land")
        self.btn_land.setMinimumHeight(40)
        self.btn_land.setStyleSheet(
            "background-color: #3b2300; border: 2px solid #d29922; color: #f0883e; font-weight: bold; font-size: 12px; border-radius: 4px; padding: 4px 6px;"
        )
        flight_row.addWidget(self.btn_land)
        layout.addLayout(flight_row)

        self.btn_estop = QtWidgets.QPushButton("⚠  EMERGENCY STOP (ESTOP)")
        self.btn_estop.setObjectName("estop")
        self.btn_estop.setMinimumHeight(38)
        layout.addWidget(self.btn_estop)

    def update_diagnostics(self, diag: dict):
        """Update live hardware communication status and telemetry statistics."""
        if not diag or not diag.get("connected", False):
            self.badge_connection.setText("🔴 OFFLINE (SIMULATION MODE)")
            self.badge_connection.setStyleSheet(
                f"color: {UITheme.YELLOW}; font-weight: bold; font-size: 11px; background: {UITheme.PANEL}; padding: 4px 8px; border-radius: 4px; border: 1px solid {UITheme.BORDER};"
            )
            self.btn_connect.setText("Connect")
            self.lbl_telemetry_stats.setText("Telemetry: Simulation Mode Active")
            self.lbl_heartbeat.setText("Heartbeat: Simulation Clock")
        elif diag.get("receiving", False):
            hz = diag.get("rx_rate_hz", 0.0)
            rx = diag.get("rx_count", 0)
            tx = diag.get("tx_count", 0)
            ms = diag.get("last_rx_ms_ago", 0.0)
            self.badge_connection.setText(f"🟢 CONNECTED & STREAMING ({hz:.0f} Hz)")
            self.badge_connection.setStyleSheet(
                f"color: {UITheme.GREEN}; font-weight: bold; font-size: 11px; background: #122b18; padding: 4px 8px; border-radius: 4px; border: 1px solid {UITheme.GREEN};"
            )
            self.btn_connect.setText("Disconnect")
            self.lbl_telemetry_stats.setText(f"Telemetry: RX {rx:,} pkts ({hz:.1f} Hz) • TX {tx:,} pkts")
            self.lbl_heartbeat.setText(f"Heartbeat: {ms:.1f} ms latency (OK)")
        else:
            rx = diag.get("rx_count", 0)
            tx = diag.get("tx_count", 0)
            self.badge_connection.setText("🟡 PORT OPEN (WAITING FOR TELEMETRY)")
            self.badge_connection.setStyleSheet(
                f"color: {UITheme.YELLOW}; font-weight: bold; font-size: 11px; background: #2d2410; padding: 4px 8px; border-radius: 4px; border: 1px solid {UITheme.YELLOW};"
            )
            self.btn_connect.setText("Disconnect")
            self.lbl_telemetry_stats.setText(f"Telemetry: RX {rx:,} pkts • TX {tx:,} pkts")
            self.lbl_heartbeat.setText("Heartbeat: Waiting for MCU stream…")


class DockingStatusPanel(QtWidgets.QGroupBox):
    """
    IBVS Vision Docking Status Panel.
    Displays docking state machine phase, target detection, tracking error,
    standoff distance, and vision link health.
    """

    def __init__(self, parent=None):
        super().__init__("🎯 IBVS Vision Docking Status", parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(4)

        # Docking State Badge
        self.badge_state = QtWidgets.QLabel("⭕ IDLE")
        self.badge_state.setAlignment(QtCore.Qt.AlignCenter)
        self.badge_state.setStyleSheet(
            f"color: #8b949e; font-weight: 900; font-size: 13px; background: {UITheme.PANEL}; "
            f"padding: 6px 10px; border-radius: 4px; border: 1px solid {UITheme.BORDER};"
        )
        layout.addWidget(self.badge_state)

        # Status Grid
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(3)

        def make_label(text):
            lbl = QtWidgets.QLabel(text)
            lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
            return lbl

        def make_value(text="—"):
            lbl = QtWidgets.QLabel(text)
            lbl.setStyleSheet(f"color: {UITheme.TEXT}; font-size: 11px; font-weight: bold; font-family: monospace;")
            lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            return lbl

        grid.addWidget(make_label("Target:"), 0, 0)
        self.val_detected = make_value("Not Detected")
        grid.addWidget(self.val_detected, 0, 1)

        grid.addWidget(make_label("Tracking Error:"), 1, 0)
        self.val_error = make_value("— px")
        grid.addWidget(self.val_error, 1, 1)

        grid.addWidget(make_label("Standoff Z:"), 2, 0)
        self.val_standoff = make_value("— mm")
        grid.addWidget(self.val_standoff, 2, 1)

        grid.addWidget(make_label("Lin Velocity:"), 3, 0)
        self.val_lin_vel = make_value("— mm/s")
        grid.addWidget(self.val_lin_vel, 3, 1)

        grid.addWidget(make_label("Ang Velocity:"), 4, 0)
        self.val_ang_vel = make_value("— °/s")
        grid.addWidget(self.val_ang_vel, 4, 1)

        grid.addWidget(make_label("Vision Link:"), 5, 0)
        self.val_link = make_value("—")
        grid.addWidget(self.val_link, 5, 1)

        grid.addWidget(make_label("FCC Packets:"), 6, 0)
        self.val_packets = make_value("0")
        grid.addWidget(self.val_packets, 6, 1)

        layout.addLayout(grid)

    def update_docking(self, telem: dict):
        """Update docking status display from IBVSBridgeAdapter telemetry dict."""
        state = telem.get("docking_state", "IDLE")
        state_styles = {
            "SEARCHING": (f"color: {UITheme.YELLOW}; font-weight: 900; font-size: 13px; background: #2d2410; "
                          f"padding: 6px 10px; border-radius: 4px; border: 1px solid {UITheme.YELLOW};",
                          "🔍 SEARCHING"),
            "ACQUIRING": (f"color: {UITheme.ORANGE}; font-weight: 900; font-size: 13px; background: #2d1a0a; "
                          f"padding: 6px 10px; border-radius: 4px; border: 1px solid {UITheme.ORANGE};",
                          "🎯 ACQUIRING"),
            "TRACKING":  (f"color: {UITheme.ACCENT}; font-weight: 900; font-size: 13px; background: #1f3a5f; "
                          f"padding: 6px 10px; border-radius: 4px; border: 1px solid {UITheme.ACCENT};",
                          "📡 TRACKING"),
            "DOCKED":    (f"color: {UITheme.GREEN}; font-weight: 900; font-size: 13px; background: #122b18; "
                          f"padding: 6px 10px; border-radius: 4px; border: 1px solid {UITheme.GREEN};",
                          "✅ DOCKED"),
        }
        style, text = state_styles.get(state, (
            f"color: #8b949e; font-weight: 900; font-size: 13px; background: {UITheme.PANEL}; "
            f"padding: 6px 10px; border-radius: 4px; border: 1px solid {UITheme.BORDER};",
            f"⭕ {state}"
        ))
        if state == "TRACKING" and telem.get("workspace_limited", False):
            g_phase = str(telem.get("guidance_phase", ""))
            text = "🔄 RECOVERING ENVELOPE" if "ENVELOPE_RECOVERY" in g_phase else "⚠ WORKSPACE LIMIT"
            style = (
                f"color: {UITheme.ORANGE}; font-weight: 900; font-size: 13px; background: #2d1a0a; "
                f"padding: 6px 10px; border-radius: 4px; border: 1px solid {UITheme.ORANGE};"
            )
        self.badge_state.setText(text)
        self.badge_state.setStyleSheet(style)

        # Target detection
        detected = telem.get("target_detected", False)
        if detected:
            self.val_detected.setText("🟢 LOCKED")
            self.val_detected.setStyleSheet(f"color: {UITheme.GREEN}; font-size: 11px; font-weight: bold;")
        else:
            self.val_detected.setText("🔴 Not Found")
            self.val_detected.setStyleSheet(f"color: {UITheme.RED}; font-size: 11px; font-weight: bold;")

        # Tracking error
        err = telem.get("tracking_error_px", 0.0)
        self.val_error.setText(f"{err:.1f} px")
        if err < 5.0:
            self.val_error.setStyleSheet(f"color: {UITheme.GREEN}; font-size: 11px; font-weight: bold; font-family: monospace;")
        elif err < 15.0:
            self.val_error.setStyleSheet(f"color: {UITheme.YELLOW}; font-size: 11px; font-weight: bold; font-family: monospace;")
        else:
            self.val_error.setStyleSheet(f"color: {UITheme.RED}; font-size: 11px; font-weight: bold; font-family: monospace;")

        # Standoff
        self.val_standoff.setText(f"{telem.get('standoff_z_mm', 0.0):.0f} mm")

        # Velocities
        self.val_lin_vel.setText(f"{telem.get('lin_speed_mmps', 0.0):.1f} mm/s")
        self.val_ang_vel.setText(f"{telem.get('ang_speed_dps', 0.0):.1f} °/s")

        # Link health
        healthy = telem.get("link_healthy", False)
        age_ms = telem.get("age_ms", 999999)
        if healthy:
            self.val_link.setText(f"🟢 OK ({age_ms} ms)")
            self.val_link.setStyleSheet(f"color: {UITheme.GREEN}; font-size: 11px; font-weight: bold;")
        else:
            self.val_link.setText(f"🔴 STALE ({age_ms} ms)")
            self.val_link.setStyleSheet(f"color: {UITheme.RED}; font-size: 11px; font-weight: bold;")

        # Packet count
        self.val_packets.setText(f"{telem.get('packet_count', 0):,}")


class HardwareDiagnosticsTab(QtWidgets.QWidget):
    """
    Dedicated Interactive Diagnostics & Motor Test Bench tab.
    Allows manual individual motor spinning (speed, direction), batch testing,
    I2C scan, MCU status queries, and live diagnostic console log streaming.
    """
    raw_command_requested = QtCore.pyqtSignal(str)

    def __init__(self, num_cables: int = 8, parent=None):
        super().__init__(parent)
        self.num_cables = num_cables
        self.motor_cards = []
        self._build_ui()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ── 1. Top Quick Action Bar ──────────────────────────────────────────
        top_bar = QtWidgets.QGroupBox("System Diagnostic Commands & Batch Controls")
        top_layout = QtWidgets.QHBoxLayout(top_bar)
        top_layout.setSpacing(8)

        self.btn_scan = QtWidgets.QPushButton("🔍 Run I2C Bus Scan (SCAN)")
        self.btn_scan.setStyleSheet("background-color: #1f3a5f; color: #58a6ff; font-weight: bold;")
        self.btn_scan.clicked.connect(lambda: self.raw_command_requested.emit("SCAN"))
        top_layout.addWidget(self.btn_scan)

        self.btn_pulse_all = QtWidgets.QPushButton("⚡ Pulse All 8 Motors (TEST)")
        self.btn_pulse_all.setStyleSheet("background-color: #3b2300; color: #f0883e; font-weight: bold;")
        self.btn_pulse_all.clicked.connect(lambda: self.raw_command_requested.emit("TEST"))
        top_layout.addWidget(self.btn_pulse_all)

        self.btn_status = QtWidgets.QPushButton("📊 Query MCU Status (STATUS)")
        self.btn_status.setStyleSheet("background-color: #21262d; color: #c9d1d9; font-weight: bold;")
        self.btn_status.clicked.connect(lambda: self.raw_command_requested.emit("STATUS"))
        top_layout.addWidget(self.btn_status)

        top_layout.addStretch(1)

        # Batch Motor Controls
        top_layout.addWidget(QtWidgets.QLabel("Batch Dir:"))
        self.combo_all_dir = QtWidgets.QComboBox()
        self.combo_all_dir.addItems(["Pull In (Retract)", "Spool Out (Extend)"])
        self.combo_all_dir.currentIndexChanged.connect(self._update_batch_btn_labels)
        top_layout.addWidget(self.combo_all_dir)

        top_layout.addWidget(QtWidgets.QLabel("Duty:"))
        self.spin_all_duty = QtWidgets.QSpinBox()
        self.spin_all_duty.setRange(0, 4095)
        self.spin_all_duty.setValue(2500)
        self.spin_all_duty.setFixedWidth(70)
        top_layout.addWidget(self.spin_all_duty)

        self.btn_spin_all = QtWidgets.QPushButton("▶ Spool In ALL (8)")
        self.btn_spin_all.setStyleSheet("background-color: #1a5c2d; color: #3fb950; font-weight: bold; padding: 5px 10px;")
        self.btn_spin_all.setToolTip("Spin all 8 motors simultaneously in the selected direction.\nRight-click for quick actions / Stop.")
        self.btn_spin_all.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.btn_spin_all.customContextMenuRequested.connect(self._show_all_context_menu)
        self.btn_spin_all.clicked.connect(self._on_spin_all)
        top_layout.addWidget(self.btn_spin_all)

        self.btn_spin_upper = QtWidgets.QPushButton("▲ Spool In Upper (1,2,5,6)")
        self.btn_spin_upper.setStyleSheet("background-color: #163b5c; color: #79c0ff; font-weight: bold; padding: 5px 10px;")
        self.btn_spin_upper.setToolTip("Spool upper motors (M1, M2, M5, M6: top frame anchors at +Z).\nLeft-click: Spool in active batch direction at chosen duty.\nRight-click: Context menu (Spool In, Spool Out, Stop Upper).")
        self.btn_spin_upper.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.btn_spin_upper.customContextMenuRequested.connect(self._show_upper_context_menu)
        self.btn_spin_upper.clicked.connect(self._on_spin_upper)
        top_layout.addWidget(self.btn_spin_upper)

        self.btn_spin_lower = QtWidgets.QPushButton("▼ Spool In Lower (3,4,7,8)")
        self.btn_spin_lower.setStyleSheet("background-color: #3d2314; color: #ffa657; font-weight: bold; padding: 5px 10px;")
        self.btn_spin_lower.setToolTip("Spool lower motors (M3, M4, M7, M8: bottom frame anchors at -Z).\nLeft-click: Spool in active batch direction at chosen duty.\nRight-click: Context menu (Spool In, Spool Out, Stop Lower).")
        self.btn_spin_lower.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.btn_spin_lower.customContextMenuRequested.connect(self._show_lower_context_menu)
        self.btn_spin_lower.clicked.connect(self._on_spin_lower)
        top_layout.addWidget(self.btn_spin_lower)

        self.btn_stop_all = QtWidgets.QPushButton("🛑 STOP ALL")
        self.btn_stop_all.setObjectName("estop")
        self.btn_stop_all.clicked.connect(lambda: self.raw_command_requested.emit("STOP"))
        top_layout.addWidget(self.btn_stop_all)

        root.addWidget(top_bar)

        # ── 2. 8-Motor Manual Control Grid ───────────────────────────────────
        grid_group = QtWidgets.QGroupBox("8-Axis Individual Motor Manual Test Bench (Speed & Direction)")
        grid_layout = QtWidgets.QGridLayout(grid_group)
        grid_layout.setSpacing(8)

        motor_meta = [
            ("Motor 1 (Top Front-Left)", "[-150, +150, +150] mm", "RPWM Ch 1 • LPWM Ch 0"),
            ("Motor 2 (Top Back-Left)",  "[-150, -150, +150] mm", "RPWM Ch 2 • LPWM Ch 3"),
            ("Motor 3 (Bottom Back-Left)", "[-150, -150, -150] mm", "RPWM Ch 6 • LPWM Ch 7"),
            ("Motor 4 (Bottom Front-Left)", "[-150, +150, -150] mm", "RPWM Ch 5 • LPWM Ch 4"),
            ("Motor 5 (Top Back-Right)", "[+150, -150, +150] mm", "RPWM Ch 9 • LPWM Ch 8"),
            ("Motor 6 (Top Front-Right)", "[+150, +150, +150] mm", "RPWM Ch 11 • LPWM Ch 10"),
            ("Motor 7 (Bottom Back-Right)", "[+150, -150, -150] mm", "RPWM Ch 13 • LPWM Ch 12"),
            ("Motor 8 (Bottom Front-Right)", "[+150, +150, -150] mm", "RPWM Ch 15 • LPWM Ch 14"),
        ]

        self.motor_cards = []
        for i in range(8):
            title, pos_str, ch_str = motor_meta[i]
            card = QtWidgets.QGroupBox(f"M{i+1}: {title}")
            card.setStyleSheet("QGroupBox { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding-top: 18px; margin-top: 4px; } QGroupBox::title { color: #58a6ff; font-weight: bold; }")
            card_layout = QtWidgets.QVBoxLayout(card)
            card_layout.setSpacing(4)

            # Sub-header
            sub_lbl = QtWidgets.QLabel(f"{pos_str} | {ch_str}")
            sub_lbl.setStyleSheet("color: #8b949e; font-size: 10px;")
            card_layout.addWidget(sub_lbl)

            # Direction Row
            dir_row = QtWidgets.QHBoxLayout()
            dir_row.addWidget(QtWidgets.QLabel("Dir:"))
            combo_dir = QtWidgets.QComboBox()
            combo_dir.addItems(["Pull In (Retract)", "Spool Out (Extend)"])
            dir_row.addWidget(combo_dir, stretch=1)
            card_layout.addLayout(dir_row)

            # Duty / Speed Row
            speed_row = QtWidgets.QHBoxLayout()
            speed_row.addWidget(QtWidgets.QLabel("Duty:"))
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, 4095)
            slider.setValue(2500)
            spin = QtWidgets.QSpinBox()
            spin.setRange(0, 4095)
            spin.setValue(2500)
            spin.setFixedWidth(65)
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)
            speed_row.addWidget(slider, stretch=1)
            speed_row.addWidget(spin)
            card_layout.addLayout(speed_row)

            # Preset buttons
            presets_row = QtWidgets.QHBoxLayout()
            for preset_val in [1500, 2500, 3500]:
                btn_p = QtWidgets.QPushButton(str(preset_val))
                btn_p.setFixedHeight(22)
                btn_p.setStyleSheet("font-size: 10px; padding: 1px 4px;")
                btn_p.clicked.connect(lambda _, s=slider, v=preset_val: s.setValue(v))
                presets_row.addWidget(btn_p)
            card_layout.addLayout(presets_row)

            # Action Buttons Row
            btn_row = QtWidgets.QHBoxLayout()
            btn_spin = QtWidgets.QPushButton(f"▶ Spin M{i+1}")
            btn_spin.setStyleSheet("background-color: #1a5c2d; color: #3fb950; font-weight: bold; font-size: 11px;")
            btn_stop = QtWidgets.QPushButton(f"⏹ Stop")
            btn_stop.setStyleSheet("background-color: #21262d; color: #f85149; font-weight: bold; font-size: 11px;")

            btn_spin.clicked.connect(lambda _, idx=i, cd=combo_dir, sp=spin: self._on_spin_single(idx, cd, sp))
            btn_stop.clicked.connect(lambda _, idx=i: self.raw_command_requested.emit(f"M{idx+1}:0"))

            btn_row.addWidget(btn_spin, stretch=2)
            btn_row.addWidget(btn_stop, stretch=1)
            card_layout.addLayout(btn_row)

            # Real-time feedback labels
            fb_row = QtWidgets.QHBoxLayout()
            lbl_ticks = QtWidgets.QLabel("Ticks: 0")
            lbl_ticks.setStyleSheet("font-size: 11px; color: #c9d1d9; font-family: monospace;")
            lbl_len = QtWidgets.QLabel("Length: — mm")
            lbl_len.setStyleSheet("font-size: 11px; color: #58a6ff; font-family: monospace;")
            fb_row.addWidget(lbl_ticks)
            fb_row.addWidget(lbl_len)
            card_layout.addLayout(fb_row)

            self.motor_cards.append({
                "combo_dir": combo_dir,
                "spin": spin,
                "slider": slider,
                "lbl_ticks": lbl_ticks,
                "lbl_len": lbl_len,
            })

            row = i // 4
            col = i % 4
            grid_layout.addWidget(card, row, col)

        root.addWidget(grid_group, stretch=4)

        # ── 3. Diagnostic Log Console & Direct Command Entry ─────────────────
        console_group = QtWidgets.QGroupBox("Live Hardware Diagnostic Console & Command Line")
        console_layout = QtWidgets.QVBoxLayout(console_group)
        console_layout.setSpacing(6)

        # Direct Command Input
        cmd_row = QtWidgets.QHBoxLayout()
        cmd_row.addWidget(QtWidgets.QLabel("Direct Command:"))
        self.txt_cmd = QtWidgets.QLineEdit()
        self.txt_cmd.setPlaceholderText("e.g. M1:F:2500, MALL:F:2500, MUPPER:F:2500, MLOWER:F:2500, SCAN, TEST, STATUS, STOP")
        self.txt_cmd.setStyleSheet("background: #0d1117; border: 1px solid #30363d; padding: 5px; font-family: monospace;")
        self.txt_cmd.returnPressed.connect(self._on_send_custom_cmd)
        cmd_row.addWidget(self.txt_cmd, stretch=1)

        self.btn_send_cmd = QtWidgets.QPushButton("Send Command")
        self.btn_send_cmd.clicked.connect(self._on_send_custom_cmd)
        cmd_row.addWidget(self.btn_send_cmd)

        self.btn_clear_console = QtWidgets.QPushButton("Clear Console")
        self.btn_clear_console.clicked.connect(self._on_clear_console)
        cmd_row.addWidget(self.btn_clear_console)

        console_layout.addLayout(cmd_row)

        # Console Text Box
        self.console_view = QtWidgets.QPlainTextEdit()
        self.console_view.setReadOnly(True)
        self.console_view.setMaximumBlockCount(500)
        self.console_view.setStyleSheet("background: #090d13; color: #7ee787; border: 1px solid #30363d; font-family: Consolas, monospace; font-size: 11px;")
        console_layout.addWidget(self.console_view)

        root.addWidget(console_group, stretch=2)

    def _update_batch_btn_labels(self):
        is_pull_in = (self.combo_all_dir.currentIndex() == 0)
        action = "Spool In" if is_pull_in else "Spool Out"
        self.btn_spin_all.setText(f"▶ {action} ALL (8)")
        self.btn_spin_upper.setText(f"▲ {action} Upper (1,2,5,6)")
        self.btn_spin_lower.setText(f"▼ {action} Lower (3,4,7,8)")

    def _on_spin_single(self, idx: int, combo_dir: QtWidgets.QComboBox, spin: QtWidgets.QSpinBox):
        duty = spin.value()
        dir_flag = "F" if combo_dir.currentIndex() == 0 else "R"
        cmd = f"M{idx+1}:{dir_flag}:{duty}"
        self.raw_command_requested.emit(cmd)

    def _on_spin_all(self):
        duty = self.spin_all_duty.value()
        dir_flag = "F" if self.combo_all_dir.currentIndex() == 0 else "R"
        cmd = f"MALL:{dir_flag}:{duty}"
        self.raw_command_requested.emit(cmd)

    def _on_spin_upper(self):
        """Spool Upper Motors (M1, M2, M5, M6: top frame anchors at +Z)."""
        duty = self.spin_all_duty.value()
        dir_flag = "F" if self.combo_all_dir.currentIndex() == 0 else "R"
        for m in (1, 2, 5, 6):
            self.raw_command_requested.emit(f"M{m}:{dir_flag}:{duty}")

    def _on_spin_lower(self):
        """Spool Lower Motors (M3, M4, M7, M8: bottom frame anchors at -Z)."""
        duty = self.spin_all_duty.value()
        dir_flag = "F" if self.combo_all_dir.currentIndex() == 0 else "R"
        for m in (3, 4, 7, 8):
            self.raw_command_requested.emit(f"M{m}:{dir_flag}:{duty}")

    def _on_stop_upper(self):
        """Stop Upper Motors (M1, M2, M5, M6)."""
        for m in (1, 2, 5, 6):
            self.raw_command_requested.emit(f"M{m}:0")

    def _on_stop_lower(self):
        """Stop Lower Motors (M3, M4, M7, M8)."""
        for m in (3, 4, 7, 8):
            self.raw_command_requested.emit(f"M{m}:0")

    def _show_upper_context_menu(self, pos):
        menu = QtWidgets.QMenu(self)
        duty = self.spin_all_duty.value()
        act_in = menu.addAction(f"▲ Spool In Upper Motors (Duty {duty})")
        act_out = menu.addAction(f"▼ Spool Out Upper Motors (Duty {duty})")
        menu.addSeparator()
        act_stop = menu.addAction("⏹ Stop Upper Motors (M1, M2, M5, M6)")

        action = menu.exec_(self.btn_spin_upper.mapToGlobal(pos))
        if action == act_in:
            for m in (1, 2, 5, 6):
                self.raw_command_requested.emit(f"M{m}:F:{duty}")
        elif action == act_out:
            for m in (1, 2, 5, 6):
                self.raw_command_requested.emit(f"M{m}:R:{duty}")
        elif action == act_stop:
            self._on_stop_upper()

    def _show_lower_context_menu(self, pos):
        menu = QtWidgets.QMenu(self)
        duty = self.spin_all_duty.value()
        act_in = menu.addAction(f"▲ Spool In Lower Motors (Duty {duty})")
        act_out = menu.addAction(f"▼ Spool Out Lower Motors (Duty {duty})")
        menu.addSeparator()
        act_stop = menu.addAction("⏹ Stop Lower Motors (M3, M4, M7, M8)")

        action = menu.exec_(self.btn_spin_lower.mapToGlobal(pos))
        if action == act_in:
            for m in (3, 4, 7, 8):
                self.raw_command_requested.emit(f"M{m}:F:{duty}")
        elif action == act_out:
            for m in (3, 4, 7, 8):
                self.raw_command_requested.emit(f"M{m}:R:{duty}")
        elif action == act_stop:
            self._on_stop_lower()

    def _show_all_context_menu(self, pos):
        menu = QtWidgets.QMenu(self)
        duty = self.spin_all_duty.value()
        act_in = menu.addAction(f"▶ Spool In ALL Motors (Duty {duty})")
        act_out = menu.addAction(f"◀ Spool Out ALL Motors (Duty {duty})")
        menu.addSeparator()
        act_stop = menu.addAction("🛑 Stop All Motors (STOP)")

        action = menu.exec_(self.btn_spin_all.mapToGlobal(pos))
        if action == act_in:
            self.raw_command_requested.emit(f"MALL:F:{duty}")
        elif action == act_out:
            self.raw_command_requested.emit(f"MALL:R:{duty}")
        elif action == act_stop:
            self.raw_command_requested.emit("STOP")

    def _on_send_custom_cmd(self):
        cmd = self.txt_cmd.text().strip()
        if cmd:
            self.raw_command_requested.emit(cmd)
            self.txt_cmd.clear()

    def _on_clear_console(self):
        self.console_view.clear()

    def append_logs(self, logs: List[str]):
        if not logs:
            return
        for log in logs:
            self.console_view.appendPlainText(log)

    def update_motor_feedback(self, measured_lengths_m: np.ndarray, ticks: np.ndarray):
        for i in range(min(len(self.motor_cards), len(ticks))):
            raw_ticks = int(ticks[i])
            length_mm = float(measured_lengths_m[i]) * 1000.0
            self.motor_cards[i]["lbl_ticks"].setText(f"Ticks: {raw_ticks:+d}")
            self.motor_cards[i]["lbl_len"].setText(f"Length: {length_mm:.1f} mm")


class Dashboard(QtWidgets.QMainWindow):
    """
    Root CDPR Host Application Dashboard Window with Tabbed Architecture:
      • Tab 1: 🚀 6-DOF Operations & 3D Flight View
      • Tab 2: 🔧 Hardware Diagnostics & Motor Test Bench
    """

    pose_updated = QtCore.pyqtSignal(np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict)
    gamepad_updated = QtCore.pyqtSignal(object, np.ndarray)
    status_updated = QtCore.pyqtSignal(str)

    def __init__(self, config: Optional[CDPRConfig] = None):
        super().__init__()
        self.config = config or DEFAULT_CONFIG
        self.setWindowTitle("CDPR 6-DOF Ground Testbed — 300 mm Frame")
        self.setMinimumSize(1300, 860)
        self.setStyleSheet(UITheme.STYLESHEET)

        self.trajectory_manager = TrajectoryManager()
        self._committed_setpoint = np.zeros(6, dtype=np.float64)

        self._build_ui()
        self.pose_updated.connect(self._on_pose_update)
        self.gamepad_updated.connect(self._on_gamepad_update)
        self.status_updated.connect(self._on_status_update)

    def _build_ui(self):
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)

        # ── TAB 1: Operations & 3D Telemetry ─────────────────────────────────
        self.op_tab = QtWidgets.QWidget()
        root = QtWidgets.QHBoxLayout(self.op_tab)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ── Left Column (Viewport + Gamepad Panel + Mission + Setpoint) ───────
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(8)

        self.viewport = CDPRViewport(config=self.config)
        left.addWidget(self.viewport, stretch=4)

        self.gamepad_panel = GamepadMonitorPanel()
        left.addWidget(self.gamepad_panel, stretch=0)

        self.mission_panel = TrajectoryControlPanel()
        left.addWidget(self.mission_panel, stretch=0)

        self.stream_recorder_panel = StreamRecorderPanel()
        left.addWidget(self.stream_recorder_panel, stretch=0)

        self.setpoint_panel = SetpointPanel(frame_side_m=self.config.frame_side_m)
        left.addWidget(self.setpoint_panel, stretch=2)

        root.addLayout(left, stretch=3)

        # ── Right Column (Tension Monitor + Actuator Panel + System Status) ──
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(8)

        self.tension_panel = TensionMonitorPanel(num_cables=self.config.num_cables)
        right.addWidget(self.tension_panel, stretch=2)

        self.actuator_panel = ActuatorStatusPanel(num_cables=self.config.num_cables)
        right.addWidget(self.actuator_panel, stretch=2)

        self.docking_panel = DockingStatusPanel()
        right.addWidget(self.docking_panel, stretch=2)

        self.system_panel = SystemStatusPanel()
        right.addWidget(self.system_panel, stretch=1)

        root.addLayout(right, stretch=2)

        # ── TAB 2: Hardware Diagnostics & Motor Test Bench ───────────────────
        self.diag_tab = HardwareDiagnosticsTab(num_cables=self.config.num_cables)

        # ── TAB 3: Jetson FCC Vision & Docking Video Stream ──────────────────
        self.jetson_tab = JetsonVisionTab(config=self.config)
        self.stream_recorder_panel.record_requested.connect(self.jetson_tab.start_recording)
        self.stream_recorder_panel.stop_requested.connect(self.jetson_tab.stop_recording)
        self.jetson_tab.recording_state_changed.connect(self.stream_recorder_panel.update_recording_state)

        self.tabs.addTab(self.op_tab, "🚀 6-DOF Operations & 3D Flight View")
        self.tabs.addTab(self.diag_tab, "🔧 Hardware Diagnostics & Motor Test Bench")
        self.tabs.addTab(self.jetson_tab, "🛰️ Jetson FCC & Live Vision Stream")

        # Aliases for button access
        self.btn_send = self.setpoint_panel.btn_send
        self.btn_reset = self.setpoint_panel.btn_reset
        self.btn_connect = self.system_panel.btn_connect
        self.btn_rescan_ports = self.system_panel.btn_rescan_ports
        self.btn_estop = self.system_panel.btn_estop
        self.port_combo = self.system_panel.port_combo
        self.status_label = self.system_panel.badge_connection
        self.motion_label = self.setpoint_panel.motion_label
        self.btn_rescan_gamepad = self.gamepad_panel.btn_rescan
        self.btn_home = self.gamepad_panel.btn_home
        self.btn_land = self.system_panel.btn_land
        self.homing_requested = self.gamepad_panel.homing_requested
        self.landing_requested = self.gamepad_panel.landing_requested
        self.sensitivity_changed = self.gamepad_panel.sensitivity_changed
        self.raw_command_requested = self.diag_tab.raw_command_requested
        self.btn_spin_all = self.diag_tab.btn_spin_all
        self.btn_spin_upper = self.diag_tab.btn_spin_upper
        self.btn_spin_lower = self.diag_tab.btn_spin_lower

        self.refresh_port_list()

    def commit_setpoint(self):
        self._committed_setpoint[:] = self.setpoint_panel.get_pending_setpoint()

    def reset_to_centre(self):
        self._committed_setpoint[:] = 0.0
        self.setpoint_panel.reset_sliders()

    def get_setpoint(self) -> np.ndarray:
        x_des = np.zeros(12, dtype=np.float64)
        x_des[0:6] = self._committed_setpoint
        return x_des

    def refresh_port_list(self):
        from python_host.comms.serial_interface import SerialInterface
        self.port_combo.clear()
        ports = SerialInterface.list_ports()
        if ports:
            self.port_combo.addItems(ports)
        else:
            self.port_combo.addItem("(simulation / offline)")

    @QtCore.pyqtSlot(object, np.ndarray)
    def _on_gamepad_update(self, state: GamepadState, target_pose: np.ndarray):
        """Live callback updating gamepad UI widgets and syncing slider readouts."""
        self.gamepad_panel.update_gamepad_state(state, target_pose)

        active_mag = (
            abs(state.left_stick_x)
            + abs(state.left_stick_y)
            + abs(state.right_stick_x)
            + abs(state.right_stick_y)
            + abs(state.dpad_x)
            + abs(state.dpad_y)
        )
        if active_mag > 0.005:
            self._committed_setpoint[:] = target_pose[:6]
            self.setpoint_panel.update_setpoint_from_gamepad(target_pose)

    @QtCore.pyqtSlot(np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict)
    def _on_pose_update(self, P: np.ndarray, theta: np.ndarray,
                        tensions: np.ndarray, target_lengths: np.ndarray,
                        measured_lengths: np.ndarray, ticks: np.ndarray,
                        comms_diag: dict):
        self.viewport.update_pose(P, theta, tensions)
        self.tension_panel.update_tensions(tensions)
        self.actuator_panel.update_feedback(target_lengths, measured_lengths, ticks)
        self.system_panel.update_diagnostics(comms_diag)
        self.diag_tab.update_motor_feedback(measured_lengths, ticks)

        # Update motion indicator (keep explicit DOCKED badge when docked)
        if self.mission_panel.status_label.text() == "✅ DOCKED":
            self.motion_label.setText("✅ DOCKED")
            self.motion_label.setStyleSheet(
                f"color: {UITheme.GREEN}; font-weight: 900; font-size: 12px; background: #122b18; border: 1px solid {UITheme.GREEN}; border-radius: 4px; padding: 4px 8px;"
            )
        else:
            pos_err = np.linalg.norm(P - self._committed_setpoint[0:3])
            ang_err = np.linalg.norm(theta - self._committed_setpoint[3:6])
            if pos_err < 0.001 and ang_err < 0.005:
                self.motion_label.setText("AT TARGET")
                self.motion_label.setStyleSheet(
                    f"color: {UITheme.GREEN}; font-weight: 900; font-size: 12px; border: 1px solid {UITheme.GREEN}; border-radius: 4px; padding: 4px 8px;"
                )
            else:
                self.motion_label.setText("MOVING…")
                self.motion_label.setStyleSheet(
                    f"color: {UITheme.YELLOW}; font-weight: 900; font-size: 12px; border: 1px solid {UITheme.YELLOW}; border-radius: 4px; padding: 4px 8px;"
                )

    @QtCore.pyqtSlot(str)
    def _on_status_update(self, msg: str):
        self.statusBar().showMessage(msg)

    @QtCore.pyqtSlot(dict)
    def _on_docking_update(self, telem: dict):
        """Update docking status panel, mission badge, and Jetson tab on the Qt GUI thread."""
        self.docking_panel.update_docking(telem)
        self.jetson_tab.update_telemetry(telem)
        if telem.get("docking_state") == "DOCKED":
            self.mission_panel.btn_mission.setText("🚀 Execute Mission")
            self.mission_panel.status_label.setText("✅ DOCKED")
            self.mission_panel.status_label.setStyleSheet(
                f"color: {UITheme.GREEN}; font-weight: 900; font-size: 12px; background: #122b18; "
                f"border: 1px solid {UITheme.GREEN}; border-radius: 4px; padding: 4px 8px;"
            )
            self.motion_label.setText("✅ DOCKED")
            self.motion_label.setStyleSheet(
                f"color: {UITheme.GREEN}; font-weight: 900; font-size: 12px; background: #122b18; "
                f"border: 1px solid {UITheme.GREEN}; border-radius: 4px; padding: 4px 8px;"
            )

    def closeEvent(self, event):
        """Clean shutdown of background threads on window close."""
        self.jetson_tab.shutdown()
        event.accept()

