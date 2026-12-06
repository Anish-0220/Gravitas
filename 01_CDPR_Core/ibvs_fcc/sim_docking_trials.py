#!/usr/bin/env python3
"""
Hardware-free Monte Carlo docking trials for the GRAVITAS FCC guidance controllers.

Runs the real controller code (ibvs_controller_node.IBVSControllerNode or
axis_docking_controller.AxisDockingController) against a physics model of the rig,
with the detector output emulated from the true relative pose. No OpenCV or camera
is needed (numpy only).

What the rig model contains (every number is a CLI parameter so it can be matched to
measurements taken on the real hardware):
  * Host PC: integrates the FCC body twist at 50 Hz into a reference pose, clamps it to
    the +/-60 mm workspace, optionally reports docking_state / workspace_limited /
    cable_hold back to the FCC exactly as main_fcc_runner consumes them.
  * STM32 + winches: per-axis P-tracking of the reference with a 0.25 mm deadband,
    a stiction band (worm gear breakaway: the axis does not move until the reference
    leads by `--stiction-mm`), a speed limit and a first-order lag.
  * Docking port: hard stop at the true mate plane, 3x 45 deg petal funnel (7 mm capture
    at the tip plane shrinking to 0.1 mm at the mate) that blocks forward motion when
    the lateral offset is outside the funnel and passively centres when inside.
  * Camera: 30 FPS frames, exposure latency, processing delay, link dead time,
    PnP noise that grows with Z^2, attitude noise from the 5-tag board, slow attitude
    bias, random frame drops with the detector's 0.5 s pose bridging, and an optional
    depth scale bias (wrong printed marker size / wrong standoff constant).

Usage:
    python3 sim_docking_trials.py --controller LQG --trials 20
    python3 sim_docking_trials.py --controller AXIS --trials 20 --stiction-mm 2.5
    python3 sim_docking_trials.py --controller AXIS --fcc-standoff-mm 65 --true-mate-reading-mm 84
    python3 sim_docking_trials.py --compare            # LQG, LQG-SEQ and AXIS side by side
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ibvs_controller_node import IBVSControllerNode  # noqa: E402

try:
    from axis_docking_controller import AxisDockingController  # noqa: E402
except ImportError:  # pragma: no cover - the axis controller is optional
    AxisDockingController = None


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
# Body frame {B}: +X forward (docking axis), +Y starboard, +Z up.
# Camera frame {C}: +X right in image, +Y down in image, +Z optical axis (forward).
# Columns of R_BC are the camera axes expressed in the body frame.
R_BC = np.array([[0.0, 0.0, 1.0],
                 [-1.0, 0.0, 0.0],
                 [0.0, -1.0, 0.0]], dtype=np.float64)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def body_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Z-Y-X intrinsic Tait-Bryan rotation (rig convention)."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass
class SimConfig:
    # Trial / timing
    trials: int = 20
    seed: int = 1
    t_max_s: float = 120.0
    phys_dt: float = 1.0 / 300.0
    frame_rate_hz: float = 30.0
    host_rate_hz: float = 50.0
    # Latencies (true values; the controller is configured separately)
    cam_latency_s: float = 0.033
    proc_delay_s: float = 0.015
    link_latency_s: float = 0.015
    # Actuator (per Cartesian axis, body frame)
    stiction_mm: float = 1.0          # reference lead needed before the axis starts moving
    deadband_mm: float = 0.25         # firmware DEADBAND_MM
    kv_per_s: float = 4.6             # mm/s of axis speed per mm of tracking error (300 duty/mm)
    v_axis_max_mmps: float = 60.0     # 23 RPM worm gear on a 25 mm drum
    v_min_move_mmps: float = 0.0      # slowest speed a winch can sustain (below it: stick-slip)
    tau_s: float = 0.12               # motor + cable first-order lag
    stiction_deg: float = 0.3
    kw_per_s: float = 2.0
    w_axis_max_dps: float = 15.0
    cam_lever_m: float = 0.05         # camera lens behind the platform rotation centre
    # Host
    workspace_mm: float = 60.0
    mate_x_mm: float = 38.0           # host X at which the ports are mated (architecture doc)
    host_reports_state: bool = True   # host sends docking_state/workspace_limited/cable_hold
    legacy_host_sync: bool = False    # emulate the pre-fix runner: notify_command_not_applied() every frame
    host_cable_hold: bool = True      # host detects a stalled winch and blocks forward integration
    cable_hold_mm: float = 6.0        # host flags a stalled winch when ref leads act by this
    # Docking port geometry (true)
    true_mate_mm: float = 70.0        # lens-to-marker distance at hard mate (physical)
    petal_mm: float = 20.0
    petal_angle_deg: float = 45.0
    petal_count: int = 3
    mate_clearance_mm: float = 0.1
    att_block_deg: float = 6.0        # rim-first wedge: forward blocked inside the funnel above this
    # Measurement
    fx: float = 1036.0
    fy: float = 1032.0
    cx: float = 590.0
    cy: float = 356.0
    img_w: int = 1280
    img_h: int = 720
    inner_size_m: float = 0.020
    board_half_m: float = 0.030
    px_noise: float = 0.15
    z_noise_mm_at_100: float = 0.30   # 1-sigma depth noise at Z = 100 mm (scales with Z^2)
    xy_noise_mm_at_100: float = 0.10  # 1-sigma lateral noise at Z = 100 mm (scales with Z)
    att_noise_scale: float = 1.0      # multiplies the lever-arm attitude noise model
    att_bias_deg: float = 0.6         # slow attitude bias magnitude (lighting / mount)
    drop_prob: float = 0.02
    depth_scale_bias: float = 1.0     # measured Z = bias * true Z (wrong printed size etc.)
    # Initial condition ranges
    z0_min_mm: float = 120.0
    z0_max_mm: float = 150.0
    lat0_mm: float = 20.0
    att0_deg: float = 3.0
    # Controller
    controller: str = "LQG"
    fcc_standoff_mm: Optional[float] = None   # default: depth_scale_bias * true_mate_mm (calibrated)
    fcc_standoff_tol_mm: Optional[float] = None
    dock_verify_s: float = 3.5
    verbose: bool = False


@dataclass
class TrialResult:
    idx: int
    passed: bool
    reason: str
    t_end_s: float
    gap_mm: float
    lateral_mm: float
    yaw_deg: float
    pitch_deg: float
    phase: str
    ws_limit_s: float
    stall_s: float
    details: Dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Physical rig model
# ----------------------------------------------------------------------------
class RigModel:
    """Per-axis stiction + lag actuator tracking a host reference, with port contact."""

    def __init__(self, cfg: SimConfig, rng: np.random.Generator,
                 z0_m: float, dx0_m: float, dy0_m: float,
                 yaw0: float, pitch0: float, target_yaw: float, target_pitch: float):
        self.cfg = cfg
        self.rng = rng
        L = cfg.cam_lever_m
        self.r_cam_b = np.array([-L, 0.0, 0.0])
        # Target marker pose in the rig frame. The marker centre sits on the rig X axis
        # at X_T; the EE mates when the lens is true_mate_mm in front of it.
        x_mate = cfg.mate_x_mm / 1000.0
        self.X_T = x_mate - L + cfg.true_mate_mm / 1000.0
        # Target plate attitude (fixed); the target marker frame: x = -Y_rig, y = -Z_rig, z = +X_rig
        self.R_T = rot_z(target_yaw) @ rot_y(target_pitch) @ R_BC
        # Initial EE pose so that the camera sees the requested offsets
        # camera-frame offsets dx (right), dy (down): target is at camera + [dx, dy, Z]
        # => body: forward Z, starboard -dx, up -dy
        self.act = np.zeros(6)   # [x, y, z (m), roll, pitch, yaw (rad)]
        self.act[5] = yaw0
        self.act[4] = pitch0
        # Solve EE position: p_cam + R_cam [dx, dy, Z] = p_T   (approximately, small angles)
        R_b = body_rotation(0.0, pitch0, yaw0)
        p_T = np.array([self.X_T, 0.0, 0.0])
        p_cam = p_T - R_b @ (R_BC @ np.array([dx0_m, dy0_m, z0_m]))
        self.act[:3] = p_cam - R_b @ self.r_cam_b
        self.ref = self.act.copy()
        self.v_act = np.zeros(6)
        self.moving = np.zeros(6, dtype=bool)
        self.ws_limited = False
        self.cable_hold = False
        self.fwd_blocked = False
        self.z_tip_m = (cfg.true_mate_mm + 2.0 * cfg.petal_mm - 2.0) / 1000.0  # tip overlap starts ~2 mm early

    # -- geometry -------------------------------------------------------------
    def camera_pose(self, act: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        a = self.act if act is None else act
        R_b = body_rotation(a[3], a[4], a[5])
        p_cam = a[:3] + R_b @ self.r_cam_b
        R_c = R_b @ R_BC
        return p_cam, R_c

    def relative(self, act: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Target marker position (m) and rotation in the camera frame."""
        p_cam, R_c = self.camera_pose(act)
        p_T = np.array([self.X_T, 0.0, 0.0])
        p_c = R_c.T @ (p_T - p_cam)
        R_rel = R_c.T @ self.R_T
        return p_c, R_rel

    @staticmethod
    def attitude_from_R(R: np.ndarray) -> Tuple[float, float, float]:
        n = R[:, 2].copy()
        if n[2] < 0:
            n = -n
        yaw = math.atan2(n[0], n[2])
        pitch = math.atan2(-n[1], n[2])
        roll = math.atan2(R[1, 0], R[0, 0])
        return yaw, pitch, roll

    def funnel_capture_mm(self, z_m: float) -> float:
        cfg = self.cfg
        r_single = cfg.petal_mm * math.sin(math.radians(cfg.petal_angle_deg))
        r_entry = r_single * math.cos(math.pi / cfg.petal_count)
        axial_rem_mm = max(0.0, (z_m * 1000.0) - cfg.true_mate_mm)
        return min(r_entry, cfg.mate_clearance_mm + math.tan(math.radians(cfg.petal_angle_deg)) * axial_rem_mm)

    # -- dynamics -------------------------------------------------------------
    def host_integrate(self, twist_body: np.ndarray, dt: float, mode: str) -> None:
        cfg = self.cfg
        if mode != "IBVS_ACTIVE":
            return
        v = np.asarray(twist_body, dtype=np.float64)
        d = np.zeros(6)
        d[:3] = v[:3] * dt
        d[3:] = np.radians(v[3:]) * dt
        if cfg.host_reports_state and self.cable_hold and d[0] > 0.0:
            d[0] = 0.0   # host blocks forward advance while a winch is stalled
        new_ref = self.ref + d
        lim = cfg.workspace_mm / 1000.0
        clipped = np.clip(new_ref[:3], -lim, lim)
        self.ws_limited = bool(np.any(np.abs(clipped - new_ref[:3]) > 1e-12))
        new_ref[:3] = clipped
        new_ref[3:] = np.clip(new_ref[3:], -math.radians(10.0), math.radians(10.0))
        self.ref = new_ref

    def _axis_track(self, i: int, dt: float) -> float:
        cfg = self.cfg
        e = self.ref[i] - self.act[i]
        if i < 3:
            band, dead, kv, vmax = cfg.stiction_mm / 1000.0, cfg.deadband_mm / 1000.0, cfg.kv_per_s, cfg.v_axis_max_mmps / 1000.0
        else:
            band, dead, kv, vmax = math.radians(cfg.stiction_deg), math.radians(0.05), cfg.kw_per_s, math.radians(cfg.w_axis_max_dps)
        v_p = kv * max(0.0, abs(e) - dead * 0.5)
        v_min = (cfg.v_min_move_mmps / 1000.0) if i < 3 else 0.0
        if not self.moving[i]:
            if abs(e) > band:
                self.moving[i] = True
        else:
            if abs(e) < dead or v_p < v_min:
                self.moving[i] = False      # cannot sustain this slow a speed: stalls
        v_t = 0.0
        if self.moving[i]:
            v_t = math.copysign(min(vmax, max(v_p, v_min)), e)
        alpha = dt / (cfg.tau_s + dt)
        self.v_act[i] += alpha * (v_t - self.v_act[i])
        return self.v_act[i] * dt

    def step(self, dt: float) -> None:
        cfg = self.cfg
        prev = self.act.copy()
        d = np.array([self._axis_track(i, dt) for i in range(6)])
        cand = prev + d
        # Contact model in the camera frame of the candidate pose
        p_c, R_rel = self.relative(cand)
        z = float(p_c[2])
        lat = float(math.hypot(p_c[0], p_c[1]))
        yaw, pitch, _ = self.attitude_from_R(R_rel)
        self.fwd_blocked = False
        if z < self.z_tip_m:
            r_cap = self.funnel_capture_mm(z) / 1000.0
            p_prev, _ = self.relative(prev)
            z_prev = float(p_prev[2])
            att_bad = max(abs(yaw), abs(pitch)) > math.radians(cfg.att_block_deg)
            if (lat > r_cap + 0.0005 or att_bad) and z < z_prev:
                # Petal tips collide (or rim-first wedge): forward motion is blocked.
                cand[0] = prev[0] if d[0] > 0 else cand[0]
                self.fwd_blocked = True
                self.v_act[0] = min(self.v_act[0], 0.0)
                p_c, R_rel = self.relative(cand)
                z = float(p_c[2])
                lat = float(math.hypot(p_c[0], p_c[1]))
            if lat > 0.0 and lat > r_cap and not self.fwd_blocked:
                # Inside the funnel: the petals squeeze the EE onto the axis
                s = r_cap / lat
                p_cam, R_c = self.camera_pose(cand)
                # move the camera laterally (in camera X/Y) toward the target line
                shift_c = np.array([p_c[0] * (1.0 - s), p_c[1] * (1.0 - s), 0.0])
                cand[:3] += R_c @ shift_c
            # Attitude squeeze: ports force the faces parallel as they seat
            rem_mm = max(0.0, z * 1000.0 - cfg.true_mate_mm)
            ang_cap = math.radians(max(0.25, 0.25 + 0.3 * rem_mm))
            for k in (4, 5):
                if abs(cand[k]) > ang_cap:
                    cand[k] = math.copysign(ang_cap, cand[k])
        # Hard stop at the mate plane
        p_c2, _ = self.relative(cand)
        if p_c2[2] < cfg.true_mate_mm / 1000.0:
            # pull back along body X until Z == true mate
            cand[0] -= (cfg.true_mate_mm / 1000.0 - float(p_c2[2]))
            self.v_act[0] = min(self.v_act[0], 0.0)
            self.fwd_blocked = True
        self.act = cand
        lead = self.ref[0] - self.act[0]
        self.cable_hold = bool(cfg.host_reports_state and cfg.host_cable_hold and lead > cfg.cable_hold_mm / 1000.0)


# ----------------------------------------------------------------------------
# Detector emulation
# ----------------------------------------------------------------------------
class DetectorEmulator:
    def __init__(self, cfg: SimConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.K = np.array([[cfg.fx, 0, cfg.cx], [0, cfg.fy, cfg.cy], [0, 0, 1.0]])
        h = cfg.inner_size_m / 2.0
        self.obj_in = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], dtype=np.float64)
        self.last: Optional[Dict[str, Any]] = None
        self.last_t: float = -1e9
        self.bias_yaw = math.radians(rng.uniform(-cfg.att_bias_deg, cfg.att_bias_deg))
        self.bias_pitch = math.radians(rng.uniform(-cfg.att_bias_deg, cfg.att_bias_deg))

    @staticmethod
    def _R_from_angles(yaw: float, pitch: float, roll: float) -> np.ndarray:
        n = np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
        n /= np.linalg.norm(n)
        x0 = np.array([math.cos(roll), math.sin(roll), 0.0])
        r1 = x0 - n * float(x0 @ n)
        r1 /= np.linalg.norm(r1)
        r2 = np.cross(n, r1)
        return np.column_stack([r1, r2, n])

    def _project(self, pts_c: np.ndarray) -> np.ndarray:
        uv = (self.K @ pts_c.T).T
        return uv[:, :2] / uv[:, 2:3]

    def measure(self, p_c: np.ndarray, R_rel: np.ndarray, t_now: float, frame_ts: float) -> Dict[str, Any]:
        cfg = self.cfg
        rng = self.rng
        z = float(p_c[2])
        yaw_t, pitch_t, roll_t = RigModel.attitude_from_R(R_rel)
        # Visibility of the 20 mm tag and of the whole 60 mm board
        pts_c_true = (R_rel @ self.obj_in.T).T + p_c
        uv_true = self._project(pts_c_true)
        m = 8
        tag_visible = (z > 0.026 and z < 0.45 and np.all(uv_true[:, 0] > m) and np.all(uv_true[:, 0] < cfg.img_w - m)
                       and np.all(uv_true[:, 1] > m) and np.all(uv_true[:, 1] < cfg.img_h - m))
        bh = cfg.board_half_m
        board_corners = np.array([[-bh, -bh, 0], [bh, -bh, 0], [bh, bh, 0], [-bh, bh, 0]])
        uv_board = self._project((R_rel @ board_corners.T).T + p_c)
        board_visible = tag_visible and bool(np.all(uv_board[:, 0] > m) and np.all(uv_board[:, 0] < cfg.img_w - m)
                                             and np.all(uv_board[:, 1] > m) and np.all(uv_board[:, 1] < cfg.img_h - m))
        dropped = rng.random() < cfg.drop_prob
        if not tag_visible or dropped:
            # Detector bridging: re-use the last inner pose for < 0.5 s when Z < 160 mm
            if (self.last is not None and (t_now - self.last_t) < 0.5 and self.last["standoff_z"] < 0.160):
                d = dict(self.last)
                d["pose_stale"] = True
                d["pose_age_s"] = t_now - self.last_t
                d["frame_ts"] = frame_ts
                return d
            return {"detected": False, "outer_detected": False, "inner_detected": False,
                    "confidence": 0.0, "phi_fov": 1.0, "fov_truncated": False, "frame_ts": frame_ts,
                    "standoff_z": 0.0, "tvec": None, "pose_stale": False, "board_detections": [],
                    "dist_x_mm": 0.0, "dist_y_mm": 0.0, "dist_z_mm": 0.0, "annotated_frame": None}
        # Noise models
        zs = (z / 0.100)
        sb = cfg.depth_scale_bias
        z_m = sb * z + rng.normal(0.0, cfg.z_noise_mm_at_100 * zs * zs / 1000.0)
        x_m = sb * float(p_c[0]) + rng.normal(0.0, cfg.xy_noise_mm_at_100 * zs / 1000.0)
        y_m = sb * float(p_c[1]) + rng.normal(0.0, cfg.xy_noise_mm_at_100 * zs / 1000.0)
        tvec = np.array([[x_m], [y_m], [z_m]])
        # attitude noise: lever-arm model used by the controller (board 40 mm span vs tag 20 mm)
        size = 0.040 if board_visible else 0.020
        px_per_deg = 0.52 * (size / 0.020) ** 2 * (0.070 / max(z, 0.03)) ** 2 * (cfg.fx / 1245.0)
        sig = math.radians(0.3 / max(px_per_deg, 1e-6)) * cfg.att_noise_scale
        yaw_m = yaw_t + self.bias_yaw + rng.normal(0.0, sig)
        pitch_m = pitch_t + self.bias_pitch + rng.normal(0.0, sig)
        roll_m = roll_t + rng.normal(0.0, math.radians(0.2))
        R_in = self._R_from_angles(yaw_m, pitch_m, roll_m)
        R_board = R_in if board_visible else None
        # Image features of the 20 mm tag with pixel noise (used by the IBVS law)
        uv = uv_true + rng.normal(0.0, cfg.px_noise, size=uv_true.shape)
        feat_norm = np.column_stack([(uv[:, 0] - cfg.cx) / cfg.fx, (uv[:, 1] - cfg.cy) / cfg.fy])
        depths = (R_in @ self.obj_in.T).T[:, 2] + z_m
        # FOV margin (outer 100 mm ring formula, outer never detected on the board-only target)
        phi_x = 1.0 - (2.0 * cfg.fx / (cfg.img_w * max(z_m, 0.01))) * (0.05 + abs(x_m))
        phi_y = 1.0 - (2.0 * cfg.fy / (cfg.img_h * max(z_m, 0.01))) * (0.05 + abs(y_m))
        phi = min(phi_x, phi_y)
        det = {
            "detected": True, "outer_detected": False, "inner_detected": True, "confidence": 0.95,
            "dist_x_mm": x_m * 1000.0, "dist_y_mm": y_m * 1000.0, "dist_z_mm": z_m * 1000.0,
            "dist_3d_mm": float(np.linalg.norm(tvec) * 1000.0),
            "features_2d": uv.astype(np.float32), "features_norm": feat_norm, "features_depth": depths,
            "features_2d_out": None, "features_norm_out": None, "features_depth_out": None,
            "features_2d_in": uv.astype(np.float32), "features_norm_in": feat_norm, "features_depth_in": depths,
            "standoff_z": float(z_m), "depth_m": float(z_m), "tvec": tvec, "rvec": None,
            "R_mat": R_in, "C_Lc": R_in, "R_mat_in": R_in, "R_mat_board": R_board,
            "board_span_m": 0.040 if board_visible else 0.0,
            "board_detections": [(10, None), (11, None), (12, None), (13, None)] if board_visible else [],
            "R_mat_out": None, "pose_stale": False, "pose_age_s": 0.0,
            "delta_x": x_m, "delta_y": y_m, "phi_fov": phi, "phi_x": phi_x, "phi_y": phi_y,
            "fov_truncated": phi <= 0.0, "reprojection_error": 0.4, "annotated_frame": None,
            "frame_ts": frame_ts,
        }
        self.last = det
        self.last_t = t_now
        return det


# ----------------------------------------------------------------------------
# Controller factory
# ----------------------------------------------------------------------------
def make_controller(name: str, cfg: SimConfig, standoff_m: float, standoff_tol_m: float):
    K = np.array([[cfg.fx, 0, cfg.cx], [0, cfg.fy, cfg.cy], [0, 0, 1.0]])
    name = name.upper()
    if name in ("LQG", "LQG-SEQ", "LQR", "ESO", "PID"):
        law = "LQG" if name == "LQG-SEQ" else name
        ctl = IBVSControllerNode(
            camera_matrix=K, target_type="circular", outer_size_m=0.100, inner_size_m=cfg.inner_size_m,
            standoff_depth_m=standoff_m, standoff_tolerance_m=standoff_tol_m,
            sequential_1dof=(name == "LQG-SEQ"), control_law=law,
            dock_verify_time_s=cfg.dock_verify_s,
        )
        return ctl
    if name == "AXIS":
        if AxisDockingController is None:
            raise SystemExit("axis_docking_controller.py not found next to this script")
        return AxisDockingController(
            camera_matrix=K, inner_size_m=cfg.inner_size_m,
            standoff_depth_m=standoff_m, standoff_tolerance_m=standoff_tol_m,
            dock_verify_time_s=cfg.dock_verify_s,
        )
    raise SystemExit(f"Unknown controller {name}")


# ----------------------------------------------------------------------------
# One trial
# ----------------------------------------------------------------------------
def run_trial(cfg: SimConfig, idx: int, seed: int, trace: Optional[List[Dict[str, float]]] = None) -> TrialResult:
    rng = np.random.default_rng(seed)
    z0 = rng.uniform(cfg.z0_min_mm, cfg.z0_max_mm) / 1000.0
    dx0 = rng.uniform(-cfg.lat0_mm, cfg.lat0_mm) / 1000.0
    dy0 = rng.uniform(-cfg.lat0_mm, cfg.lat0_mm) / 1000.0
    yaw0 = math.radians(rng.uniform(-cfg.att0_deg, cfg.att0_deg))
    pitch0 = math.radians(rng.uniform(-cfg.att0_deg, cfg.att0_deg))
    tgt_yaw = math.radians(rng.uniform(-1.0, 1.0))
    tgt_pitch = math.radians(rng.uniform(-1.0, 1.0))

    rig = RigModel(cfg, rng, z0, dx0, dy0, yaw0, pitch0, tgt_yaw, tgt_pitch)
    det_emu = DetectorEmulator(cfg, rng)
    standoff_mm = cfg.fcc_standoff_mm if cfg.fcc_standoff_mm is not None else cfg.depth_scale_bias * cfg.true_mate_mm
    tol_mm = cfg.fcc_standoff_tol_mm if cfg.fcc_standoff_tol_mm is not None else (10.0 if cfg.controller.upper() != "AXIS" else 9.0)
    ctl = make_controller(cfg.controller, cfg, standoff_mm / 1000.0, tol_mm / 1000.0)
    ctl.set_mode("IBVS_ACTIVE")

    dt = cfg.phys_dt
    t = 0.0
    frame_period = 1.0 / cfg.frame_rate_hz
    host_period = 1.0 / cfg.host_rate_hz
    next_frame = 0.0
    next_host = 0.0
    pending_ctl: Optional[Tuple[float, float, Dict[str, Any]]] = None  # (t_run, frame_ts, truth)
    pending_cmds: List[Tuple[float, np.ndarray, str]] = []            # (t_active, twist, mode)
    active_twist = np.zeros(6)
    active_mode = "IBVS_ACTIVE"
    hist: List[Tuple[float, np.ndarray, np.ndarray]] = []             # (t, p_c, R_rel) for exposure lookup
    ws_limit_s = 0.0
    stall_s = 0.0
    lost_s = 0.0
    last_debug: Dict[str, Any] = {}
    reason = "TIMEOUT"
    passed = False
    docked_at: Optional[float] = None

    while t < cfg.t_max_s:
        # --- record truth for exposure look-up
        p_c, R_rel = rig.relative()
        hist.append((t, p_c.copy(), R_rel.copy()))
        if len(hist) > 200:
            hist.pop(0)

        # --- camera frame capture
        if t >= next_frame:
            next_frame += frame_period
            t_exp = t - cfg.cam_latency_s
            p_e, R_e = p_c, R_rel
            for (th, ph, Rh) in hist:
                if th >= t_exp:
                    p_e, R_e = ph, Rh
                    break
            pending_ctl = (t + cfg.proc_delay_s, t, {"p": p_e, "R": R_e})

        # --- controller runs after processing delay
        if pending_ctl is not None and t >= pending_ctl[0]:
            t_run, frame_ts, truth = pending_ctl
            pending_ctl = None
            det = det_emu.measure(truth["p"], truth["R"], t, frame_ts)
            # Host telemetry sync (mirrors main_fcc_runner._sync_host_telemetry)
            if cfg.host_reports_state:
                ctl.host_workspace_limited = rig.ws_limited
                ctl.host_cable_hold = rig.cable_hold
                ctl.host_guidance_phase = "TRACKING"
            else:
                ctl.host_workspace_limited = False
                ctl.host_cable_hold = False
                ctl.host_guidance_phase = ""
            twist, dbg = ctl.compute_control_step(det, t)
            last_debug = dbg
            if cfg.legacy_host_sync and not cfg.host_reports_state and ctl.current_mode == "IBVS_ACTIVE":
                # Pre-fix runner: a host that never reports docking_state made it call this every frame
                ctl.notify_command_not_applied()
            if dbg.get("docked", False):
                twist = np.zeros(6)
                docked_at = t
            pending_cmds.append((t + cfg.link_latency_s, np.asarray(twist, dtype=np.float64).copy(), ctl.current_mode))
            if trace is not None:
                trace.append({
                    "t": t, "z_true_mm": float(p_c[2] * 1000.0), "lat_true_mm": float(np.hypot(p_c[0], p_c[1]) * 1000.0),
                    "z_meas_mm": float(dbg.get("standoff_z_mm", 0.0)), "vx": float(twist[0] * 1000), "vy": float(twist[1] * 1000),
                    "vz": float(twist[2] * 1000), "wy": float(twist[4]), "wz": float(twist[5]),
                    "phase": str(dbg.get("guidance_phase", "")), "ws": rig.ws_limited, "hold": rig.cable_hold,
                    "ref_lead_mm": float((rig.ref[0] - rig.act[0]) * 1000.0),
                })
            if docked_at is not None:
                break

        # --- commands become active after the link dead time
        while pending_cmds and t >= pending_cmds[0][0]:
            _, active_twist, active_mode = pending_cmds.pop(0)

        # --- host integrates at 50 Hz
        if t >= next_host:
            next_host += host_period
            rig.host_integrate(active_twist, host_period, active_mode)
            if rig.ws_limited:
                ws_limit_s += host_period
            if rig.fwd_blocked and active_twist[0] > 1e-4:
                stall_s += host_period

        rig.step(dt)
        t += dt

        if last_debug and not last_debug.get("target_detected", True):
            lost_s += dt
        else:
            lost_s = 0.0
        if lost_s > 5.0:
            reason = "TARGET_LOST"
            break
        if ws_limit_s > 4.0:
            reason = "WORKSPACE_LIMIT"
            break

    p_c, R_rel = rig.relative()
    gap_mm = float(p_c[2] * 1000.0 - cfg.true_mate_mm)
    lat_mm = float(math.hypot(p_c[0], p_c[1]) * 1000.0)
    yaw, pitch, _ = RigModel.attitude_from_R(R_rel)
    if docked_at is not None:
        if gap_mm <= 1.5 and lat_mm <= 2.5:
            passed, reason = True, "DOCKED"
        else:
            reason = "FALSE_DOCK"
    return TrialResult(
        idx=idx, passed=passed, reason=reason, t_end_s=t, gap_mm=gap_mm, lateral_mm=lat_mm,
        yaw_deg=math.degrees(yaw), pitch_deg=math.degrees(pitch), phase=str(last_debug.get("guidance_phase", "")),
        ws_limit_s=ws_limit_s, stall_s=stall_s,
        details={"z0_mm": z0 * 1000, "dx0_mm": dx0 * 1000, "dy0_mm": dy0 * 1000,
                 "yaw0_deg": math.degrees(yaw0), "pitch0_deg": math.degrees(pitch0),
                 "z_meas_end_mm": float(last_debug.get("standoff_z_mm", 0.0))},
    )


def run_batch(cfg: SimConfig) -> List[TrialResult]:
    results = []
    for i in range(cfg.trials):
        r = run_trial(cfg, i, cfg.seed * 1000 + i)
        results.append(r)
        if cfg.verbose:
            print(f"  [{i + 1:2d}/{cfg.trials}] {'PASS' if r.passed else 'FAIL':4s} {r.reason:15s} "
                  f"t={r.t_end_s:5.1f}s gap={r.gap_mm:5.1f}mm lat={r.lateral_mm:4.1f}mm "
                  f"yaw={r.yaw_deg:+4.1f} pitch={r.pitch_deg:+4.1f} ws={r.ws_limit_s:4.1f}s phase={r.phase}")
    return results


def summarize(name: str, results: List[TrialResult]) -> str:
    n = len(results)
    p = sum(r.passed for r in results)
    reasons: Dict[str, int] = {}
    for r in results:
        reasons[r.reason] = reasons.get(r.reason, 0) + 1
    t_ok = [r.t_end_s for r in results if r.passed]
    t_str = f"{np.mean(t_ok):5.1f}s" if t_ok else "  n/a"
    rs = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]))
    return f"{name:8s} pass {p:2d}/{n:2d}  mean dock time {t_str}  [{rs}]"


def parse_args(argv=None) -> SimConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg = SimConfig()
    ap.add_argument("--controller", default=cfg.controller, help="LQG | LQG-SEQ | LQR | ESO | PID | AXIS")
    ap.add_argument("--compare", action="store_true", help="Run LQG, LQG-SEQ and AXIS with identical seeds")
    ap.add_argument("--trials", type=int, default=cfg.trials)
    ap.add_argument("--seed", type=int, default=cfg.seed)
    ap.add_argument("--t-max", type=float, default=cfg.t_max_s)
    ap.add_argument("--stiction-mm", type=float, default=cfg.stiction_mm)
    ap.add_argument("--tau-s", type=float, default=cfg.tau_s)
    ap.add_argument("--kv", type=float, default=cfg.kv_per_s)
    ap.add_argument("--no-host-state", action="store_true", help="Host sends no docking_state / limit flags")
    ap.add_argument("--no-cable-hold", action="store_true", help="Host has no stalled-winch detection (keeps integrating forward)")
    ap.add_argument("--legacy-host-sync", action="store_true", help="With --no-host-state: emulate the pre-fix runner (S-curve reset every frame)")
    ap.add_argument("--v-min-move", type=float, default=cfg.v_min_move_mmps, help="Slowest sustainable axis speed, mm/s (stick-slip below)")
    ap.add_argument("--frame-rate", type=float, default=cfg.frame_rate_hz)
    ap.add_argument("--true-mate-mm", type=float, default=cfg.true_mate_mm, help="Physical lens-to-marker distance at hard mate")
    ap.add_argument("--depth-scale-bias", type=float, default=cfg.depth_scale_bias)
    ap.add_argument("--true-mate-reading-mm", type=float, default=None,
                    help="What the detector READS at hard mate (sets depth-scale-bias = reading / true-mate)")
    ap.add_argument("--fcc-standoff-mm", type=float, default=None, help="Standoff the FCC is configured with (default: calibrated)")
    ap.add_argument("--fcc-standoff-tol-mm", type=float, default=None)
    ap.add_argument("--dock-verify-s", type=float, default=cfg.dock_verify_s, help="Stationary verification hold duration, s (default: 3.5)")
    ap.add_argument("--lat0-mm", type=float, default=cfg.lat0_mm)
    ap.add_argument("--att0-deg", type=float, default=cfg.att0_deg)
    ap.add_argument("--att-bias-deg", type=float, default=cfg.att_bias_deg)
    ap.add_argument("--drop-prob", type=float, default=cfg.drop_prob)
    ap.add_argument("--cam-lever-m", type=float, default=cfg.cam_lever_m)
    ap.add_argument("--trace", type=str, default=None, help="Write a per-step CSV trace of trial 0 to this path")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    cfg.controller = a.controller
    cfg.trials = a.trials
    cfg.seed = a.seed
    cfg.t_max_s = a.t_max
    cfg.stiction_mm = a.stiction_mm
    cfg.tau_s = a.tau_s
    cfg.kv_per_s = a.kv
    cfg.host_reports_state = not a.no_host_state
    cfg.host_cable_hold = not a.no_cable_hold
    cfg.legacy_host_sync = a.legacy_host_sync
    cfg.v_min_move_mmps = a.v_min_move
    cfg.frame_rate_hz = a.frame_rate
    cfg.true_mate_mm = a.true_mate_mm
    cfg.depth_scale_bias = a.depth_scale_bias
    if a.true_mate_reading_mm is not None:
        cfg.depth_scale_bias = a.true_mate_reading_mm / a.true_mate_mm
    cfg.fcc_standoff_mm = a.fcc_standoff_mm
    cfg.fcc_standoff_tol_mm = a.fcc_standoff_tol_mm
    cfg.dock_verify_s = a.dock_verify_s
    cfg.lat0_mm = a.lat0_mm
    cfg.att0_deg = a.att0_deg
    cfg.att_bias_deg = a.att_bias_deg
    cfg.drop_prob = a.drop_prob
    cfg.cam_lever_m = a.cam_lever_m
    cfg.verbose = a.verbose
    cfg._compare = a.compare          # type: ignore[attr-defined]
    cfg._trace = a.trace              # type: ignore[attr-defined]
    return cfg


def main(argv=None) -> int:
    cfg = parse_args(argv)
    t0 = time.time()
    print("=" * 78)
    print("GRAVITAS DOCKING MONTE CARLO (rig model, not hardware)")
    print(f"stiction {cfg.stiction_mm} mm | tau {cfg.tau_s} s | kv {cfg.kv_per_s}/s | host flags {'on' if cfg.host_reports_state else 'OFF'} | "
          f"true mate {cfg.true_mate_mm} mm | depth scale bias {cfg.depth_scale_bias:.3f} | "
          f"FCC standoff {cfg.fcc_standoff_mm if cfg.fcc_standoff_mm is not None else cfg.depth_scale_bias * cfg.true_mate_mm:.1f} mm")
    print("=" * 78)
    names = ["LQG", "LQG-SEQ", "AXIS"] if getattr(cfg, "_compare", False) else [cfg.controller]
    for name in names:
        cfg.controller = name
        if cfg.verbose:
            print(f"--- {name} ---")
        res = run_batch(cfg)
        print(summarize(name, res))
    trace_path = getattr(cfg, "_trace", None)
    if trace_path:
        cfg.controller = names[-1]
        tr: List[Dict[str, float]] = []
        run_trial(cfg, 0, cfg.seed * 1000, trace=tr)
        import csv
        with open(trace_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tr[0].keys()))
            w.writeheader()
            w.writerows(tr)
        print(f"trace of trial 0 ({names[-1]}) written to {trace_path}")
    print(f"({time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
