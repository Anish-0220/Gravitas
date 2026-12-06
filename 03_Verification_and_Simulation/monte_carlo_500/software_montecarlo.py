"""
software_montecarlo.py -- 500-Trial Full-System Monte Carlo Verification Suite for GRAVITAS.

Tests the complete existing end-to-end docking stack WITHOUT duplicating any controller code:
  1. Jetson FCC (30 Hz): AxisDockingController (Partitioned IBVS[XYZ] + PBVS[Attitude] -> Unified 6-DOF LQG
     -> Single Outer Lyapunov CLF + 3.5s verify, synchronized at timestamp t with zero per-axis S-curve skew)
     from Application_updated_2711/whole/axis_docking_controller.py
  2. Vision Emulation (30 Hz): DetectorEmulator (latency, Z^2 noise, frame drops, PnP bias, scale bias)
     from Application_updated_2711/whole/sim_docking_trials.py
  3. Host PC Bridge (50 Hz): IBVSBridgeAdapter (synchronized 6-DOF execution, wrench LP gate, cable-lag guard, 3.5s hold)
     from python_host/control/ibvs_bridge_adapter.py
  4. Host PC CDPR Plant (50 Hz): CDPRConfig, CDPRKinematics (mirrored swivel pulleys), LQRController (pose-varying QP),
     ActuatorModel (anti-droop), and CDPRPlantSimulator (23 RPM actuator speed limits, 8-cable tensions & lengths)
     from python_host/
"""
from __future__ import annotations

import concurrent.futures
import csv
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Resolve GRAVITAS package paths (01_CDPR_Core/python_host and 01_CDPR_Core/ibvs_fcc)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_GRAVITAS_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
_ROOT_DIR = os.path.join(_GRAVITAS_ROOT, "01_CDPR_Core")
_FCC_DIR = os.path.join(_ROOT_DIR, "ibvs_fcc")
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
if _FCC_DIR not in sys.path:
    sys.path.insert(0, _FCC_DIR)

from python_host.config import CDPRConfig
from python_host.control.kinematics import CDPRKinematics
from python_host.control.actuator_mapping import ActuatorModel
from python_host.control.lqr_controller import LQRController
from python_host.control.simulation import CDPRPlantSimulator
from python_host.control import ibvs_bridge_adapter as iba
from python_host.control.ibvs_bridge_adapter import IBVSBridgeAdapter, DockingState

from axis_docking_controller import AxisDockingController
from sim_docking_trials import SimConfig, DetectorEmulator, R_BC, body_rotation, rot_y, rot_z


@dataclass
class TrialSpec:
    idx: int
    seed: int
    category: str
    x0_mm: float
    y0_mm: float
    z0_mm: float
    roll0_deg: float
    pitch0_deg: float
    yaw0_deg: float
    mate_x_mm: float
    port_y_mm: float
    port_z_mm: float
    true_mate_mm: float
    true_mate_reading_mm: float
    att_bias_deg: float
    drop_prob: float
    stiction_mm: float
    record_trace: bool = False


@dataclass
class TrialOutcome:
    idx: int
    category: str
    passed: bool
    reason: str
    dock_time_s: float
    z0_mm: float
    lat0_mm: float
    x0_mm: float
    y0_mm: float
    z0_body_mm: float
    pitch0_deg: float
    yaw0_deg: float
    mate_x_mm: float
    port_y_mm: float
    port_z_mm: float
    final_gap_mm: float
    final_lat_mm: float
    final_pitch_deg: float
    final_yaw_deg: float
    min_tension_n: float
    max_tension_n: float
    ws_limit_s: float
    clf_projections: int
    max_bias_mmps: float


def build_500_trial_specs(master_seed: int = 20261128) -> List[TrialSpec]:
    """Generate 500 stratified full-system test cases including severe edge cases."""
    rng = np.random.default_rng(master_seed)
    specs: List[TrialSpec] = []
    idx = 0

    def add_case(cat: str, x0, y0, z0, r0, p0, yw0, mx, py, pz, read_mm, abias, drop, stic):
        nonlocal idx
        specs.append(TrialSpec(
            idx=idx, seed=master_seed + 17 * idx + 3, category=cat,
            x0_mm=float(x0), y0_mm=float(y0), z0_mm=float(z0),
            roll0_deg=float(r0), pitch0_deg=float(p0), yaw0_deg=float(yw0),
            mate_x_mm=float(mx), port_y_mm=float(py), port_z_mm=float(pz),
            true_mate_mm=73.0, true_mate_reading_mm=float(read_mm),
            att_bias_deg=float(abias), drop_prob=float(drop), stiction_mm=float(stic),
            record_trace=(idx in (0, 160, 260, 360, 440)),
        ))
        idx += 1

    # 1. Nominal Interior (150 trials)
    for _ in range(150):
        add_case(
            "1_Nominal_Interior",
            x0=rng.uniform(-45.0, -10.0),
            y0=rng.uniform(-28.0, 28.0),
            z0=rng.uniform(-28.0, 28.0),
            r0=rng.uniform(-1.5, 1.5),
            p0=rng.uniform(-3.0, 3.0),
            yw0=rng.uniform(-3.0, 3.0),
            mx=rng.uniform(32.0, 42.0),
            py=0.0, pz=0.0,
            read_mm=rng.uniform(71.5, 75.5),
            abias=rng.uniform(0.5, 3.0),
            drop=0.02, stic=1.0,
        )

    # 2. Far -X Rear Edge & Deep Corner Starts (100 trials)
    for _ in range(100):
        add_case(
            "2_Far_Rear_Edge",
            x0=rng.uniform(-62.0, -40.0),
            y0=rng.uniform(-38.0, 38.0),
            z0=rng.uniform(-38.0, 38.0),
            r0=rng.uniform(-2.0, 2.0),
            p0=rng.uniform(-3.5, 3.5),
            yw0=rng.uniform(-3.5, 3.5),
            mx=rng.uniform(34.0, 44.0),
            py=0.0, pz=0.0,
            read_mm=rng.uniform(71.0, 76.0),
            abias=rng.uniform(1.0, 5.0),
            drop=0.03, stic=1.2,
        )

    # 3. Extreme Lateral / Vertical FOV-Edge Starts (100 trials)
    for _ in range(100):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = rng.uniform(30.0, 46.0)
        add_case(
            "3_Extreme_FOV_Edge",
            x0=rng.uniform(-50.0, -25.0),
            y0=rad * math.cos(ang),
            z0=rad * math.sin(ang),
            r0=rng.uniform(-1.5, 1.5),
            p0=rng.uniform(-2.5, 2.5),
            yw0=rng.uniform(-2.5, 2.5),
            mx=rng.uniform(35.0, 42.0),
            py=0.0, pz=0.0,
            read_mm=rng.uniform(71.0, 76.0),
            abias=rng.uniform(1.0, 5.0),
            drop=0.02, stic=1.0,
        )

    # 4. Heavily Tilted Initial Manual Pose Edge Cases (75 trials)
    for _ in range(75):
        add_case(
            "4_Severe_Initial_Tilt",
            x0=rng.uniform(-45.0, -15.0),
            y0=rng.uniform(-25.0, 25.0),
            z0=rng.uniform(-25.0, 25.0),
            r0=rng.uniform(-5.0, 5.0),
            p0=rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 12.0),
            yw0=rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 12.0),
            mx=rng.uniform(34.0, 42.0),
            py=0.0, pz=0.0,
            read_mm=rng.uniform(71.0, 76.0),
            abias=rng.uniform(2.0, 6.0),
            drop=0.02, stic=1.0,
        )

    # 5. Off-Center Port on +X End + High Sensor/PnP/Stiction Stress (75 trials)
    for _ in range(75):
        py = rng.uniform(-24.0, 24.0)
        pz = rng.uniform(-24.0, 24.0)
        add_case(
            "5_OffCenter_Port_Stress",
            x0=rng.uniform(-48.0, -18.0),
            y0=py + rng.uniform(-26.0, 26.0),
            z0=pz + rng.uniform(-26.0, 26.0),
            r0=rng.uniform(-2.0, 2.0),
            p0=rng.uniform(-4.0, 4.0),
            yw0=rng.uniform(-4.0, 4.0),
            mx=rng.uniform(30.0, 45.0),
            py=py, pz=pz,
            read_mm=rng.uniform(73.5, 76.8),
            abias=rng.uniform(4.0, 8.0),
            drop=0.05, stic=1.8,
        )

    assert len(specs) == 500
    return specs


def _relative_camera_pose(
    ee_pos: np.ndarray,
    ee_ori: np.ndarray,
    p_T: np.ndarray,
    R_T: np.ndarray,
    cam_lever_m: float = 0.050,
) -> Tuple[np.ndarray, np.ndarray]:
    R_b = body_rotation(float(ee_ori[0]), float(ee_ori[1]), float(ee_ori[2]))
    p_cam = ee_pos + R_b @ np.array([-cam_lever_m, 0.0, 0.0], dtype=np.float64)
    R_c = R_b @ R_BC
    p_c = R_c.T @ (p_T - p_cam)
    R_rel = R_c.T @ R_T
    return p_c, R_rel


def _funnel_capture_mm(z_m: float, true_mate_mm: float = 70.0) -> float:
    r_entry = 20.0 * math.sin(math.radians(45.0)) * math.cos(math.pi / 3.0)  # 7.07 mm
    axial_rem = max(0.0, z_m * 1000.0 - true_mate_mm)
    return min(r_entry, 0.1 + axial_rem)


def run_single_trial(spec: TrialSpec) -> Tuple[TrialOutcome, Optional[Dict[str, List[float]]]]:
    """Run one complete closed-loop 30Hz Jetson + 50Hz Host CDPR trial."""
    # Silence audio chime and console prints inside worker processes
    iba.play_docked_sound = lambda: None

    import io
    import contextlib

    rng = np.random.default_rng(spec.seed)
    cfg = CDPRConfig()
    kin = CDPRKinematics(cfg)
    act_model = ActuatorModel(cfg, kin)
    lqr = LQRController(cfg, kin)

    x0 = np.zeros(12, dtype=np.float64)
    x0[0:3] = np.array([spec.x0_mm, spec.y0_mm, spec.z0_mm], dtype=np.float64) / 1000.0
    x0[3:6] = np.radians([spec.roll0_deg, spec.pitch0_deg, spec.yaw0_deg])

    sim = CDPRPlantSimulator(cfg, kin, act_model, lqr, initial_state=x0)
    bridge = IBVSBridgeAdapter(cfg, kin)

    sim_cfg = SimConfig(
        fx=1027.25,
        fy=1025.66,
        cx=629.69,
        cy=346.24,
        true_mate_mm=spec.true_mate_mm,
        depth_scale_bias=spec.true_mate_reading_mm / spec.true_mate_mm,
        att_bias_deg=spec.att_bias_deg,
        drop_prob=spec.drop_prob,
        stiction_mm=spec.stiction_mm,
        cam_lever_m=0.050,
    )
    det_emu = DetectorEmulator(sim_cfg, rng)
    K = np.array([[sim_cfg.fx, 0.0, sim_cfg.cx], [0.0, sim_cfg.fy, sim_cfg.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    fcc = AxisDockingController(
        camera_matrix=K,
        inner_size_m=sim_cfg.inner_size_m,
        standoff_depth_m=0.073,
        standoff_tolerance_m=0.005,
        dock_verify_time_s=3.5,
        enable_att_align=False,
    )
    fcc.set_mode("IBVS_ACTIVE")

    # Target docking port mounted on the +X end of the CDPR frame
    cam_lever_m = 0.050
    x_T = (spec.mate_x_mm / 1000.0) - cam_lever_m + (spec.true_mate_mm / 1000.0)
    p_T = np.array([x_T, spec.port_y_mm / 1000.0, spec.port_z_mm / 1000.0], dtype=np.float64)
    R_T = R_BC.copy()
    z_tip_m = (spec.true_mate_mm + 38.0) / 1000.0

    # Initial true relative state
    p_c0, _ = _relative_camera_pose(sim.position, sim.orientation, p_T, R_T, cam_lever_m)
    z0_true_mm = float(p_c0[2] * 1000.0)
    lat0_true_mm = float(math.hypot(p_c0[0], p_c0[1]) * 1000.0)

    # Multi-rate loop timing (50 Hz Host, 30 Hz Jetson camera/FCC)
    t = 0.0
    t_max_s = 60.0
    dt_host = 0.02
    frame_period = 1.0 / 30.0
    next_frame = 0.0
    pose_hist: List[Tuple[float, np.ndarray, np.ndarray]] = []
    pending_fcc: Optional[Tuple[float, float, np.ndarray, np.ndarray]] = None

    meas_lengths = sim.cable_lengths.copy()
    last_cmd_lengths = sim.cable_lengths.copy()

    min_T = 999.0
    max_T = 0.0
    ws_limit_s = 0.0
    clf_projs = 0
    max_bias = 0.0
    reason = "TIMEOUT"
    passed = False

    trace: Optional[Dict[str, List[float]]] = (
        {"t": [], "x": [], "y": [], "z": [], "z_cam": [], "lat": [], "pitch": [], "yaw": [],
         "t_min": [], "t_max": [], "lyap_v": [], "state": []}
        if spec.record_trace else None
    )

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        bridge.init_docking(sim.position, sim.orientation, current_time=t)

        while t < t_max_s:
            # Record true camera relative pose for exposure latency lookup
            p_c_true, R_rel_true = _relative_camera_pose(sim.position, sim.orientation, p_T, R_T, cam_lever_m)
            pose_hist.append((t, p_c_true.copy(), R_rel_true.copy()))
            if len(pose_hist) > 40:
                pose_hist.pop(0)

            # 1. Camera capture at 30 Hz
            if t >= next_frame - 1e-9:
                next_frame += frame_period
                t_exp = t - sim_cfg.cam_latency_s
                p_e, R_e = p_c_true, R_rel_true
                for th, ph, Rh in pose_hist:
                    if th >= t_exp:
                        p_e, R_e = ph, Rh
                        break
                pending_fcc = (t + sim_cfg.proc_delay_s, t, p_e, R_e)

            # 2. Jetson FCC control step after processing delay
            if pending_fcc is not None and t >= pending_fcc[0] - 1e-9:
                _, f_ts, p_e, R_e = pending_fcc
                pending_fcc = None
                det = det_emu.measure(p_e, R_e, t, f_ts)

                # Host -> FCC telemetry sync
                fcc.host_workspace_limited = bridge.workspace_limited
                fcc.host_cable_hold = bridge.cable_hold
                fcc.host_guidance_phase = bridge.guidance_phase
                fcc.integrated_pose[3:6] = np.degrees(sim.orientation)
                if bridge.docking_state != DockingState.TRACKING:
                    fcc.notify_command_not_applied()

                tw_fcc, dbg = fcc.compute_control_step(det, t)
                if dbg.get("lyapunov_projected", False):
                    clf_projs += 1
                max_bias = max(max_bias, float(dbg.get("bias_trans_norm_mmps", 0.0)))

                # Deliver FCC packet directly to Host bridge state (same fields as _rx_worker)
                with bridge.lock:
                    bridge.last_packet_time = t
                    bridge.packet_count += 1
                    bridge.fcc_mode = fcc.current_mode
                    bridge.fcc_control_law = "AXIS"
                    bridge.fcc_guidance_phase = str(dbg.get("guidance_phase", ""))
                    bridge.ibvs_twist[:] = tw_fcc
                    bridge.target_detected = bool(dbg.get("target_detected", False))
                    bridge.confidence = float(det.get("confidence", 0.95 if bridge.target_detected else 0.0))
                    bridge.tracking_error_px = float(dbg.get("tracking_error_px", 0.0))
                    if bridge.target_detected:
                        bridge.standoff_z_mm = float(dbg.get("standoff_z_mm", bridge.standoff_z_mm))
                        bridge.dist_x_mm = float(dbg.get("dist_x_mm", 0.0))
                        bridge.dist_y_mm = float(dbg.get("dist_y_mm", 0.0))
                        bridge.lateral_mm = float(math.hypot(bridge.dist_x_mm, bridge.dist_y_mm))
                    else:
                        bridge.lateral_mm = 999.0
                    bridge.docked_flag = bool(dbg.get("docked", False))
                    bridge.hard_stop = bool(dbg.get("hard_stop", False))
                    bridge.standoff_in_tol = bool(dbg.get("standoff_in_tolerance", False))
                    bridge.standoff_target_mm = float(dbg.get("standoff_target_mm", 73.0))
                    bridge.standoff_tol_mm = float(dbg.get("standoff_tolerance_mm", 5.0))

            # 3. Host PC 50 Hz step (IBVSBridgeAdapter + CDPRPlantSimulator)
            x_des, _, _, st = bridge.compute_docking_step(
                current_pos=sim.position,
                current_ori=sim.orientation,
                dt=dt_host,
                current_time=t,
                commanded_lengths=last_cmd_lengths,
                measured_lengths=meas_lengths,
            )
            if bridge.workspace_limited:
                ws_limit_s += dt_host

            prev_pos = sim.position.copy()
            prev_ori = sim.orientation.copy()
            tlm = sim.step(x_des, dt=dt_host)
            tensions = np.asarray(tlm["tensions_n"], dtype=np.float64)
            last_cmd_lengths = np.asarray(tlm["cable_lengths_m"], dtype=np.float64)
            min_T = min(min_T, float(np.min(tensions)))
            max_T = max(max_T, float(np.max(tensions)))

            # Physical docking port funnel & hard-stop contact constraint on simulated EE
            p_c_cand, _ = _relative_camera_pose(sim.position, sim.orientation, p_T, R_T, cam_lever_m)
            z_c = float(p_c_cand[2])
            lat_c_mm = float(math.hypot(p_c_cand[0], p_c_cand[1]) * 1000.0)
            if z_c < z_tip_m:
                r_cap = _funnel_capture_mm(z_c, spec.true_mate_mm)
                p_c_prev, _ = _relative_camera_pose(prev_pos, prev_ori, p_T, R_T, cam_lever_m)
                if lat_c_mm > r_cap + 0.5 and z_c < float(p_c_prev[2]):
                    # Blocked by petal tip
                    sim._state[0] = prev_pos[0]
                    sim._state[6] = 0.0
                elif lat_c_mm > r_cap and lat_c_mm > 1e-6:
                    # Passive 45-deg petal funnel centering
                    scale_s = r_cap / lat_c_mm
                    R_b_c = body_rotation(float(sim._state[3]), float(sim._state[4]), float(sim._state[5]))
                    R_c_c = R_b_c @ R_BC
                    shift_c = np.array([p_c_cand[0] * (1.0 - scale_s), p_c_cand[1] * (1.0 - scale_s), 0.0])
                    sim._state[0:3] += R_c_c @ shift_c
                # Hard stop at physical mate plane
                p_c_post, _ = _relative_camera_pose(sim.position, sim.orientation, p_T, R_T, cam_lever_m)
                if float(p_c_post[2]) < spec.true_mate_mm / 1000.0:
                    pen = (spec.true_mate_mm / 1000.0) - float(p_c_post[2])
                    sim._state[0] -= pen
                    sim._state[6] = min(0.0, float(sim._state[6]))

            # Update simulated encoder measured lengths from actual post-contact pose + stiction lag
            R_act = kin.euler_to_rotation_matrix(sim.orientation)
            phys_lengths = kin.compute_geometric_lengths(sim.position, R_act)
            diff_l = phys_lengths - meas_lengths
            stic_m = spec.stiction_mm / 1000.0
            move_mask = np.abs(diff_l) > stic_m * 0.25
            meas_lengths[move_mask] += (dt_host / (0.08 + dt_host)) * diff_l[move_mask]

            if trace is not None:
                p_c_tr, _ = _relative_camera_pose(sim.position, sim.orientation, p_T, R_T, cam_lever_m)
                trace["t"].append(t)
                trace["x"].append(float(sim.position[0] * 1000.0))
                trace["y"].append(float(sim.position[1] * 1000.0))
                trace["z"].append(float(sim.position[2] * 1000.0))
                trace["z_cam"].append(float(p_c_tr[2] * 1000.0))
                trace["lat"].append(float(math.hypot(p_c_tr[0], p_c_tr[1]) * 1000.0))
                trace["pitch"].append(float(math.degrees(sim.orientation[1])))
                trace["yaw"].append(float(math.degrees(sim.orientation[2])))
                trace["t_min"].append(float(np.min(tensions)))
                trace["t_max"].append(float(np.max(tensions)))
                trace["lyap_v"].append(float(fcc.last_lyap_v))
                trace["state"].append(1.0 if bridge._dock_verifying else (2.0 if st == DockingState.DOCKED else 0.0))

            if st == DockingState.DOCKED:
                break

            t += dt_host

    # Evaluate true physical accuracy at end of trial
    p_c_fin, _ = _relative_camera_pose(sim.position, sim.orientation, p_T, R_T, cam_lever_m)
    final_gap_mm = float(p_c_fin[2] * 1000.0 - spec.true_mate_mm)
    final_lat_mm = float(math.hypot(p_c_fin[0], p_c_fin[1]) * 1000.0)
    final_pitch_deg = float(math.degrees(sim.orientation[1]))
    final_yaw_deg = float(math.degrees(sim.orientation[2]))
    att_ok = max(abs(final_pitch_deg), abs(final_yaw_deg)) <= 2.5
    tension_ok = (min_T >= 4.95) and (max_T <= 50.05)

    if bridge.docking_state == DockingState.DOCKED:
        if final_gap_mm <= 2.0 and final_lat_mm <= 3.0 and att_ok and tension_ok:
            passed = True
            reason = "DOCKED"
        elif final_gap_mm > 2.0:
            reason = "FALSE_DOCK_GAP"
        elif final_lat_mm > 3.0:
            reason = "FALSE_DOCK_LAT"
        elif not att_ok:
            reason = "ATTITUDE_UNLEVEL"
        else:
            reason = "TENSION_VIOLATION"
    else:
        if bridge.docking_state == DockingState.SEARCHING:
            reason = "TARGET_LOST_FOV"
        elif ws_limit_s > 5.0:
            reason = "WORKSPACE_LIMIT"
        else:
            reason = "TIMEOUT"

    outcome = TrialOutcome(
        idx=spec.idx, category=spec.category, passed=passed, reason=reason,
        dock_time_s=round(t, 2), z0_mm=round(z0_true_mm, 2), lat0_mm=round(lat0_true_mm, 2),
        x0_mm=round(spec.x0_mm, 2), y0_mm=round(spec.y0_mm, 2), z0_body_mm=round(spec.z0_mm, 2),
        pitch0_deg=round(spec.pitch0_deg, 2), yaw0_deg=round(spec.yaw0_deg, 2),
        mate_x_mm=round(spec.mate_x_mm, 2), port_y_mm=round(spec.port_y_mm, 2), port_z_mm=round(spec.port_z_mm, 2),
        final_gap_mm=round(final_gap_mm, 3), final_lat_mm=round(final_lat_mm, 3),
        final_pitch_deg=round(final_pitch_deg, 3), final_yaw_deg=round(final_yaw_deg, 3),
        min_tension_n=round(min_T, 2), max_tension_n=round(max_T, 2),
        ws_limit_s=round(ws_limit_s, 2), clf_projections=clf_projs, max_bias_mmps=round(max_bias, 2),
    )
    return outcome, trace


def generate_plots(outcomes: List[TrialOutcome], traces: Dict[str, Dict[str, List[float]]], out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- Plot 1: 4-Panel 500-Trial Monte Carlo Summary Dashboard ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=140)
    fig.suptitle(
        f"GRAVITAS Full-System Monte Carlo Verification (N = {len(outcomes)} Trials: "
        f"Partitioned IBVS[XYZ] + PBVS[Att] -> 6-DOF LQG -> Lyapunov CLF + 3.5s Hold)",
        fontsize=12.5, fontweight="bold",
    )

    # Panel 1: Pass Rate by Edge-Case Category
    ax = axes[0, 0]
    cats = sorted(set(o.category for o in outcomes))
    short_names = [c.split("_", 1)[1].replace("_", "\n") for c in cats]
    pass_rates = []
    counts_lbl = []
    for c in cats:
        sub = [o for o in outcomes if o.category == c]
        p = sum(o.passed for o in sub)
        pass_rates.append(100.0 * p / len(sub))
        counts_lbl.append(f"{p}/{len(sub)}\n({100.0 * p / len(sub):.1f}%)")
    colors = ["#1f9d55" if r >= 95.0 else ("#d97706" if r >= 85.0 else "#dc2626") for r in pass_rates]
    bars = ax.bar(short_names, pass_rates, color=colors, edgecolor="#1f2937", linewidth=0.9)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Docking Success Rate (%)")
    ax.set_title("Success Rate Across 500 Edge-Case Trials")
    ax.grid(axis="y", alpha=0.3)
    for b, lbl in zip(bars, counts_lbl):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.8, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: Final Physical Gap & Lateral Alignment Error (Passed Trials)
    ax = axes[0, 1]
    passed_list = [o for o in outcomes if o.passed]
    gaps = [max(0.0, o.final_gap_mm) for o in passed_list]
    lats = [o.final_lat_mm for o in passed_list]
    ax.hist(gaps, bins=25, alpha=0.72, color="#2563eb", label=f"Axial Gap (mean={np.mean(gaps):.3f} mm, max={np.max(gaps):.3f} mm)")
    ax.hist(lats, bins=25, alpha=0.68, color="#16a34a", label=f"Lateral Error (mean={np.mean(lats):.3f} mm, max={np.max(lats):.3f} mm)")
    ax.axvline(2.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Gap Pass Limit (2.0 mm)")
    ax.set_xlabel("Final Physical Error at DOCKED (mm)")
    ax.set_ylabel("Trial Count")
    ax.set_title("Terminal Physical Docking Accuracy Distribution")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel 3: Dock Time Distribution (Including 3.5 s Stationary Hold)
    ax = axes[1, 0]
    times_by_cat = [[o.dock_time_s for o in outcomes if o.category == c and o.passed] for c in cats]
    ax.boxplot(times_by_cat, tick_labels=short_names, patch_artist=True,
               boxprops=dict(facecolor="#93c5fd", color="#1e3a8a"),
               medianprops=dict(color="#dc2626", linewidth=1.8))
    ax.set_ylabel("Total Docking Time incl. 3.5s Verify Hold (s)")
    ax.set_title("Docking Convergence Time by Edge-Case Category")
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: Spatial Workspace Coverage Map (Initial X0 vs Initial Lateral Offset)
    ax = axes[1, 1]
    p_x = [o.x0_mm for o in outcomes if o.passed]
    p_lat = [o.lat0_mm for o in outcomes if o.passed]
    f_x = [o.x0_mm for o in outcomes if not o.passed]
    f_lat = [o.lat0_mm for o in outcomes if not o.passed]
    ax.scatter(p_x, p_lat, s=16, alpha=0.65, c="#16a34a", label=f"PASS ({len(p_x)})")
    if f_x:
        ax.scatter(f_x, f_lat, s=36, marker="x", c="#dc2626", linewidths=1.6, label=f"FAIL ({len(f_x)})")
    ax.set_xlabel("Initial EE Body X Position in CDPR Frame (mm)")
    ax.set_ylabel("Initial Camera Lateral Offset to Port (mm)")
    ax.set_title("Initial Condition Envelope (500 Starts -> +X End Port)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(out_dir, "montecarlo_500_summary.png"), dpi=140)
    plt.close(fig)

    # --- Plot 2: Detailed Representative Edge-Case Time Histories ---
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    fig2.suptitle(
        "Representative Edge-Case Full-System Time Histories (Showing 3.5s Stationary Verify Hold & Self-Leveling)",
        fontsize=12.5, fontweight="bold",
    )
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]

    for (cat_name, tr), col in zip(traces.items(), palette):
        lbl = cat_name.split("_", 1)[1].replace("_", " ")
        axes2[0, 0].plot(tr["t"], tr["z_cam"], color=col, linewidth=1.6, label=lbl)
        axes2[0, 1].plot(tr["t"], tr["lat"], color=col, linewidth=1.6, label=lbl)
        axes2[1, 0].plot(tr["t"], tr["pitch"], color=col, linewidth=1.5, label=f"{lbl} pitch")
        axes2[1, 0].plot(tr["t"], tr["yaw"], color=col, linewidth=1.1, linestyle="--")
        axes2[1, 1].plot(tr["t"], tr["t_min"], color=col, linewidth=1.5, label=f"{lbl} T_min/T_max")
        axes2[1, 1].plot(tr["t"], tr["t_max"], color=col, linewidth=1.1, linestyle="--")

    axes2[0, 0].axhline(73.0, color="#111827", linestyle=":", linewidth=1.2, label="True Mate (73 mm)")
    axes2[0, 0].axhline(111.0, color="#6b7280", linestyle="--", linewidth=1.0, label="Petal Tips (111 mm)")
    axes2[0, 0].set_ylabel("True Standoff Z (mm)")
    axes2[0, 0].set_xlabel("Time (s)")
    axes2[0, 0].set_title("Axial Standoff Z(t) & 3.5s Flat Verify Hold ([68, 78] mm)")
    axes2[0, 0].legend(fontsize=7.5)
    axes2[0, 0].grid(alpha=0.3)

    axes2[0, 1].axhline(7.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Lateral Confirm Tol (7 mm)")
    axes2[0, 1].set_ylabel("True Lateral Offset (mm)")
    axes2[0, 1].set_xlabel("Time (s)")
    axes2[0, 1].set_title("Lateral Convergence (Partitioned IBVS -> 6-DOF LQG -> CLF)")
    axes2[0, 1].legend(fontsize=7.5)
    axes2[0, 1].grid(alpha=0.3)

    axes2[1, 0].axhline(0.0, color="#111827", linestyle=":", linewidth=1.0)
    axes2[1, 0].set_ylabel("EE Pitch (solid) & Yaw (dashed) [deg]")
    axes2[1, 0].set_xlabel("Time (s)")
    axes2[1, 0].set_title("Attitude Self-Leveling to 0 deg (Even from +/-12 deg Starts)")
    axes2[1, 0].legend(fontsize=7.5)
    axes2[1, 0].grid(alpha=0.3)

    axes2[1, 1].axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Min Tension (5 N)")
    axes2[1, 1].axhline(50.0, color="#dc2626", linestyle=":", linewidth=1.0, label="Max Tension (50 N)")
    axes2[1, 1].set_ylabel("Cable Tension Envelope [N]")
    axes2[1, 1].set_xlabel("Time (s)")
    axes2[1, 1].set_title("8-Cable Prestress & LQR Tension Bounds [5, 50] N")
    axes2[1, 1].legend(fontsize=7.5)
    axes2[1, 1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(out_dir, "montecarlo_500_trajectories.png"), dpi=140)
    plt.close(fig2)


def main() -> int:
    t0 = time.time()
    specs = build_500_trial_specs()
    workers = min(10, os.cpu_count() or 4)
    print(f"Running {len(specs)} full-system GRAVITAS Monte Carlo trials across {workers} CPU workers...")

    outcomes: List[TrialOutcome] = []
    traces: Dict[str, Dict[str, List[float]]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for outcome, tr in ex.map(run_single_trial, specs, chunksize=5):
            outcomes.append(outcome)
            if tr is not None:
                traces[outcome.category] = tr

    outcomes.sort(key=lambda o: o.idx)
    elapsed = time.time() - t0

    # Save CSV
    csv_path = os.path.join(_SCRIPT_DIR, "montecarlo_500_results.csv")
    with open(csv_path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(asdict(outcomes[0]).keys()))
        w.writeheader()
        for o in outcomes:
            w.writerow(asdict(o))

    # Generate plots
    generate_plots(outcomes, traces, _SCRIPT_DIR)

    # Print full quantitative summary
    n_tot = len(outcomes)
    n_pass = sum(o.passed for o in outcomes)
    passed_list = [o for o in outcomes if o.passed]
    reasons: Dict[str, int] = {}
    for o in outcomes:
        reasons[o.reason] = reasons.get(o.reason, 0) + 1

    print("=" * 84)
    print(f"GRAVITAS 500-TRIAL FULL-SYSTEM MONTE CARLO COMPLETE ({elapsed:.1f} s)")
    print(f"OVERALL ACCURACY: {n_pass}/{n_tot} ({100.0 * n_pass / n_tot:.2f}%)")
    print(f"OUTCOME BREAKDOWN: {reasons}")
    print("-" * 84)
    for cat in sorted(set(o.category for o in outcomes)):
        sub = [o for o in outcomes if o.category == cat]
        sp = [o for o in sub if o.passed]
        gap_m = np.mean([abs(o.final_gap_mm) for o in sp]) if sp else float("nan")
        lat_m = np.mean([o.final_lat_mm for o in sp]) if sp else float("nan")
        t_m = np.mean([o.dock_time_s for o in sp]) if sp else float("nan")
        print(
            f"  {cat:25s}: {len(sp):3d}/{len(sub):3d} ({100.0*len(sp)/len(sub):6.2f}%) | "
            f"mean_t={t_m:5.2f}s | mean_gap={gap_m:.3f}mm | mean_lat={lat_m:.3f}mm"
        )
    if passed_list:
        print("-" * 84)
        print(
            f"TERMINAL ACCURACY (N={len(passed_list)} passed): "
            f"Gap mean={np.mean([abs(o.final_gap_mm) for o in passed_list]):.3f}mm "
            f"(p95={np.percentile([abs(o.final_gap_mm) for o in passed_list], 95):.3f}mm, "
            f"max={np.max([abs(o.final_gap_mm) for o in passed_list]):.3f}mm) | "
            f"Lat mean={np.mean([o.final_lat_mm for o in passed_list]):.3f}mm "
            f"(p95={np.percentile([o.final_lat_mm for o in passed_list], 95):.3f}mm, "
            f"max={np.max([o.final_lat_mm for o in passed_list]):.3f}mm)"
        )
        print(
            f"ATTITUDE & TENSIONS: "
            f"max|pitch|={np.max([abs(o.final_pitch_deg) for o in passed_list]):.2f}deg, "
            f"max|yaw|={np.max([abs(o.final_yaw_deg) for o in passed_list]):.2f}deg | "
            f"T_min={np.min([o.min_tension_n for o in outcomes]):.2f}N, "
            f"T_max={np.max([o.max_tension_n for o in outcomes]):.2f}N"
        )
    print(f"Saved CSV  -> {csv_path}")
    print(f"Saved Plot -> {os.path.join(_SCRIPT_DIR, 'montecarlo_500_summary.png')}")
    print(f"Saved Plot -> {os.path.join(_SCRIPT_DIR, 'montecarlo_500_trajectories.png')}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
