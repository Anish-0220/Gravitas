"""
run_experiment_analysis.py  --  Publication-Grade SVG Experiment & 3-Sigma Analysis Suite.

Object-oriented analysis architecture:
  - PublicationPlotStyle    : Vector SVG styling, palette, 3-sigma rolling/cumulative math,
                              and 3D CDPR anchor-frame rendering helpers.
  - FlightLogRepository     : CSV flight log loader, regularized hardware encoder FK pose
                              reconstructor, and log/video timestamp matcher.
  - FourStageMissionAnalyzer: 60 s 4-Stage 6-DOF mission benchmark simulator, 3-sigma stats,
                              and 4 publication-grade SVG plots + report.md.
  - IBVSCampaignAnalyzer    : IBVS docking trajectory slicer (start -> DOCKED), per-run SVG
                              generator, and 20-run aggregate repeatability statistics.
  - ExperimentAnalysisApp   : CLI subcommand dispatcher (`four-stage`, `attitude`,
                              `ibvs-add`, `ibvs-batch`, `ibvs-summary`).

All generated images are strictly vector SVG (.svg).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent / "01_CDPR_Core"
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.actuator_mapping import ActuatorModel
from python_host.control.kinematics import CDPRKinematics
from python_host.control.lqr_controller import LQRController, PrestressSolver
from python_host.control.simulation import CDPRPlantSimulator
from python_host.control.trajectory import FourStageMissionTrajectory


class PublicationPlotStyle:
    """Publication-grade vector SVG styling, color palette, and statistical helpers."""

    PALETTE: Dict[str, str] = {
        "navy": "#1b4965",
        "blue": "#0077b6",
        "crimson": "#c1121f",
        "emerald": "#2a9d8f",
        "amber": "#e76f51",
        "purple": "#6a4c93",
        "slate": "#495057",
        "dark": "#1d2d44",
        "grid": "#dee2e6",
        "light_fill": "#edf2f4",
        "gold": "#e9c46a",
    }

    @staticmethod
    def apply() -> None:
        plt.rcParams.update({
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "savefig.format": "svg",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.edgecolor": "#495057",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#dee2e6",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#ced4da",
            "legend.fontsize": 8.5,
            "xtick.color": "#212529",
            "ytick.color": "#212529",
        })

    @staticmethod
    def compute_cumulative_3sigma(data: np.ndarray) -> np.ndarray:
        if len(data) == 0:
            return np.array([])
        n = np.arange(1, len(data) + 1, dtype=np.float64)
        s1 = np.cumsum(data)
        s2 = np.cumsum(data ** 2)
        var = np.maximum(0.0, (s2 / n) - (s1 / n) ** 2)
        return 3.0 * np.sqrt(var)

    @staticmethod
    def compute_rolling_3sigma(data: np.ndarray, window: int = 75) -> np.ndarray:
        n_len = len(data)
        if n_len == 0:
            return np.array([])
        w_len = min(window, max(3, n_len))
        pad_l = w_len // 2
        pad_r = w_len - 1 - pad_l
        padded = np.pad(data, (pad_l, pad_r), mode="edge")
        w = np.ones(w_len, dtype=np.float64) / float(w_len)
        s1 = np.convolve(padded, w, mode="valid")
        s2 = np.convolve(padded ** 2, w, mode="valid")
        var = np.maximum(0.0, s2 - s1 ** 2)
        return 3.0 * np.sqrt(var)

    @classmethod
    def draw_cdpr_frame_3d(cls, ax: Any, kinematics: CDPRKinematics) -> None:
        A = kinematics.anchor_points * 1000.0  # mm
        top_ring = [0, 5, 4, 1, 0]
        bot_ring = [3, 7, 6, 2, 3]
        pillars = [(0, 3), (5, 7), (4, 6), (1, 2)]

        ax.plot(A[top_ring, 0], A[top_ring, 1], A[top_ring, 2], color="#adb5bd", lw=1.1, alpha=0.8)
        ax.plot(A[bot_ring, 0], A[bot_ring, 1], A[bot_ring, 2], color="#adb5bd", lw=1.1, alpha=0.8)
        for p1, p2 in pillars:
            ax.plot([A[p1, 0], A[p2, 0]], [A[p1, 1], A[p2, 1]], [A[p1, 2], A[p2, 2]], color="#adb5bd", lw=0.9, alpha=0.7)
        ax.scatter(A[:, 0], A[:, 1], A[:, 2], color=cls.PALETTE["amber"], s=22, depthshade=False, label="Anchor Pulleys (A1..A8)")

    @staticmethod
    def compute_pointing_vectors(
        ori_deg: np.ndarray,
        kinematics: CDPRKinematics,
        axis_vec: np.ndarray,
    ) -> np.ndarray:
        pts = np.zeros((len(ori_deg), 3), dtype=np.float64)
        for i in range(len(ori_deg)):
            R = kinematics.euler_to_rotation_matrix(np.deg2rad(ori_deg[i]))
            pts[i] = R @ axis_vec
        return pts


class FlightLogRepository:
    """Loads CDPR flight CSV logs, solves regularized hardware FK, and matches recordings."""

    def __init__(self, config: CDPRConfig = DEFAULT_CONFIG):
        self.config = config
        self.kinematics = CDPRKinematics(config)

    @staticmethod
    def load_csv(csv_path: Path) -> Dict[str, Any]:
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Empty CSV file: {csv_path}")

        n = len(rows)

        def col_f(name: str, default: float = 0.0) -> np.ndarray:
            out = np.empty(n, dtype=np.float64)
            for i, r in enumerate(rows):
                v = r.get(name, "")
                try:
                    out[i] = float(v) if v != "" else default
                except ValueError:
                    out[i] = default
            return out

        def col_i(name: str, default: int = 0) -> np.ndarray:
            out = np.empty(n, dtype=np.int64)
            for i, r in enumerate(rows):
                v = r.get(name, "")
                try:
                    out[i] = int(float(v)) if v != "" else default
                except ValueError:
                    out[i] = default
            return out

        def col_s(name: str) -> List[str]:
            return [str(r.get(name, "")).strip() for r in rows]

        target_mm = np.column_stack([col_f(f"M{m}_target_mm") for m in range(1, 9)])
        meas_mm = np.column_stack([col_f(f"M{m}_measured_mm") for m in range(1, 9)])
        err_mm = np.column_stack([col_f(f"M{m}_error_mm") for m in range(1, 9)])
        tens_n = np.column_stack([col_f(f"M{m}_tension_N") for m in range(1, 9)])
        ticks = np.column_stack([col_i(f"M{m}_ticks") for m in range(1, 9)])

        rx_count = col_i("rx_count")
        has_hw_encoders = bool(
            np.max(rx_count) > 0 and np.max(np.abs(ticks)) > 0 and np.max(np.abs(target_mm - meas_mm)) > 0.05
        )

        return {
            "path": csv_path,
            "n": n,
            "time_s": col_f("time_s"),
            "mode": col_s("mode"),
            "ref_pos_mm": np.column_stack([col_f("ref_x_mm"), col_f("ref_y_mm"), col_f("ref_z_mm")]),
            "ref_ori_deg": np.column_stack([col_f("ref_roll_deg"), col_f("ref_pitch_deg"), col_f("ref_yaw_deg")]),
            "sim_pos_mm": np.column_stack([col_f("sim_x_mm"), col_f("sim_y_mm"), col_f("sim_z_mm")]),
            "sim_ori_deg": np.column_stack([col_f("sim_roll_deg"), col_f("sim_pitch_deg"), col_f("sim_yaw_deg")]),
            "target_mm": target_mm,
            "meas_mm": meas_mm,
            "err_mm": err_mm,
            "tensions_n": tens_n,
            "ticks": ticks,
            "rx_count": rx_count,
            "has_hw_encoders": has_hw_encoders,
            "ibvs_state": col_s("ibvs_docking_state"),
            "ibvs_phase": col_s("ibvs_guidance_phase"),
            "ibvs_detected": col_i("ibvs_target_detected"),
            "ibvs_err_px": col_f("ibvs_tracking_error_px"),
            "ibvs_z_mm": col_f("ibvs_standoff_z_mm"),
            "ibvs_docked": col_i("ibvs_docked"),
            "ibvs_dx_mm": col_f("ibvs_dist_x_mm"),
            "ibvs_dy_mm": col_f("ibvs_dist_y_mm"),
            "ibvs_vx_mms": col_f("ibvs_vx_mms"),
            "ibvs_vy_mms": col_f("ibvs_vy_mms"),
            "ibvs_vz_mms": col_f("ibvs_vz_mms"),
            "ibvs_wx_dps": col_f("ibvs_wx_dps"),
            "ibvs_wy_dps": col_f("ibvs_wy_dps"),
            "ibvs_wz_dps": col_f("ibvs_wz_dps"),
            "ibvs_app_vx_mms": col_f("ibvs_applied_vx_mms"),
            "ibvs_app_vy_mms": col_f("ibvs_applied_vy_mms"),
            "ibvs_app_vz_mms": col_f("ibvs_applied_vz_mms"),
        }

    def reconstruct_achieved_pose(
        self,
        data: Dict[str, Any],
        idx_slice: slice,
        kinematics: Optional[CDPRKinematics] = None,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Reconstruct achieved 6-DOF pose (pos_mm, ori_deg) over idx_slice using
        elasticity-compensated hardware encoder FK (with light roll regularization)
        or the closed-loop simulated plant pose when offline.
        """
        kin = kinematics or self.kinematics
        sim_pos_mm = data["sim_pos_mm"][idx_slice].copy()
        sim_ori_deg = data["sim_ori_deg"][idx_slice].copy()
        if not data["has_hw_encoders"]:
            return sim_pos_mm, sim_ori_deg, "Achieved (Closed-Loop Plant)"

        meas_m = data["meas_mm"][idx_slice] / 1000.0
        tens_n = data["tensions_n"][idx_slice]
        k_cable = float(self.config.cable_stiffness_npm)
        n_pts = meas_m.shape[0]

        stride = max(1, n_pts // 500)
        sample_indices = list(range(0, n_pts, stride))
        if sample_indices[-1] != n_pts - 1:
            sample_indices.append(n_pts - 1)

        fk_pos = np.zeros((len(sample_indices), 3), dtype=np.float64)
        fk_ori = np.zeros((len(sample_indices), 3), dtype=np.float64)

        x_prev = np.concatenate([sim_pos_mm[0] / 1000.0, np.deg2rad(sim_ori_deg[0])])
        bounds_lo = np.array([-0.145, -0.145, -0.135, -0.60, -0.60, -0.75])
        bounds_hi = np.array([+0.145, +0.145, +0.135, +0.60, +0.60, +0.75])

        for k, i in enumerate(sample_indices):
            L_geo_obs = meas_m[i] + (tens_n[i] / k_cable)
            roll_prior = math.radians(float(sim_ori_deg[i, 0]))
            x0 = np.clip(x_prev, bounds_lo + 1e-4, bounds_hi - 1e-4)

            def residual(x: np.ndarray) -> np.ndarray:
                R = kin.euler_to_rotation_matrix(x[3:6])
                L_pred = kin.compute_geometric_lengths(x[0:3], R)
                return np.concatenate([L_pred - L_geo_obs, [0.004 * (x[3] - roll_prior)]])

            res = least_squares(residual, x0, bounds=(bounds_lo, bounds_hi), max_nfev=30, ftol=1e-6)
            x_sol = res.x
            x_prev = x_sol
            fk_pos[k] = x_sol[0:3] * 1000.0
            fk_ori[k] = np.rad2deg(x_sol[3:6])

        if stride > 1:
            full_idx = np.arange(n_pts, dtype=np.float64)
            samp_idx = np.array(sample_indices, dtype=np.float64)
            ach_pos_mm = np.column_stack([np.interp(full_idx, samp_idx, fk_pos[:, c]) for c in range(3)])
            ach_ori_deg = np.column_stack([np.interp(full_idx, samp_idx, fk_ori[:, c]) for c in range(3)])
        else:
            ach_pos_mm = fk_pos
            ach_ori_deg = fk_ori

        return ach_pos_mm, ach_ori_deg, "Achieved (Hardware Encoder FK)"

    @staticmethod
    def find_latest_file(folder: Path, patterns: Tuple[str, ...]) -> Optional[Path]:
        cands: List[Path] = []
        for pat in patterns:
            cands.extend(folder.glob(pat))
        if not cands:
            return None
        return max(cands, key=lambda p: p.stat().st_mtime)

    @staticmethod
    def match_closest_video(csv_path: Path, videos_dir: Path, max_delta_s: float = 300.0) -> Optional[Path]:
        if not videos_dir.exists():
            return None
        vids = list(videos_dir.glob("*.mp4")) + list(videos_dir.glob("*.avi"))
        if not vids:
            return None
        csv_mtime = csv_path.stat().st_mtime
        best = min(vids, key=lambda p: abs(p.stat().st_mtime - csv_mtime))
        if abs(best.stat().st_mtime - csv_mtime) <= max_delta_s:
            return best
        return None

    @staticmethod
    def next_run_number(runs_root: Path) -> int:
        existing = [
            int(p.name.split("_")[1])
            for p in runs_root.glob("run_*")
            if p.is_dir() and len(p.name.split("_")) > 1 and p.name.split("_")[1].isdigit()
        ]
        return (max(existing) + 1) if existing else 1


class FourStageMissionAnalyzer:
    """Analyzer and benchmark simulator for the 60 s 4-Stage 6-DOF CDPR Mission Profile."""

    PHASES: List[Tuple[str, float, float, str]] = [
        ("Stage 1: Lift-Off", 0.0, 5.0, "#e3f2fd"),
        ("Stage 2: 6-DOF Spiral", 5.0, 15.0, "#e8f5e9"),
        ("Stage 3: Return Center", 15.0, 20.0, "#fff8e1"),
        ("Stage 4: 3-Axis Rotation", 20.0, 60.0, "#f3e5f5"),
    ]

    def __init__(self, config: CDPRConfig = DEFAULT_CONFIG):
        self.config = config
        self.repo = FlightLogRepository(config)
        self.kinematics = self.repo.kinematics
        self.palette = PublicationPlotStyle.PALETTE

    @classmethod
    def _shade_stages(cls, ax: Any, t_max: float) -> None:
        for _, t0, t1, bg in cls.PHASES:
            if t0 >= t_max:
                continue
            ax.axvspan(t0, min(t1, t_max), color=bg, alpha=0.45, zorder=0)
            if t0 > 0.0:
                ax.axvline(t0, color="#adb5bd", ls=":", lw=0.85, zorder=1)

    def simulate_benchmark(self, out_csv: Path) -> Path:
        """Run the 60s FourStageMissionTrajectory through the closed-loop CDPR simulator."""
        kin = CDPRKinematics(self.config)
        pre = PrestressSolver(self.config)
        ctrl = LQRController(self.config, kin, pre)
        act = ActuatorModel(self.config, kin)
        sim = CDPRPlantSimulator(config=self.config, kinematics=kin, controller=ctrl, actuator_model=act)
        traj = FourStageMissionTrajectory()

        sim.reset()
        sim.state[2] = -0.100
        dt = 0.02
        n_steps = int(traj.duration / dt) + 1

        out_csv.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "time_s", "mode",
            "ref_x_mm", "ref_y_mm", "ref_z_mm", "ref_roll_deg", "ref_pitch_deg", "ref_yaw_deg",
            "sim_x_mm", "sim_y_mm", "sim_z_mm", "sim_roll_deg", "sim_pitch_deg", "sim_yaw_deg",
        ]
        for m in range(1, 9):
            headers.extend([f"M{m}_target_mm", f"M{m}_measured_mm", f"M{m}_error_mm", f"M{m}_tension_N", f"M{m}_ticks"])
        headers.extend(["rx_rate_hz", "tx_count", "rx_count", "rx_errors"])

        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(headers)
            for k in range(n_steps):
                t = k * dt
                x_ref = traj.get_reference_state(t)
                tlm = sim.step(x_ref, dt=dt)
                L_mm = tlm["cable_lengths_m"] * 1000.0
                T = tlm["tensions_n"]
                row = [
                    f"{t:.4f}", "MISSION",
                    f"{x_ref[0] * 1000:.2f}", f"{x_ref[1] * 1000:.2f}", f"{x_ref[2] * 1000:.2f}",
                    f"{math.degrees(x_ref[3]):.2f}", f"{math.degrees(x_ref[4]):.2f}", f"{math.degrees(x_ref[5]):.2f}",
                    f"{sim.position[0] * 1000:.2f}", f"{sim.position[1] * 1000:.2f}", f"{sim.position[2] * 1000:.2f}",
                    f"{math.degrees(sim.orientation[0]):.2f}", f"{math.degrees(sim.orientation[1]):.2f}", f"{math.degrees(sim.orientation[2]):.2f}",
                ]
                for i in range(8):
                    row.extend([f"{L_mm[i]:.2f}", f"{L_mm[i]:.2f}", "0.00", f"{T[i]:.2f}", "0"])
                row.extend(["50.0", str(k), "0", "0"])
                w.writerow(row)
        return out_csv

    def analyze(self, log_path: Path, out_root: Path) -> Dict[str, Any]:
        PublicationPlotStyle.apply()
        data = self.repo.load_csv(log_path)

        logs_dst_dir = out_root / "logs"
        figs_dir = out_root / "figures"
        logs_dst_dir.mkdir(parents=True, exist_ok=True)
        figs_dir.mkdir(parents=True, exist_ok=True)
        dst_csv = logs_dst_dir / log_path.name
        if log_path.resolve() != dst_csv.resolve():
            shutil.copy2(log_path, dst_csv)

        mission_idx = [i for i, m in enumerate(data["mode"]) if m == "MISSION"]
        sl = slice(mission_idx[0], mission_idx[-1] + 1) if len(mission_idx) >= 20 else slice(0, data["n"])

        t = data["time_s"][sl] - data["time_s"][sl][0]
        t_max = float(t[-1]) if len(t) > 0 else 60.0
        ref_pos = data["ref_pos_mm"][sl]
        ref_ori = data["ref_ori_deg"][sl]
        ach_pos, ach_ori, ach_label = self.repo.reconstruct_achieved_pose(data, sl, self.kinematics)
        target_L = data["target_mm"][sl]
        meas_L = data["meas_mm"][sl]
        cable_err = target_L - meas_L
        tensions = data["tensions_n"][sl]

        pos_err = ach_pos - ref_pos
        pos_err_3d = np.linalg.norm(pos_err, axis=1)
        ori_err = ach_ori - ref_ori

        stats: Dict[str, float] = {}
        for idx, name in enumerate(["X", "Y", "Z"]):
            e = pos_err[:, idx]
            stats[f"{name}_rmse_mm"] = float(np.sqrt(np.mean(e ** 2)))
            stats[f"{name}_mae_mm"] = float(np.mean(np.abs(e)))
            stats[f"{name}_max_mm"] = float(np.max(np.abs(e)))
            stats[f"{name}_3sigma_mm"] = float(3.0 * np.std(e))
        stats["Pos3D_rmse_mm"] = float(np.sqrt(np.mean(pos_err_3d ** 2)))
        stats["Pos3D_mae_mm"] = float(np.mean(pos_err_3d))
        stats["Pos3D_max_mm"] = float(np.max(pos_err_3d))
        stats["Pos3D_3sigma_mm"] = float(3.0 * np.std(pos_err_3d))

        for idx, name in enumerate(["Roll", "Pitch", "Yaw"]):
            e = ori_err[:, idx]
            stats[f"{name}_rmse_deg"] = float(np.sqrt(np.mean(e ** 2)))
            stats[f"{name}_mae_deg"] = float(np.mean(np.abs(e)))
            stats[f"{name}_max_deg"] = float(np.max(np.abs(e)))
            stats[f"{name}_3sigma_deg"] = float(3.0 * np.std(e))

        for m in range(8):
            e = cable_err[:, m]
            stats[f"M{m + 1}_rmse_mm"] = float(np.sqrt(np.mean(e ** 2)))
            stats[f"M{m + 1}_3sigma_mm"] = float(3.0 * np.std(e))
        stats["tension_min_n"] = float(np.min(tensions))
        stats["tension_max_n"] = float(np.max(tensions))

        stage_rows: List[Dict[str, Any]] = []
        for st_name, t0, t1, _ in self.PHASES:
            mask = (t >= t0) & (t <= t1)
            if not np.any(mask):
                continue
            sub_p = pos_err_3d[mask]
            sub_o = ori_err[mask]
            sub_c = cable_err[mask]
            stage_rows.append({
                "stage": st_name,
                "t_span": f"{t0:.0f}-{min(t1, t_max):.0f} s",
                "pos_rmse": float(np.sqrt(np.mean(sub_p ** 2))),
                "pos_3s": float(3.0 * np.std(sub_p)),
                "roll_3s": float(3.0 * np.std(sub_o[:, 0])),
                "pitch_3s": float(3.0 * np.std(sub_o[:, 1])),
                "yaw_3s": float(3.0 * np.std(sub_o[:, 2])),
                "cable_3s": float(np.mean([3.0 * np.std(sub_c[:, j]) for j in range(8)])),
            })

        p = self.palette

        # Figure 1: 3D Spiral & Attitude Sweep
        fig = plt.figure(figsize=(13.8, 6.4))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        PublicationPlotStyle.draw_cdpr_frame_3d(ax1, self.kinematics)
        ax1.plot(ref_pos[:, 0], ref_pos[:, 1], ref_pos[:, 2], color=p["navy"], ls="--", lw=2.2, label="Expected 4-Stage Path")
        ax1.plot(ach_pos[:, 0], ach_pos[:, 1], ach_pos[:, 2], color=p["crimson"], lw=1.9, alpha=0.92, label=ach_label)
        ax1.scatter([ref_pos[0, 0]], [ref_pos[0, 1]], [ref_pos[0, 2]], color=p["emerald"], s=60, marker="^", label="Stage 1 Start")
        ax1.scatter([0.0], [0.0], [0.0], color=p["purple"], s=55, marker="o", label="Center Origin (0,0,0)")
        ax1.set_title("3D Spatial Trajectory (Lift-Off + 6-DOF Spiral + Return)")
        ax1.set_xlabel("X (mm)", labelpad=8)
        ax1.set_ylabel("Y (mm)", labelpad=8)
        ax1.set_zlabel("Z (mm)", labelpad=8)
        ax1.view_init(elev=22, azim=42)
        ax1.legend(loc="upper left", fontsize=8)

        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        u_sph = np.linspace(0, 2 * np.pi, 36)
        v_sph = np.linspace(0, np.pi, 18)
        ax2.plot_wireframe(
            np.outer(np.cos(u_sph), np.sin(v_sph)),
            np.outer(np.sin(u_sph), np.sin(v_sph)),
            np.outer(np.ones_like(u_sph), np.cos(v_sph)),
            color="#e9ecef", lw=0.45, alpha=0.6,
        )
        ref_nx = PublicationPlotStyle.compute_pointing_vectors(ref_ori, self.kinematics, np.array([1.0, 0.0, 0.0]))
        ach_nx = PublicationPlotStyle.compute_pointing_vectors(ach_ori, self.kinematics, np.array([1.0, 0.0, 0.0]))
        ref_nz = PublicationPlotStyle.compute_pointing_vectors(ref_ori, self.kinematics, np.array([0.0, 0.0, 1.0]))
        ach_nz = PublicationPlotStyle.compute_pointing_vectors(ach_ori, self.kinematics, np.array([0.0, 0.0, 1.0]))
        ax2.plot(ref_nx[:, 0], ref_nx[:, 1], ref_nx[:, 2], color=p["navy"], ls="--", lw=2.0, label="Expected +X Port Axis")
        ax2.plot(ach_nx[:, 0], ach_nx[:, 1], ach_nx[:, 2], color=p["crimson"], lw=1.8, label="Achieved +X Port Axis")
        ax2.plot(ref_nz[:, 0], ref_nz[:, 1], ref_nz[:, 2], color=p["blue"], ls=":", lw=1.8, label="Expected +Z Zenith Axis")
        ax2.plot(ach_nz[:, 0], ach_nz[:, 1], ach_nz[:, 2], color=p["emerald"], lw=1.6, label="Achieved +Z Zenith Axis")
        ax2.set_title("3D Attitude Sweep (Stages 2 & 4: Roll, Pitch, Yaw)")
        ax2.set_xlabel("Body X Unit", labelpad=8)
        ax2.set_ylabel("Body Y Unit", labelpad=8)
        ax2.set_zlabel("Body Z Unit", labelpad=8)
        ax2.set_xlim(-1.05, 1.05)
        ax2.set_ylim(-1.05, 1.05)
        ax2.set_zlim(-1.05, 1.05)
        ax2.view_init(elev=22, azim=35)
        ax2.legend(loc="upper left", fontsize=8)
        fig.suptitle(f"4-Stage 6-DOF Mission Profile -- 3D Expected vs Achieved ({log_path.name})", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0.0, 1, 0.95])
        svg1 = figs_dir / "01_four_stage_3d_trajectory_expected_vs_achieved.svg"
        fig.savefig(svg1, format="svg")
        plt.close(fig)

        # Figure 2: 6-DOF Time-Series
        fig, axs = plt.subplots(3, 2, figsize=(13.8, 9.4), sharex=True)
        trans_spec = [
            ("X Position (mm)", 0, p["blue"], stats["X_rmse_mm"]),
            ("Y Position (mm)", 1, p["emerald"], stats["Y_rmse_mm"]),
            ("Z Position (mm)", 2, p["purple"], stats["Z_rmse_mm"]),
        ]
        rot_spec = [
            ("Roll Angle (deg)", 0, p["amber"], stats["Roll_rmse_deg"]),
            ("Pitch Angle (deg)", 1, p["crimson"], stats["Pitch_rmse_deg"]),
            ("Yaw Angle (deg)", 2, p["navy"], stats["Yaw_rmse_deg"]),
        ]
        for r_idx, (lbl, c_idx, col, rmse) in enumerate(trans_spec):
            ax = axs[r_idx, 0]
            self._shade_stages(ax, t_max)
            ax.plot(t, ref_pos[:, c_idx], color="#212529", ls="--", lw=1.5, label="Expected")
            ax.plot(t, ach_pos[:, c_idx], color=col, lw=1.8, label=ach_label)
            ax.set_ylabel(lbl)
            ax.text(0.98, 0.90, f"RMSE = {rmse:.2f} mm", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#ced4da"))
            if r_idx == 0:
                ax.legend(loc="upper left")
        for r_idx, (lbl, c_idx, col, rmse) in enumerate(rot_spec):
            ax = axs[r_idx, 1]
            self._shade_stages(ax, t_max)
            ax.plot(t, ref_ori[:, c_idx], color="#212529", ls="--", lw=1.5, label="Expected")
            ax.plot(t, ach_ori[:, c_idx], color=col, lw=1.8, label=ach_label)
            ax.set_ylabel(lbl)
            ax.text(0.98, 0.90, f"RMSE = {rmse:.2f} deg", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#ced4da"))
            if r_idx == 0:
                ax.legend(loc="upper left")
        axs[2, 0].set_xlabel("Time (s)  [S1: 0-5s Lift | S2: 5-15s Spiral | S3: 15-20s Return | S4: 20-60s Rotation]")
        axs[2, 1].set_xlabel("Time (s)  [S1: 0-5s Lift | S2: 5-15s Spiral | S3: 15-20s Return | S4: 20-60s Rotation]")
        fig.suptitle("4-Stage 6-DOF Mission Profile -- All-Axis Expected vs Achieved Tracking", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0.0, 1, 0.96])
        svg2 = figs_dir / "02_four_stage_6dof_expected_vs_achieved.svg"
        fig.savefig(svg2, format="svg")
        plt.close(fig)

        # Figure 3: 3-Sigma Error & Comparison
        fig, axs = plt.subplots(2, 2, figsize=(14.0, 9.6))
        ax = axs[0, 0]
        self._shade_stages(ax, t_max)
        ax.plot(t, pos_err_3d, color=p["blue"], lw=1.4, label="3D Position Error ||e|| (mm)")
        ax.plot(t, PublicationPlotStyle.compute_cumulative_3sigma(pos_err_3d), color=p["crimson"], ls="--", lw=1.8,
                label=f"Cumulative 3sigma (Final: {stats['Pos3D_3sigma_mm']:.2f} mm)")
        ax.fill_between(t, 0.0, PublicationPlotStyle.compute_rolling_3sigma(pos_err_3d, window=75),
                        color=p["amber"], alpha=0.22, label="Rolling 3sigma Envelope (1.5 s)")
        ax.set_title("A. 3D Position Tracking Error & 3sigma Envelope Across All 4 Stages")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Error (mm)")
        ax.legend(loc="upper right")

        ax = axs[0, 1]
        self._shade_stages(ax, t_max)
        for c_idx, (name, col) in enumerate([("Roll", p["amber"]), ("Pitch", p["crimson"]), ("Yaw", p["navy"])]):
            e = ori_err[:, c_idx]
            s3 = stats[f"{name}_3sigma_deg"]
            ax.plot(t, e, color=col, lw=1.3, label=f"{name} Error (3sigma = {s3:.2f} deg)")
            ax.axhline(+s3, color=col, ls=":", lw=0.9, alpha=0.7)
            ax.axhline(-s3, color=col, ls=":", lw=0.9, alpha=0.7)
        ax.axhline(0.0, color="#6c757d", lw=0.8)
        ax.set_title("B. Attitude Tracking Errors & +/-3sigma Statistical Bounds")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Attitude Error (deg)")
        ax.legend(loc="upper right")

        ax = axs[1, 0]
        labels_6 = ["X (mm)", "Y (mm)", "Z (mm)", "3D (mm)", "Roll (deg)", "Pitch (deg)", "Yaw (deg)"]
        rmse_vals = [
            stats["X_rmse_mm"], stats["Y_rmse_mm"], stats["Z_rmse_mm"], stats["Pos3D_rmse_mm"],
            stats["Roll_rmse_deg"], stats["Pitch_rmse_deg"], stats["Yaw_rmse_deg"],
        ]
        s3_vals = [
            stats["X_3sigma_mm"], stats["Y_3sigma_mm"], stats["Z_3sigma_mm"], stats["Pos3D_3sigma_mm"],
            stats["Roll_3sigma_deg"], stats["Pitch_3sigma_deg"], stats["Yaw_3sigma_deg"],
        ]
        max_vals = [
            stats["X_max_mm"], stats["Y_max_mm"], stats["Z_max_mm"], stats["Pos3D_max_mm"],
            stats["Roll_max_deg"], stats["Pitch_max_deg"], stats["Yaw_max_deg"],
        ]
        x_pos = np.arange(len(labels_6))
        w_bar = 0.26
        ax.bar(x_pos - w_bar, rmse_vals, width=w_bar, color=p["blue"], label="RMSE")
        ax.bar(x_pos, s3_vals, width=w_bar, color=p["crimson"], label="3sigma (99.73%)")
        ax.bar(x_pos + w_bar, max_vals, width=w_bar, color=p["gold"], label="Peak |e|")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels_6, rotation=18)
        ax.set_ylabel("Error Magnitude (mm or deg)")
        ax.set_title("C. 6-DOF Error Metric Comparison (RMSE vs 3sigma vs Peak)")
        ax.legend(loc="upper right")

        ax = axs[1, 1]
        m_labels = [f"M{m}" for m in range(1, 9)]
        m_rmse = [stats[f"M{m}_rmse_mm"] for m in range(1, 9)]
        m_3s = [stats[f"M{m}_3sigma_mm"] for m in range(1, 9)]
        xm = np.arange(8)
        ax.bar(xm - 0.18, m_rmse, width=0.35, color=p["emerald"], label="Cable RMSE (mm)")
        ax.bar(xm + 0.18, m_3s, width=0.35, color=p["purple"], label="Cable 3sigma (mm)")
        ax.set_xticks(xm)
        ax.set_xticklabels(m_labels)
        ax.set_ylabel("Cable Tracking Error (mm)")
        ax.set_title("D. 8-Cable Winch Tracking Error Comparison (M1..M8)")
        ax.legend(loc="upper right")

        fig.suptitle("4-Stage 6-DOF Mission Profile -- 3sigma Error Analysis & Comparison", fontsize=13.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0.0, 1, 0.96])
        svg3 = figs_dir / "03_four_stage_3sigma_error_comparison.svg"
        fig.savefig(svg3, format="svg")
        plt.close(fig)

        # Figure 4: 8-Cable Lengths & Tension Stability
        fig, axs = plt.subplots(2, 1, figsize=(13.8, 7.8), sharex=True)
        ax = axs[0]
        self._shade_stages(ax, t_max)
        cmap_c = plt.cm.tab10(np.linspace(0, 0.85, 8))
        for i in range(8):
            ax.plot(t, target_L[:, i], color=cmap_c[i], ls="--", lw=1.0, alpha=0.65)
            ax.plot(t, meas_L[:, i], color=cmap_c[i], lw=1.5, label=f"M{i + 1}")
        ax.set_ylabel("Cable Length (mm)")
        ax.set_title("8-Cable Lengths Across All 4 Stages: Target (dashed) vs Measured (solid)")
        ax.legend(ncol=8, loc="upper right", fontsize=8)

        ax = axs[1]
        self._shade_stages(ax, t_max)
        for i in range(8):
            ax.plot(t, tensions[:, i], color=cmap_c[i], lw=1.3, label=f"M{i + 1}")
        ax.axhline(self.config.tension_min_n, color=p["crimson"], ls="--", lw=1.3, label=f"T_min ({self.config.tension_min_n:.0f} N)")
        ax.axhline(self.config.tension_warn_n, color=p["amber"], ls="--", lw=1.3, label=f"T_warn ({self.config.tension_warn_n:.0f} N)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Cable Tension (N)")
        ax.set_title(f"Cable Tension Stability Envelope (Min = {stats['tension_min_n']:.2f} N, Max = {stats['tension_max_n']:.2f} N)")
        ax.legend(ncol=5, loc="upper right", fontsize=8)
        fig.tight_layout()
        svg4 = figs_dir / "04_four_stage_cable_lengths_and_tensions.svg"
        fig.savefig(svg4, format="svg")
        plt.close(fig)

        report_lines = [
            "# 4-Stage 6-DOF Mission Profile Experiment Report",
            "",
            f"- **Source Log**: `{dst_csv.name}`",
            f"- **Achieved Pose Source**: `{ach_label}`",
            f"- **Samples Analyzed**: `{len(t)}` (`{t_max:.2f} s`)",
            f"- **Cable Tension Range**: `{stats['tension_min_n']:.2f} N` to `{stats['tension_max_n']:.2f} N` (bounds `[{self.config.tension_min_n:.0f}, {self.config.tension_warn_n:.0f}] N`)",
            "",
            "## 6-DOF Expected vs Achieved Error Summary (with 3-Sigma Bounds)",
            "",
            "| Axis | RMSE | MAE | 3-Sigma (99.73%) | Peak |",
            "| :--- | ---: | ---: | ---: | ---: |",
            f"| X Position (mm) | {stats['X_rmse_mm']:.3f} | {stats['X_mae_mm']:.3f} | {stats['X_3sigma_mm']:.3f} | {stats['X_max_mm']:.3f} |",
            f"| Y Position (mm) | {stats['Y_rmse_mm']:.3f} | {stats['Y_mae_mm']:.3f} | {stats['Y_3sigma_mm']:.3f} | {stats['Y_max_mm']:.3f} |",
            f"| Z Position (mm) | {stats['Z_rmse_mm']:.3f} | {stats['Z_mae_mm']:.3f} | {stats['Z_3sigma_mm']:.3f} | {stats['Z_max_mm']:.3f} |",
            f"| 3D Euclidean (mm) | {stats['Pos3D_rmse_mm']:.3f} | {stats['Pos3D_mae_mm']:.3f} | {stats['Pos3D_3sigma_mm']:.3f} | {stats['Pos3D_max_mm']:.3f} |",
            f"| Roll (deg) | {stats['Roll_rmse_deg']:.3f} | {stats['Roll_mae_deg']:.3f} | {stats['Roll_3sigma_deg']:.3f} | {stats['Roll_max_deg']:.3f} |",
            f"| Pitch (deg) | {stats['Pitch_rmse_deg']:.3f} | {stats['Pitch_mae_deg']:.3f} | {stats['Pitch_3sigma_deg']:.3f} | {stats['Pitch_max_deg']:.3f} |",
            f"| Yaw (deg) | {stats['Yaw_rmse_deg']:.3f} | {stats['Yaw_mae_deg']:.3f} | {stats['Yaw_3sigma_deg']:.3f} | {stats['Yaw_max_deg']:.3f} |",
            "",
            "## Stage-by-Stage 3-Sigma Error Breakdown",
            "",
            "| Stage | Window | 3D Pos RMSE (mm) | 3D Pos 3-Sigma (mm) | Roll 3-Sigma (deg) | Pitch 3-Sigma (deg) | Yaw 3-Sigma (deg) | Cable Avg 3-Sigma (mm) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for sr in stage_rows:
            report_lines.append(
                f"| {sr['stage']} | {sr['t_span']} | {sr['pos_rmse']:.3f} | {sr['pos_3s']:.3f} | "
                f"{sr['roll_3s']:.3f} | {sr['pitch_3s']:.3f} | {sr['yaw_3s']:.3f} | {sr['cable_3s']:.3f} |"
            )
        report_lines.extend([
            "",
            "## Generated SVG Figures",
            "",
            f"- `figures/{svg1.name}`",
            f"- `figures/{svg2.name}`",
            f"- `figures/{svg3.name}`",
            f"- `figures/{svg4.name}`",
            "",
        ])
        (out_root / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
        return stats


class IBVSCampaignAnalyzer:
    """Archives, slices, plots, and aggregates multi-run IBVS autonomous docking trials."""

    def __init__(self, config: CDPRConfig = DEFAULT_CONFIG):
        self.config = config
        self.repo = FlightLogRepository(config)
        self.kinematics = self.repo.kinematics
        self.palette = PublicationPlotStyle.PALETTE

    def slice_till_docked(self, data: Dict[str, Any]) -> Tuple[slice, bool]:
        """
        Extract index range from first IBVS TRACKING sample up to the first DOCKED
        confirmation sample (inclusive), using config standoff target and tolerance.
        """
        states = data["ibvs_state"]
        modes = data["mode"]
        docked_flags = data["ibvs_docked"]
        track_indices = [
            i for i, (m, s) in enumerate(zip(modes, states))
            if m == "IBVS_DOCKING" and s in ("TRACKING", "DOCKED")
        ]
        if not track_indices:
            track_indices = [
                i for i, (m, s) in enumerate(zip(modes, states))
                if m == "IBVS_DOCKING" and s not in ("", "IDLE")
            ]
        if not track_indices:
            raise ValueError(f"No IBVS_DOCKING rows found in {data['path'].name}")

        start_i = track_indices[0]
        last_i = track_indices[-1]
        docked_indices = [
            i for i in range(start_i, last_i + 1)
            if states[i] == "DOCKED" or int(docked_flags[i]) == 1
        ]
        if docked_indices:
            return slice(start_i, docked_indices[0] + 1), True

        z_target_mm = float(self.config.docked_standoff_distance_m) * 1000.0
        z_tol_mm = float(self.config.docked_standoff_tolerance_m) * 1000.0
        lat_tol_mm = float(self.config.docked_lateral_tolerance_m) * 1000.0
        z_end = float(data["ibvs_z_mm"][last_i])
        lat_end = float(math.hypot(data["ibvs_dx_mm"][last_i], data["ibvs_dy_mm"][last_i]))
        reached_mate = (abs(z_end - z_target_mm) <= z_tol_mm) and (lat_end <= lat_tol_mm)
        return slice(start_i, last_i + 1), bool(reached_mate)

    def analyze_single_run(
        self,
        run_id: int,
        csv_path: Path,
        video_path: Optional[Path],
        runs_root: Path,
    ) -> Dict[str, Any]:
        PublicationPlotStyle.apply()
        data = self.repo.load_csv(csv_path)
        sl, reached_docked = self.slice_till_docked(data)

        run_dir = runs_root / f"run_{run_id:02d}"
        figs_dir = run_dir / "figures"
        figs_dir.mkdir(parents=True, exist_ok=True)

        dst_csv = run_dir / "flight_log.csv"
        if csv_path.resolve() != dst_csv.resolve():
            shutil.copy2(csv_path, dst_csv)

        saved_video_name = ""
        if video_path is not None and video_path.exists():
            dst_vid = run_dir / f"video{video_path.suffix}"
            if video_path.resolve() != dst_vid.resolve():
                shutil.copy2(video_path, dst_vid)
            saved_video_name = dst_vid.name

        t = data["time_s"][sl] - data["time_s"][sl][0]
        ref_pos = data["ref_pos_mm"][sl]
        ref_ori = data["ref_ori_deg"][sl]
        ach_pos, ach_ori, ach_label = self.repo.reconstruct_achieved_pose(data, sl, self.kinematics)

        dx = data["ibvs_dx_mm"][sl]
        dy = data["ibvs_dy_mm"][sl]
        dz = data["ibvs_z_mm"][sl]
        lat = np.hypot(dx, dy)
        err_px = data["ibvs_err_px"][sl]
        av_x = data["ibvs_app_vx_mms"][sl]
        av_y = data["ibvs_app_vy_mms"][sl]
        av_z = data["ibvs_app_vz_mms"][sl]
        cable_err = data["target_mm"][sl] - data["meas_mm"][sl]

        pos_err = ach_pos - ref_pos
        pos_err_3d = np.linalg.norm(pos_err, axis=1)
        ori_err = ach_ori - ref_ori

        meta = {
            "run_id": run_id,
            "source_csv": csv_path.name,
            "video_file": saved_video_name,
            "reached_docked": bool(reached_docked),
            "dock_time_s": float(t[-1]) if len(t) > 0 else 0.0,
            "num_samples": int(len(t)),
            "start_ref_xyz_mm": [float(v) for v in ref_pos[0]],
            "end_ref_xyz_mm": [float(v) for v in ref_pos[-1]],
            "start_standoff_z_mm": float(dz[0]),
            "final_standoff_z_mm": float(dz[-1]),
            "start_lateral_mm": float(lat[0]),
            "final_lateral_mm": float(lat[-1]),
            "final_dx_mm": float(dx[-1]),
            "final_dy_mm": float(dy[-1]),
            "final_err_px": float(err_px[-1]),
            "pos_3d_rmse_mm": float(np.sqrt(np.mean(pos_err_3d ** 2))),
            "pos_3d_3sigma_mm": float(3.0 * np.std(pos_err_3d)),
            "pitch_3sigma_deg": float(3.0 * np.std(ori_err[:, 1])),
            "yaw_3sigma_deg": float(3.0 * np.std(ori_err[:, 2])),
            "cable_avg_3sigma_mm": float(np.mean([3.0 * np.std(cable_err[:, j]) for j in range(8)])),
            "achieved_source": ach_label,
        }
        (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        p = self.palette
        z_tgt = float(self.config.docked_standoff_distance_m) * 1000.0
        z_tol = float(self.config.docked_standoff_tolerance_m) * 1000.0
        z_petal = float(self.config.petal_engagement_distance_m) * 1000.0
        lat_tol = float(self.config.docked_lateral_tolerance_m) * 1000.0

        # SVG 1: 3D Trajectory Till Docked
        fig = plt.figure(figsize=(13.5, 6.2))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        PublicationPlotStyle.draw_cdpr_frame_3d(ax1, self.kinematics)
        ax1.plot(ref_pos[:, 0], ref_pos[:, 1], ref_pos[:, 2], color=p["navy"], ls="--", lw=2.0, label="Expected IBVS Reference")
        ax1.plot(ach_pos[:, 0], ach_pos[:, 1], ach_pos[:, 2], color=p["crimson"], lw=2.1, label=ach_label)
        ax1.scatter([ach_pos[0, 0]], [ach_pos[0, 1]], [ach_pos[0, 2]], color=p["amber"], s=65, marker="^", label="IBVS Start")
        petal_idx = np.where(dz <= z_petal)[0]
        if len(petal_idx) > 0:
            pi = int(petal_idx[0])
            ax1.scatter([ach_pos[pi, 0]], [ach_pos[pi, 1]], [ach_pos[pi, 2]], color=p["blue"], s=55, marker="D",
                        label=f"Petal Entry ({z_petal:.0f} mm)")
        end_lbl = "DOCKED" if reached_docked else "End"
        ax1.scatter([ach_pos[-1, 0]], [ach_pos[-1, 1]], [ach_pos[-1, 2]], color=p["emerald"], s=85, marker="*", label=end_lbl)
        ax1.set_title(f"Run {run_id:02d} -- 3D CDPR Trajectory (Till {end_lbl})")
        ax1.set_xlabel("X (mm)", labelpad=8)
        ax1.set_ylabel("Y (mm)", labelpad=8)
        ax1.set_zlabel("Z (mm)", labelpad=8)
        ax1.view_init(elev=22, azim=40)
        ax1.legend(loc="upper left", fontsize=8)

        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        ax2.plot(dz, dx, dy, color=p["blue"], lw=2.2, label="Camera-to-ArUco Path")
        ax2.scatter([dz[0]], [dx[0]], [dy[0]], color=p["amber"], s=65, marker="^", label=f"Start (Z={dz[0]:.1f} mm)")
        ax2.scatter([dz[-1]], [dx[-1]], [dy[-1]], color=p["emerald"], s=90, marker="*",
                    label=f"{end_lbl} (Z={dz[-1]:.1f} mm, lat={lat[-1]:.1f} mm)")
        theta_c = np.linspace(0, 2 * np.pi, 40)
        for z_ring, col_r, lbl_r in [
            (z_petal, p["amber"], f"Petal Engagement ({z_petal:.0f} mm)"),
            (z_tgt, p["emerald"], f"Hard Mate Plane ({z_tgt:.0f} mm)"),
        ]:
            ax2.plot(np.full_like(theta_c, z_ring), lat_tol * np.cos(theta_c), lat_tol * np.sin(theta_c),
                     color=col_r, ls="--", lw=1.4, label=lbl_r)
        ax2.set_title(f"Run {run_id:02d} -- Optical Approach Funnel (Target Frame)")
        ax2.set_xlabel("Standoff Z (mm)", labelpad=8)
        ax2.set_ylabel("Camera dx (mm)", labelpad=8)
        ax2.set_zlabel("Camera dy (mm)", labelpad=8)
        ax2.invert_xaxis()
        ax2.view_init(elev=20, azim=38)
        ax2.legend(loc="upper left", fontsize=8)

        status_tag = "DOCKED" if reached_docked else "INCOMPLETE"
        fig.suptitle(
            f"IBVS Run {run_id:02d} [{status_tag}] -- Time: {meta['dock_time_s']:.2f} s | "
            f"Final Z: {meta['final_standoff_z_mm']:.1f} mm | Final Lat: {meta['final_lateral_mm']:.2f} mm",
            fontsize=12.5, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0.0, 1, 0.94])
        fig.savefig(figs_dir / f"run_{run_id:02d}_3d_ibvs_trajectory_till_docked.svg", format="svg")
        plt.close(fig)

        # SVG 2: Convergence Signals
        fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.8), sharex=True)
        ax = axs[0, 0]
        ax.plot(t, dz, color=p["navy"], lw=2.0, label="Standoff Z (mm)")
        ax.axhline(z_petal, color=p["amber"], ls="--", lw=1.2, label=f"Petal Contact ({z_petal:.0f} mm)")
        ax.axhline(z_tgt, color=p["emerald"], ls="--", lw=1.3, label=f"Hard Mate Target ({z_tgt:.0f} mm)")
        ax.axhspan(z_tgt - z_tol, z_tgt + z_tol, color=p["emerald"], alpha=0.12,
                   label=f"Mate Window ({z_tgt:.0f} +/- {z_tol:.1f} mm)")
        ax.set_ylabel("Standoff Z (mm)")
        ax.set_title("A. Axial Standoff Convergence")
        ax.legend(loc="upper right", fontsize=8)

        ax = axs[0, 1]
        ax.plot(t, dx, color=p["blue"], lw=1.4, label="dx (mm)")
        ax.plot(t, dy, color=p["purple"], lw=1.4, label="dy (mm)")
        ax.plot(t, lat, color=p["crimson"], lw=2.0, label="Radial Lateral Error (mm)")
        ax.axhline(lat_tol, color=p["emerald"], ls="--", lw=1.3, label=f"Dock Tolerance ({lat_tol:.1f} mm)")
        ax.set_ylabel("Lateral Offset (mm)")
        ax.set_title("B. Lateral Centering Convergence")
        ax.legend(loc="upper right", fontsize=8)

        ax = axs[1, 0]
        ax.plot(t, ref_ori[:, 1], color=p["crimson"], ls="--", lw=1.3, label="Expected Pitch (deg)")
        ax.plot(t, ach_ori[:, 1], color=p["crimson"], lw=1.8, label="Achieved Pitch (deg)")
        ax.plot(t, ref_ori[:, 2], color=p["navy"], ls="--", lw=1.3, label="Expected Yaw (deg)")
        ax.plot(t, ach_ori[:, 2], color=p["navy"], lw=1.8, label="Achieved Yaw (deg)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Attitude (deg)")
        ax.set_title("C. Pitch & Yaw Alignment")
        ax.legend(loc="upper right", fontsize=8)

        ax = axs[1, 1]
        ax.plot(t, av_x, color=p["emerald"], lw=1.6, label="Applied Vx (mm/s)")
        ax.plot(t, av_y, color=p["blue"], lw=1.4, label="Applied Vy (mm/s)")
        ax.plot(t, av_z, color=p["crimson"], lw=1.4, label="Applied Vz (mm/s)")
        ax.axhline(0.0, color="#6c757d", lw=0.7)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Body Velocity (mm/s)")
        ax.set_title("D. Applied 3D IBVS Velocity Profile")
        ax.legend(loc="upper right", fontsize=8)

        fig.suptitle(f"IBVS Run {run_id:02d} -- Closed-Loop Convergence Till {end_lbl}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0.0, 1, 0.95])
        fig.savefig(figs_dir / f"run_{run_id:02d}_ibvs_convergence_till_docked.svg", format="svg")
        plt.close(fig)

        # SVG 3: Per-Run 3-Sigma Tracking Error
        fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2))
        ax = axs[0]
        ax.plot(t, pos_err_3d, color=p["blue"], lw=1.5, label="3D Pose Tracking Error (mm)")
        ax.plot(t, PublicationPlotStyle.compute_cumulative_3sigma(pos_err_3d), color=p["crimson"], ls="--", lw=1.8,
                label=f"Cumulative 3sigma ({meta['pos_3d_3sigma_mm']:.2f} mm)")
        ax.fill_between(t, 0.0, PublicationPlotStyle.compute_rolling_3sigma(pos_err_3d, window=50),
                        color=p["amber"], alpha=0.22, label="Rolling 3sigma Envelope")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("3D Error (mm)")
        ax.set_title("A. 3D Trajectory Tracking Error & 3sigma Bound")
        ax.legend(loc="upper right")

        ax = axs[1]
        m_rmse = [float(np.sqrt(np.mean(cable_err[:, j] ** 2))) for j in range(8)]
        m_3s = [float(3.0 * np.std(cable_err[:, j])) for j in range(8)]
        xm = np.arange(8)
        ax.bar(xm - 0.18, m_rmse, width=0.35, color=p["emerald"], label="Cable RMSE (mm)")
        ax.bar(xm + 0.18, m_3s, width=0.35, color=p["purple"], label="Cable 3sigma (mm)")
        ax.set_xticks(xm)
        ax.set_xticklabels([f"M{m}" for m in range(1, 9)])
        ax.set_ylabel("Error (mm)")
        ax.set_title("B. 8-Cable Tracking Error (RMSE vs 3sigma)")
        ax.legend(loc="upper right")

        fig.suptitle(f"IBVS Run {run_id:02d} -- 3sigma Tracking Error Comparison", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0.0, 1, 0.94])
        fig.savefig(figs_dir / f"run_{run_id:02d}_3sigma_error_comparison.svg", format="svg")
        plt.close(fig)

        return meta

    def regenerate_summary(self, ibvs_root: Path) -> None:
        """Aggregate all archived run_XX folders into summary_metrics.csv, report.md, and SVG charts."""
        PublicationPlotStyle.apply()
        runs_root = ibvs_root / "runs"
        figs_dir = ibvs_root / "figures"
        figs_dir.mkdir(parents=True, exist_ok=True)

        run_dirs = sorted(p_dir for p_dir in runs_root.glob("run_*") if (p_dir / "metadata.json").exists())
        if not run_dirs:
            print("[IBVS Summary] No archived runs found yet in experiments/ibvs_30_runs/runs/.")
            return

        metas: List[Dict[str, Any]] = []
        trajectories: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = []
        for rd in run_dirs:
            meta = json.loads((rd / "metadata.json").read_text(encoding="utf-8"))
            metas.append(meta)
            csv_p = rd / "flight_log.csv"
            if csv_p.exists():
                d = self.repo.load_csv(csv_p)
                sl, ok = self.slice_till_docked(d)
                ach_pos, _, _ = self.repo.reconstruct_achieved_pose(d, sl, self.kinematics)
                trajectories.append((meta["run_id"], ach_pos, d["ibvs_z_mm"][sl], d["ibvs_dx_mm"][sl], d["ibvs_dy_mm"][sl], ok))

        csv_cols = [
            "run_id", "source_csv", "video_file", "reached_docked", "dock_time_s",
            "start_standoff_z_mm", "final_standoff_z_mm", "start_lateral_mm", "final_lateral_mm",
            "final_dx_mm", "final_dy_mm", "final_err_px", "pos_3d_rmse_mm", "pos_3d_3sigma_mm",
            "pitch_3sigma_deg", "yaw_3sigma_deg", "cable_avg_3sigma_mm",
        ]
        with open(ibvs_root / "summary_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_cols)
            w.writeheader()
            for m in metas:
                w.writerow({k: m.get(k, "") for k in csv_cols})

        p = self.palette
        z_tgt = float(self.config.docked_standoff_distance_m) * 1000.0
        z_tol = float(self.config.docked_standoff_tolerance_m) * 1000.0
        z_petal = float(self.config.petal_engagement_distance_m) * 1000.0
        lat_tol = float(self.config.docked_lateral_tolerance_m) * 1000.0

        # Aggregate SVG 1: All Runs 3D Trajectories
        fig = plt.figure(figsize=(13.8, 6.4))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        PublicationPlotStyle.draw_cdpr_frame_3d(ax1, self.kinematics)
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        cmap_r = plt.cm.viridis(np.linspace(0.05, 0.95, max(2, len(trajectories))))

        for k, (rid, ach_p, dz, dx, dy, ok) in enumerate(trajectories):
            col = cmap_r[k]
            lbl = f"Run {rid:02d}" if len(trajectories) <= 10 else None
            ax1.plot(ach_p[:, 0], ach_p[:, 1], ach_p[:, 2], color=col, lw=1.4, alpha=0.85, label=lbl)
            ax1.scatter([ach_p[0, 0]], [ach_p[0, 1]], [ach_p[0, 2]], color=col, s=22, marker="^")
            ax1.scatter([ach_p[-1, 0]], [ach_p[-1, 1]], [ach_p[-1, 2]], color=p["emerald"] if ok else p["crimson"], s=35, marker="*")
            ax2.plot(dz, dx, dy, color=col, lw=1.4, alpha=0.85)
            ax2.scatter([dz[-1]], [dx[-1]], [dy[-1]], color=p["emerald"] if ok else p["crimson"], s=35, marker="*")

        theta_c = np.linspace(0, 2 * np.pi, 40)
        ax2.plot(np.full_like(theta_c, z_petal), lat_tol * np.cos(theta_c), lat_tol * np.sin(theta_c),
                 color=p["amber"], ls="--", lw=1.4, label=f"Petal Entry ({z_petal:.0f} mm)")
        ax2.plot(np.full_like(theta_c, z_tgt), lat_tol * np.cos(theta_c), lat_tol * np.sin(theta_c),
                 color=p["emerald"], ls="--", lw=1.5, label=f"Hard Mate ({z_tgt:.0f} mm, r={lat_tol:.0f} mm)")
        ax1.set_title(f"3D CDPR Docking Trajectories ({len(trajectories)} Runs Overlaid)")
        ax1.set_xlabel("X (mm)", labelpad=8)
        ax1.set_ylabel("Y (mm)", labelpad=8)
        ax1.set_zlabel("Z (mm)", labelpad=8)
        ax1.view_init(elev=22, azim=42)
        if len(trajectories) <= 10:
            ax1.legend(loc="upper left", fontsize=7.5)

        ax2.set_title(f"Optical Approach Funnel Convergence ({len(trajectories)} Runs)")
        ax2.set_xlabel("Standoff Z (mm)", labelpad=8)
        ax2.set_ylabel("Camera dx (mm)", labelpad=8)
        ax2.set_zlabel("Camera dy (mm)", labelpad=8)
        ax2.invert_xaxis()
        ax2.view_init(elev=20, azim=38)
        ax2.legend(loc="upper left", fontsize=8)

        n_ok = sum(1 for m in metas if m["reached_docked"])
        fig.suptitle(f"IBVS Campaign -- 3D Docking Trajectories Till Docked ({n_ok}/{len(metas)} Docked)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0.0, 1, 0.94])
        fig.savefig(figs_dir / "ibvs_all_runs_3d_trajectories_till_docked.svg", format="svg")
        plt.close(fig)

        # Aggregate SVG 2: Statistical Summary
        rids = np.array([m["run_id"] for m in metas])
        fin_z = np.array([m["final_standoff_z_mm"] for m in metas])
        fin_lat = np.array([m["final_lateral_mm"] for m in metas])
        d_time = np.array([m["dock_time_s"] for m in metas])
        p3s = np.array([m["pos_3d_3sigma_mm"] for m in metas])
        c3s = np.array([m["cable_avg_3sigma_mm"] for m in metas])

        fig, axs = plt.subplots(2, 2, figsize=(14.0, 9.2))
        ax = axs[0, 0]
        mu_z, s3_z = float(np.mean(fin_z)), float(3.0 * np.std(fin_z))
        ax.plot(rids, fin_z, "o-", color=p["navy"], lw=1.6, ms=5, label="Final Standoff Z (mm)")
        ax.axhline(mu_z, color=p["blue"], ls="-", lw=1.3, label=f"Mean = {mu_z:.2f} mm")
        ax.axhspan(mu_z - s3_z, mu_z + s3_z, color=p["blue"], alpha=0.16, label=f"Mean +/- 3sigma (+/-{s3_z:.2f} mm)")
        ax.axhline(z_tgt, color=p["emerald"], ls="--", lw=1.2, label=f"Hard Mate Target ({z_tgt:.0f} mm)")
        ax.set_xlabel("Run Number")
        ax.set_ylabel("Final Standoff Z (mm)")
        ax.set_title("A. Final Standoff Repeatability (Mean +/- 3sigma)")
        ax.legend(loc="best", fontsize=8)

        ax = axs[0, 1]
        mu_l, s3_l = float(np.mean(fin_lat)), float(3.0 * np.std(fin_lat))
        ax.bar(rids, fin_lat, color=p["emerald"], alpha=0.82, label="Final Lateral Error (mm)")
        ax.axhline(mu_l, color=p["navy"], lw=1.3, label=f"Mean = {mu_l:.2f} mm")
        ax.axhline(mu_l + s3_l, color=p["crimson"], ls="--", lw=1.3, label=f"Mean + 3sigma = {mu_l + s3_l:.2f} mm")
        ax.axhline(lat_tol, color=p["amber"], ls=":", lw=1.4, label=f"Tolerance Limit ({lat_tol:.1f} mm)")
        ax.set_xlabel("Run Number")
        ax.set_ylabel("Final Lateral Error (mm)")
        ax.set_title("B. Terminal Lateral Alignment Error Across Runs")
        ax.legend(loc="upper right", fontsize=8)

        ax = axs[1, 0]
        mu_t, s3_t = float(np.mean(d_time)), float(3.0 * np.std(d_time))
        ax.bar(rids, d_time, color=p["blue"], alpha=0.82, label="Time to Dock (s)")
        ax.axhline(mu_t, color=p["navy"], lw=1.3, label=f"Mean = {mu_t:.2f} s")
        ax.axhspan(max(0.0, mu_t - s3_t), mu_t + s3_t, color=p["gold"], alpha=0.22, label=f"+/-3sigma (+/-{s3_t:.2f} s)")
        ax.set_xlabel("Run Number")
        ax.set_ylabel("Time to Dock (s)")
        ax.set_title("C. Docking Convergence Duration Across Runs")
        ax.legend(loc="upper right", fontsize=8)

        ax = axs[1, 1]
        w = 0.36
        ax.bar(rids - w / 2, p3s, width=w, color=p["crimson"], label="3D Pose Tracking 3sigma (mm)")
        ax.bar(rids + w / 2, c3s, width=w, color=p["purple"], label="Avg 8-Cable Tracking 3sigma (mm)")
        ax.set_xlabel("Run Number")
        ax.set_ylabel("3sigma Error (mm)")
        ax.set_title("D. Per-Run 3sigma Tracking Error Comparison")
        ax.legend(loc="upper right", fontsize=8)

        fig.suptitle(f"IBVS Campaign Statistical Summary ({n_ok}/{len(metas)} Docked Successfully)", fontsize=13.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0.0, 1, 0.95])
        fig.savefig(figs_dir / "ibvs_all_runs_3sigma_summary.svg", format="svg")
        plt.close(fig)

        lines = [
            "# IBVS Docking 20-Run Experiment Campaign Report",
            "",
            f"- **Completed Runs**: `{len(metas)}` (`{n_ok}/{len(metas)}` docked, `{100.0 * n_ok / len(metas):.1f}%` success rate)",
            f"- **Final Standoff Z**: Mean = `{mu_z:.2f} mm`, 3-Sigma = `{s3_z:.2f} mm` (target `{z_tgt:.0f} +/- {z_tol:.1f} mm`)",
            f"- **Final Lateral Error**: Mean = `{mu_l:.2f} mm`, 3-Sigma = `{s3_l:.2f} mm` (threshold `<= {lat_tol:.1f} mm`)",
            f"- **Docking Duration**: Mean = `{mu_t:.2f} s`, 3-Sigma = `{s3_t:.2f} s`",
            f"- **Mean 3D Pose Tracking 3-Sigma**: `{float(np.mean(p3s)):.2f} mm`",
            "",
            "## Per-Run Summary Table",
            "",
            "| Run | Status | Time (s) | Final Z (mm) | Final Lat (mm) | Pose 3D 3-Sigma (mm) | Cable 3-Sigma (mm) | Video |",
            "| :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for m in metas:
            st = "DOCKED" if m["reached_docked"] else "INCOMPLETE"
            lines.append(
                f"| {m['run_id']:02d} | {st} | {m['dock_time_s']:.2f} | {m['final_standoff_z_mm']:.1f} | "
                f"{m['final_lateral_mm']:.2f} | {m['pos_3d_3sigma_mm']:.2f} | {m['cable_avg_3sigma_mm']:.2f} | "
                f"`{m['video_file'] or '--'}` |"
            )
        lines.append("")
        (ibvs_root / "report.md").write_text("\n".join(lines), encoding="utf-8")


class ExperimentAnalysisApp:
    """CLI application dispatching four-stage and IBVS experiment analysis commands."""

    def __init__(self, workspace_root: Path = WORKSPACE_ROOT, config: CDPRConfig = DEFAULT_CONFIG):
        self.workspace_root = workspace_root
        self.config = config
        self.exp_root = workspace_root / "experiments"
        self.logs_dir = workspace_root / "logs"
        self.vids_dir = workspace_root / "videos_run"
        self.repo = FlightLogRepository(config)
        self.four_stage = FourStageMissionAnalyzer(config)
        self.ibvs = IBVSCampaignAnalyzer(config)

    @staticmethod
    def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="CDPR & IBVS Experimentation & SVG Plotting Suite")
        sub = parser.add_subparsers(dest="cmd", required=True)

        p_fs = sub.add_parser("four-stage", aliases=["attitude"], help="Analyze 4-Stage 6-DOF Mission Profile (60s) and generate SVG plots")
        p_fs.add_argument("--log", type=str, default="", help="Path to flight CSV (default: latest in logs/)")
        p_fs.add_argument("--simulate", action="store_true", help="Run 60s closed-loop FourStageMissionTrajectory benchmark")

        p_add = sub.add_parser("ibvs-add", help="Archive latest IBVS run CSV + video, plot trajectory till docked (SVG), and update summary")
        p_add.add_argument("--run", type=int, default=0, help="Explicit run number (1..20); default auto-increments")
        p_add.add_argument("--log", type=str, default="", help="Path to flight CSV (default: latest in logs/)")
        p_add.add_argument("--video", type=str, default="", help="Path to video file (default: closest timestamp in videos_run/)")

        p_batch = sub.add_parser("ibvs-batch", help="Batch-archive all IBVS logs in logs/ into run_01..run_20 and plot all SVGs")
        p_batch.add_argument("--limit", type=int, default=20, help="Maximum number of runs to import (default: 20)")

        sub.add_parser("ibvs-summary", help="Regenerate aggregate SVGs and report.md from existing archived IBVS runs")
        return parser

    def run(self, argv: Optional[Sequence[str]] = None) -> None:
        args = self.build_arg_parser().parse_args(argv)

        if args.cmd in ("four-stage", "attitude"):
            fs_root = self.exp_root / "four_stage_mission_test"
            if args.simulate:
                sim_csv = fs_root / "logs" / "four_stage_benchmark_sim.csv"
                self.four_stage.simulate_benchmark(sim_csv)
                log_path = sim_csv
            elif args.log:
                log_path = Path(args.log)
            else:
                found = self.repo.find_latest_file(self.logs_dir, ("flight_*.csv",))
                if found is None:
                    raise SystemExit("No flight_*.csv found in logs/. Run the 4-Stage Mission Profile (60s) on the host first (or pass --simulate).")
                log_path = found
            stats = self.four_stage.analyze(log_path, fs_root)
            print(f"[4-Stage Mission Test] Done -> {fs_root / 'figures'} (4 SVG files generated)")
            print(f"  3D Pos RMSE = {stats['Pos3D_rmse_mm']:.2f} mm | 3-Sigma = {stats['Pos3D_3sigma_mm']:.2f} mm")
            print(f"  Roll   RMSE = {stats['Roll_rmse_deg']:.2f} deg | 3-Sigma = {stats['Roll_3sigma_deg']:.2f} deg")
            print(f"  Pitch  RMSE = {stats['Pitch_rmse_deg']:.2f} deg | 3-Sigma = {stats['Pitch_3sigma_deg']:.2f} deg")
            print(f"  Yaw    RMSE = {stats['Yaw_rmse_deg']:.2f} deg | 3-Sigma = {stats['Yaw_3sigma_deg']:.2f} deg")

        elif args.cmd == "ibvs-add":
            ibvs_root = self.exp_root / "ibvs_20_runs"
            runs_root = ibvs_root / "runs"
            runs_root.mkdir(parents=True, exist_ok=True)
            run_id = args.run if args.run > 0 else self.repo.next_run_number(runs_root)
            log_path = Path(args.log) if args.log else self.repo.find_latest_file(self.logs_dir, ("flight_*.csv",))
            if log_path is None or not log_path.exists():
                raise SystemExit("No flight_*.csv found in logs/. Complete an IBVS docking run first.")
            vid_path = Path(args.video) if args.video else self.repo.match_closest_video(log_path, self.vids_dir)
            meta = self.ibvs.analyze_single_run(run_id, log_path, vid_path, runs_root)
            self.ibvs.regenerate_summary(ibvs_root)
            print(f"[IBVS Run {run_id:02d}] Archived & plotted -> {runs_root / f'run_{run_id:02d}'}")
            print(
                f"  Docked={meta['reached_docked']} | Time={meta['dock_time_s']:.2f} s | "
                f"Final Z={meta['final_standoff_z_mm']:.1f} mm | Final Lat={meta['final_lateral_mm']:.2f} mm | "
                f"Video={meta['video_file'] or 'None'}"
            )

        elif args.cmd == "ibvs-batch":
            ibvs_root = self.exp_root / "ibvs_20_runs"
            runs_root = ibvs_root / "runs"
            runs_root.mkdir(parents=True, exist_ok=True)
            all_csvs = sorted(self.logs_dir.glob("flight_*.csv"), key=lambda p_item: p_item.stat().st_mtime)
            imported = 0
            for csv_p in all_csvs:
                if imported >= args.limit:
                    break
                try:
                    d = self.repo.load_csv(csv_p)
                    self.ibvs.slice_till_docked(d)
                except Exception:
                    continue
                rid = self.repo.next_run_number(runs_root)
                vid_p = self.repo.match_closest_video(csv_p, self.vids_dir)
                meta = self.ibvs.analyze_single_run(rid, csv_p, vid_p, runs_root)
                imported += 1
                print(
                    f"  Imported Run {rid:02d} ({csv_p.name}) -> Docked={meta['reached_docked']}, "
                    f"Z={meta['final_standoff_z_mm']:.1f} mm, Lat={meta['final_lateral_mm']:.2f} mm"
                )
            self.ibvs.regenerate_summary(ibvs_root)
            print(f"[IBVS Batch] Imported {imported} run(s) -> {ibvs_root}")

        elif args.cmd == "ibvs-summary":
            ibvs_root = self.exp_root / "ibvs_20_runs"
            self.ibvs.regenerate_summary(ibvs_root)
            print(f"[IBVS Summary] Regenerated aggregate SVGs and report -> {ibvs_root}")


# ─────────────────────────────────────────────────────────────────────────────
#  Backward-Compatible Module-Level Aliases
# ─────────────────────────────────────────────────────────────────────────────
PALETTE = PublicationPlotStyle.PALETTE
FOUR_STAGE_PHASES = FourStageMissionAnalyzer.PHASES
apply_svg_publication_style = PublicationPlotStyle.apply
compute_cumulative_3sigma = PublicationPlotStyle.compute_cumulative_3sigma
compute_rolling_3sigma = PublicationPlotStyle.compute_rolling_3sigma
draw_cdpr_frame_3d = PublicationPlotStyle.draw_cdpr_frame_3d
compute_pointing_vectors = PublicationPlotStyle.compute_pointing_vectors
load_flight_csv = FlightLogRepository.load_csv
find_latest_file = FlightLogRepository.find_latest_file
match_closest_video = FlightLogRepository.match_closest_video
next_run_number = FlightLogRepository.next_run_number


def reconstruct_achieved_pose(
    data: Dict[str, Any],
    idx_slice: slice,
    kinematics: CDPRKinematics,
    config: CDPRConfig,
) -> Tuple[np.ndarray, np.ndarray, str]:
    return FlightLogRepository(config).reconstruct_achieved_pose(data, idx_slice, kinematics)


def simulate_four_stage_benchmark(out_csv: Path, config: CDPRConfig = DEFAULT_CONFIG) -> Path:
    return FourStageMissionAnalyzer(config).simulate_benchmark(out_csv)


def analyze_four_stage_mission(log_path: Path, out_root: Path, config: CDPRConfig = DEFAULT_CONFIG) -> Dict[str, Any]:
    return FourStageMissionAnalyzer(config).analyze(log_path, out_root)


def slice_ibvs_till_docked(data: Dict[str, Any], config: CDPRConfig = DEFAULT_CONFIG) -> Tuple[slice, bool]:
    return IBVSCampaignAnalyzer(config).slice_till_docked(data)


def analyze_single_ibvs_run(
    run_id: int,
    csv_path: Path,
    video_path: Optional[Path],
    runs_root: Path,
    config: CDPRConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    return IBVSCampaignAnalyzer(config).analyze_single_run(run_id, csv_path, video_path, runs_root)


def regenerate_ibvs_campaign_summary(ibvs_root: Path, config: CDPRConfig = DEFAULT_CONFIG) -> None:
    IBVSCampaignAnalyzer(config).regenerate_summary(ibvs_root)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ExperimentAnalysisApp().run(argv)


if __name__ == "__main__":
    main()
