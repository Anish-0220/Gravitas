"""
sim_ibvs_sequential_docking.py  --  Object-oriented closed-loop docking simulation of the
FCC IBVS guidance node against a delayed, lagged CDPR plant (no camera / OpenCV required).

Run:  python verification/sim_ibvs_sequential_docking.py
Exit code 0 when every scenario docks inside the confirmation envelope.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, Tuple

import numpy as np

PROJECT_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "01_CDPR_Core",
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if os.path.join(PROJECT_ROOT, "ibvs_fcc") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "ibvs_fcc"))

from ibvs_controller_node import IBVSControllerNode
from python_host.config import DEFAULT_CONFIG
from python_host.control.ibvs_bridge_adapter import IBVSBridgeAdapter


class SequentialIBVSDockingSimulator:
    """Closed-loop delayed/lagged CDPR plant simulator for IBVS docking validation."""

    K = np.array([[1245.0, 0.0, 640.0], [0.0, 1240.0, 360.0], [0.0, 0.0, 1.0]])
    HALF = 0.010       # 20 mm inner ArUco
    MATE_Z_M = 0.065   # Lens-to-ArUco at hard mate: 23 + 21 + 21 mm
    OBJ = np.array([[-HALF, -HALF, 0.0], [HALF, -HALF, 0.0], [HALF, HALF, 0.0], [-HALF, HALF, 0.0]])

    @staticmethod
    def skew(w: np.ndarray) -> np.ndarray:
        return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])

    @staticmethod
    def rot_y(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    @staticmethod
    def rot_x(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    @classmethod
    def make_detection(
        cls,
        c_t: np.ndarray,
        R_tc: np.ndarray,
        t_frame: float,
        rng: np.random.Generator,
        px_noise: float = 0.2,
        depth_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Synthesize detector output for camera pose (c_t, R_tc) in the target frame."""
        R_ct = R_tc.T
        P = (R_ct @ (cls.OBJ - c_t).T).T
        uv = (cls.K[:2, :2] @ (P[:, :2] / P[:, 2:3]).T).T + cls.K[:2, 2]
        uv += rng.normal(0.0, px_noise, uv.shape)
        norm = np.column_stack([(uv[:, 0] - cls.K[0, 2]) / cls.K[0, 0], (uv[:, 1] - cls.K[1, 2]) / cls.K[1, 1]])
        tvec = (R_ct @ (-c_t)).reshape(3, 1)
        z = float(tvec[2, 0])
        tvec = tvec + np.array([[rng.normal(0, 5e-5)], [rng.normal(0, 5e-5)], [rng.normal(0, 0.003 * z)]])
        tvec[2, 0] *= depth_scale
        z = float(tvec[2, 0])
        sigma_deg = 0.3 / (0.52 * (0.070 / z) ** 2)
        R_noise = cls.rot_y(math.radians(rng.normal(0.0, sigma_deg))) @ cls.rot_x(math.radians(rng.normal(0.0, sigma_deg)))
        R_meas = R_noise @ R_ct
        return {
            "detected": True, "inner_detected": True, "outer_detected": False,
            "features_norm_in": norm, "features_depth_in": P[:, 2], "features_2d_in": uv,
            "standoff_z": z, "tvec": tvec, "R_mat": R_meas, "R_mat_in": R_meas, "C_Lc": R_meas,
            "rvec": np.zeros((3, 1)), "phi_fov": 1.0, "fov_truncated": False,
            "frame_ts": t_frame,
        }

    def run_scenario(
        self,
        name: str,
        z0_mm: float,
        dx_mm: float,
        dy_mm: float,
        yaw_deg: float,
        pitch_deg: float = 0.0,
        predict: bool = True,
        coupling: float = 0.06,
        seed: int = 1,
        t_max: float = 40.0,
        depth_scale: float = 1.0,
        twist_deg_per_mm: float = 0.0,
        verbose: bool = False,
    ) -> Tuple[bool, float, int, Any]:
        rng = np.random.default_rng(seed)
        ctrl = IBVSControllerNode(
            camera_matrix=self.K, target_type="square", inner_size_m=0.020, outer_size_m=0.100,
            control_law="LQG", sequential_1dof=True,
            camera_latency_s=0.033 if predict else 0.0,
            link_latency_s=0.015 if predict else 0.0,
            actuator_tau_s=0.10 if predict else 1e-6,
        )
        ctrl.set_mode("IBVS_ACTIVE")
        host = IBVSBridgeAdapter(config=DEFAULT_CONFIG)

        c_t = np.array([-dx_mm, -dy_mm, -z0_mm]) / 1000.0
        R_tc = self.rot_y(math.radians(-yaw_deg)) @ self.rot_x(math.radians(-pitch_deg))
        v_real = np.zeros(6)
        cmd_queue = []
        v_cmd_applied = np.zeros(6)

        dt_sim, dt_cam = 0.001, 1.0 / 30.0
        t, t_next_frame = 0.0, 0.0
        frame_hist = []
        log = []
        prev_out, prev_acc = np.zeros(6), np.zeros(6)
        max_acc, max_jerk, max_axes = 0.0, 0.0, 0
        docked_t = None
        contact_speed = None
        overshoot_mm = 0.0
        phase_changes, last_phase = 0, None
        seen_forward = False

        while t < t_max:
            frame_hist.append((t, c_t.copy(), R_tc.copy()))
            if len(frame_hist) > 200:
                frame_hist.pop(0)
            if t >= t_next_frame:
                t_next_frame += dt_cam
                t_exp = t - 0.033
                snap = min(frame_hist, key=lambda f: abs(f[0] - t_exp))
                det = self.make_detection(snap[1], snap[2], t, rng, depth_scale=depth_scale)
                twist, dbg = ctrl.compute_control_step(det, t + 0.004)
                phase = dbg.get("guidance_phase")
                if phase != last_phase:
                    phase_changes += 1
                    last_phase = phase
                if phase == "FORWARD_DOCK":
                    seen_forward = True
                true_t = (R_tc.T @ (-c_t)) * 1000.0
                if not seen_forward:
                    if true_t[0] * dx_mm < 0.0:
                        overshoot_mm = max(overshoot_mm, abs(true_t[0]))
                    if true_t[1] * dy_mm < 0.0:
                        overshoot_mm = max(overshoot_mm, abs(true_t[1]))
                host_twist, _ = host.filter_twist_1dof(
                    twist, dbg.get("dist_x_mm", 0.0), dbg.get("dist_y_mm", 0.0),
                    dbg.get("standoff_z_mm", 0.0), guidance_phase=dbg.get("guidance_phase", ""),
                )
                v_body, w_body = host_twist[:3], np.radians(host_twist[3:])
                v_cam = np.array([-v_body[1], -v_body[2], v_body[0], -w_body[1], -w_body[2], w_body[0]])
                cmd_queue.append((t + 0.015, v_cam))

                out = np.asarray(twist, dtype=float).copy()
                out[3:] = np.radians(out[3:])
                acc = (out - prev_out) / dt_cam
                jerk = (acc - prev_acc) / dt_cam
                if not dbg.get("docked"):
                    max_acc = max(max_acc, float(np.max(np.abs(acc[:3]))))
                    max_jerk = max(max_jerk, float(np.max(np.abs(jerk[:3]))))
                max_axes = max(max_axes, int(np.count_nonzero(np.abs(out) > 0.0)))
                prev_out, prev_acc = out, acc
                log.append((
                    t, dbg.get("guidance_phase"), dbg["standoff_z_mm"], dbg["dist_x_mm"],
                    dbg["dist_y_mm"], dbg.get("yaw_rel_deg"), twist[0] * 1000, twist[1] * 1000,
                    twist[2] * 1000, twist[5],
                ))
                if verbose and len(log) % 15 == 0:
                    print(
                        f"  t={t:5.2f} {dbg.get('guidance_phase'):<15} z={dbg['standoff_z_mm']:6.1f} "
                        f"dx={dbg['dist_x_mm']:+5.1f} dy={dbg['dist_y_mm']:+5.1f} "
                        f"yaw={dbg.get('yaw_rel_deg') or 0:+5.2f} v=[{twist[0]*1000:+5.1f},{twist[1]*1000:+5.1f},"
                        f"{twist[2]*1000:+5.1f}] wz={twist[5]:+5.2f}"
                    )
                if dbg.get("docked") and docked_t is None:
                    docked_t = t
                    break

            while cmd_queue and cmd_queue[0][0] <= t:
                v_cmd_applied = cmd_queue.pop(0)[1]
            v_real += (dt_sim / 0.10) * (v_cmd_applied - v_real)
            v_lin = v_real[:3].copy()
            v_lin[0] += coupling * v_real[2]
            z_cam = -c_t[2]
            if z_cam <= self.MATE_Z_M and v_lin[2] > 0.0:
                if contact_speed is None:
                    contact_speed = v_real[2] * 1000.0
                v_lin[2] = 0.0
            c_t = c_t + R_tc @ v_lin * dt_sim
            w_real = v_real[3:].copy()
            w_real[1] -= np.radians(twist_deg_per_mm) * 1000.0 * v_real[0]
            R_tc = R_tc @ (np.eye(3) + self.skew(w_real) * dt_sim)
            u, _, vt = np.linalg.svd(R_tc)
            R_tc = u @ vt
            t += dt_sim

        last = log[-1]
        true_z = -c_t[2] * 1000.0
        true_t = (R_tc.T @ (-c_t)) * 1000.0
        mated = true_z <= self.MATE_Z_M * 1000.0 + 0.5
        ok = docked_t is not None and mated
        yaw_final = math.degrees(math.atan2((R_tc.T)[0, 2], (R_tc.T)[2, 2]))
        pitch_final = math.degrees(math.atan2(-(R_tc.T)[1, 2], (R_tc.T)[2, 2]))
        att_str = f"true yaw={yaw_final:+.2f} deg" + (f", true pitch={pitch_final:+.2f} deg" if abs(pitch_deg) > 0.1 else "")
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}: start Z={z0_mm:.0f} dx={dx_mm:+.0f} dy={dy_mm:+.0f} yaw={yaw_deg:+.1f}"
            f"{f' pitch={pitch_deg:+.1f}' if abs(pitch_deg) > 0.1 else ''}\n"
            f"       docked t={docked_t if docked_t is not None else float('nan'):.2f}s | reported Z={last[2]:.1f} mm,"
            f" TRUE Z={true_z:.1f} mm (mated={mated}) | true lat={math.hypot(true_t[0], true_t[1]):.2f} mm,"
            f" {att_str}\n"
            f"       contact speed {contact_speed if contact_speed is not None else 0.0:.2f} mm/s |"
            f" max |a|={max_acc*1000:.0f} mm/s^2 |j|={max_jerk*1000:.0f} mm/s^3 | max active axes={max_axes} |"
            f" lateral overshoot={overshoot_mm:.2f} mm | phase changes={phase_changes}"
        )
        return ok, max_acc, max_axes, contact_speed

    def run_all(self, verbose: bool = False) -> bool:
        results = [
            self.run_scenario("lateral + vertical + yaw", 140, 12, -8, 2.5, verbose=verbose),
            self.run_scenario("vertical only, near petals", 100, 1, 9, 0.0, verbose=verbose),
            self.run_scenario("yaw dominated", 120, 2, 2, -3.0, verbose=verbose),
            self.run_scenario("in the 5-8 mm dead zone", 110, 4.2, 4.2, 0.0, verbose=verbose),
            self.run_scenario("+8 % depth-scale bias (mate reads 70.2 mm)", 130, 6, -6, 1.5, depth_scale=1.08, verbose=verbose),
            self.run_scenario("+16 % depth-scale bias (mate reads ~75.4 mm, within 65+/-18.5 mm)", 125, 5, -4, 2.0, depth_scale=1.16, verbose=verbose),
            self.run_scenario("+-2 mm petal slide-in tolerance (no hunting)", 102, 2.0, -1.9, -2.4, verbose=verbose),
            self.run_scenario("coupled pitch + yaw tilt (target wedge angle)", 130, 6, -6, 2.0, pitch_deg=-3.0, verbose=verbose),
            self.run_scenario("target yawed +5 deg", 140, 4, -3, 5.0, verbose=verbose),
            self.run_scenario("target yawed -7 deg (wrench-feasible yaw edge at the mate)", 140, -3, 2, -7.0, verbose=verbose),
            self.run_scenario("target yawed +6 deg, 25 mm to the side, EE twists 0.031 deg/mm sideways", 140, 25, -5, 6.0, twist_deg_per_mm=0.031, verbose=verbose),
            self.run_scenario("target yawed -6 deg, 25 mm to the other side, same twist", 140, -25, 5, -6.0, twist_deg_per_mm=0.031, verbose=verbose),
            self.run_scenario("no latency compensation (reference)", 140, 12, -8, 2.5, predict=False, verbose=verbose),
        ]
        print("\n--- Latency compensation, 20 mm sideways step at Z = 100 mm, no cross-coupling ---")
        self.run_scenario("step, Smith prediction + coast braking", 100, 20, 0, 0.0, coupling=0.0, verbose=verbose)
        self.run_scenario("step, uncompensated", 100, 20, 0, 0.0, coupling=0.0, predict=False, verbose=verbose)
        ok = all(r[0] for r in results[:12])
        print("ALL SCENARIOS DOCKED" if ok else "SOME SCENARIOS FAILED")
        return ok


# Backward-compatible module-level aliases
K = SequentialIBVSDockingSimulator.K
HALF = SequentialIBVSDockingSimulator.HALF
MATE_Z_M = SequentialIBVSDockingSimulator.MATE_Z_M
OBJ = SequentialIBVSDockingSimulator.OBJ
skew = SequentialIBVSDockingSimulator.skew
rot_y = SequentialIBVSDockingSimulator.rot_y
rot_x = SequentialIBVSDockingSimulator.rot_x
make_detection = SequentialIBVSDockingSimulator.make_detection


def run(*args, **kwargs):
    return SequentialIBVSDockingSimulator().run_scenario(*args, **kwargs)


if __name__ == "__main__":
    ok = SequentialIBVSDockingSimulator().run_all(verbose="-v" in sys.argv)
    sys.exit(0 if ok else 1)
