#!/usr/bin/env python3
"""
Measure the docking constants WITH THE PORTS PHYSICALLY MATED.

Every "docked with a gap", "stops short" and "pushes into the workspace limit" failure traces
back to the controller being told a mate standoff that does not match what the detector reads
when the two ports are actually seated.  The number cannot be derived from the CAD (23 + 21 +
21 mm): the printed tag size, the camera calibration, the recess of the lens and the real petal
engagement all change it.  So measure it:

  1. Power the rig, lift the end-effector and push the two docking ports together by hand (or
     with the host's manual jog) until they are hard-seated with no gap.
  2. Run this script on the Jetson (camera must see the tag):
         python3 measure_mate_standoff.py --seconds 8
  3. Copy the printed flags into run_fcc_web.sh / start_jetson.sh.

Also prints the detector reading at a second position if you add --second-pose: pull the
end-effector straight back by a known distance (e.g. a 30.0 mm gauge block between the port
faces) and the script reports the depth scale factor (should be 1.00 +/- 0.03; otherwise the
printed tag is not 20.0 mm or the calibration focal length is off).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from camera_stream import ThreadedCamera  # noqa: E402
from feature_detector import DockingTargetDetector  # noqa: E402


def _attitude(R: Optional[np.ndarray]):
    if R is None:
        return None, None, None
    n = np.asarray(R, dtype=np.float64)[:, 2].copy()
    if n[2] < 0:
        n = -n
    return (math.degrees(math.atan2(n[0], n[2])),
            math.degrees(math.atan2(-n[1], n[2])),
            math.degrees(math.atan2(R[1, 0], R[0, 0])))


def collect(camera: ThreadedCamera, detector: DockingTargetDetector, seconds: float, label: str) -> dict:
    print(f"\n[{label}] collecting for {seconds:.0f} s ... keep the rig still")
    zs: List[float] = []
    xs: List[float] = []
    ys: List[float] = []
    yaws: List[float] = []
    pitches: List[float] = []
    rolls: List[float] = []
    n_frames = 0
    last_ts = None
    t_end = time.time() + seconds
    while time.time() < t_end:
        ok, frame, ts = camera.read()
        if not ok or frame is None or ts == last_ts:
            time.sleep(0.005)
            continue
        last_ts = ts
        n_frames += 1
        det = detector.detect(frame, annotate=False)
        if not det.get("inner_detected", False) or det.get("tvec") is None or det.get("pose_stale", False):
            continue
        tv = np.asarray(det["tvec"], dtype=np.float64).reshape(-1)
        zs.append(float(tv[2]) * 1000.0)
        xs.append(float(tv[0]) * 1000.0)
        ys.append(float(tv[1]) * 1000.0)
        R = det.get("R_mat_board") if det.get("R_mat_board") is not None else det.get("R_mat_in")
        y, p, r = _attitude(R)
        if y is not None:
            yaws.append(y)
            pitches.append(p)
            rolls.append(r)
    if len(zs) < 10:
        print(f"[{label}] only {len(zs)} valid detections out of {n_frames} frames: tag not visible / too close?")
        return {}
    res = {
        "n": len(zs), "frames": n_frames,
        "z": float(np.median(zs)), "z_sd": float(np.std(zs)),
        "x": float(np.median(xs)), "x_sd": float(np.std(xs)),
        "y": float(np.median(ys)), "y_sd": float(np.std(ys)),
        "yaw": float(np.median(yaws)) if yaws else float("nan"),
        "pitch": float(np.median(pitches)) if pitches else float("nan"),
        "roll": float(np.median(rolls)) if rolls else float("nan"),
        "yaw_sd": float(np.std(yaws)) if yaws else float("nan"),
    }
    print(f"[{label}] {res['n']}/{res['frames']} frames | Z {res['z']:.2f} +/- {res['z_sd']:.2f} mm | "
          f"X {res['x']:+.2f} +/- {res['x_sd']:.2f} | Y {res['y']:+.2f} +/- {res['y_sd']:.2f} | "
          f"yaw {res['yaw']:+.2f} pitch {res['pitch']:+.2f} roll {res['roll']:+.2f} deg (sd {res['yaw_sd']:.2f})")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--inner-size", type=float, default=20.0, help="Printed central tag edge, mm (measure it with calipers)")
    ap.add_argument("--outer-size", type=float, default=100.0)
    ap.add_argument("--calib", type=str, default="camera_calibration.npz")
    ap.add_argument("--no-flip", dest="flip_180", action="store_false", default=True)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--second-pose", type=float, default=None,
                    help="After the mated capture, prompt for a second capture with the faces pulled apart by this many mm")
    a = ap.parse_args(argv)

    calib = a.calib if os.path.isabs(a.calib) else os.path.join(_HERE, a.calib)
    cam = ThreadedCamera(device_id=a.device, width=a.width, height=a.height, fps=30,
                         calibration_file=calib if os.path.exists(calib) else None, flip_180=a.flip_180)
    if not cam.start():
        print("Cannot open camera")
        return 1
    det = DockingTargetDetector(camera_matrix=cam.camera_matrix, dist_coeffs=cam.dist_coeffs,
                                target_type="circular", outer_size_m=a.outer_size / 1000.0,
                                inner_size_m=a.inner_size / 1000.0, target_id=1)
    try:
        time.sleep(1.0)
        print("=" * 72)
        print("MATE CALIBRATION: the two docking ports must be HARD-SEATED right now.")
        print("=" * 72)
        mated = collect(cam, det, a.seconds, "MATED")
        if not mated:
            return 2
        scale = None
        if a.second_pose is not None:
            input(f"\nNow pull the end-effector straight back by {a.second_pose:.1f} mm and press Enter...")
            apart = collect(cam, det, a.seconds, "APART")
            if apart:
                dz = apart["z"] - mated["z"]
                scale = dz / a.second_pose if a.second_pose > 0 else None
                print(f"\nDepth scale factor measured/true = {scale:.3f}  "
                      f"({'OK' if scale and abs(scale - 1.0) < 0.03 else 'CHECK printed tag size / focal length'})")
        print("\n" + "=" * 72)
        print("Use these flags (main_fcc_runner.py / run_fcc_web.sh):")
        print(f"  --standoff {mated['z']:.1f} --port-offset-x {mated['x']:.1f} --port-offset-y {mated['y']:.1f} "
              f"--cam-yaw-offset {mated['yaw']:.1f} --cam-pitch-offset {mated['pitch']:.1f}")
        print(f"  (depth noise at the mate: {mated['z_sd']:.2f} mm 1-sigma; attitude noise {mated['yaw_sd']:.2f} deg)")
        if scale is not None and abs(scale - 1.0) >= 0.03:
            print(f"  Depth scale is off by {100 * (scale - 1):+.1f} %: re-measure the printed tag with calipers and pass "
                  f"--inner-size <mm> (and re-run calibrate_camera.py if the tag really is {a.inner_size:.1f} mm).")
        print("=" * 72)
        return 0
    finally:
        cam.stop()


if __name__ == "__main__":
    sys.exit(main())
