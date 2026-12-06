#!/usr/bin/env python3
"""
GRAVITAS HIL Video Stitcher, Synchronizer & Compilation Builder
---------------------------------------------------------------
1. Pairs onboard chaser POV videos (experiments/ibvs_20_runs/runs/run_XX/video.mp4)
   with external global testbed videos (Videos_global/IMG_XXXX.MOV), computes
   two-stage timestamp + motion-energy sub-second synchronization, renders a crisp
   telemetry strip from flight_log.csv, tone-maps iPhone HDR HLG -> SDR (BT.709),
   and outputs vertically stacked H.264 MP4 videos (1280x1496, 30 fps, 48 kHz AAC).
2. Handles runs without a recorded global video (e.g. run_19, run_20) using an
   identical 1280x1496 format with a clean run-summary card in the bottom panel.
3. Builds a continuous end-to-end compilation of all 21 IBVS runs with chapter
   title cards into `test/ibvs_all_21_runs_end_to_end.mp4`.
4. Renders the 4-stage 6-DOF mission validation video (`Videos_global/IMG_6571.MOV`
   + `experiments/four_stage_mission_test/logs/flight_20261129_045645.csv`) into
   `test/four_stage_mission_test.mp4`.

Usage:
    python stitch_videos.py --all-21 --build-test-folder
"""

import argparse
import csv
import datetime
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNS_DIR = os.path.join(REPO_ROOT, "experiments", "ibvs_20_runs", "runs")
VIDEOS_RUN_DIR = os.path.join(REPO_ROOT, "videos_run")
VIDEOS_GLOBAL_DIR = os.path.join(REPO_ROOT, "Videos_global")
STITCHED_DIR = os.path.join(REPO_ROOT, "experiments", "ibvs_20_runs", "stitched_videos")
FOUR_STAGE_DIR = os.path.join(REPO_ROOT, "experiments", "four_stage_mission_test")
TEST_DIR = os.path.join(REPO_ROOT, "test")

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

PANEL_W = 1280
PANEL_H = 720
HUD_H = 56
STACK_H = PANEL_H + HUD_H + PANEL_H  # 1496
OUT_FPS = 30
CRF = "20"
PRESET = "fast"


def parse_mov_header(path: str):
    """Extract QuickTime creationdate (local naive datetime) and duration (s)."""
    with open(path, "rb") as f:
        head = f.read(250000)
        f.seek(0, 2)
        size = f.tell()
        tail = b""
        if size > 250000:
            f.seek(max(0, size - 250000))
            tail = f.read(250000)
    blob = head + tail
    dur = None
    idx = blob.find(b"mvhd")
    if idx != -1:
        ver = blob[idx + 4]
        if ver == 0:
            _, _, ts, d = struct.unpack(">IIII", blob[idx + 8 : idx + 24])
        else:
            _, _, ts, d = struct.unpack(">QQIQ", blob[idx + 8 : idx + 36])
        if ts > 0:
            dur = d / ts
    m = re.search(rb"(202[0-9]-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})[+-][0-9]{4}", blob)
    t_start = datetime.datetime.strptime(m.group(1).decode(), "%Y-%m-%dT%H:%M:%S") if m else None
    return t_start, dur


def discover_all_runs():
    """Return dict for all 21 runs (1..21), with matched global MOV if present."""
    movs = []
    for p in sorted(glob.glob(os.path.join(VIDEOS_GLOBAL_DIR, "*.MOV"))):
        t, d = parse_mov_header(p)
        if t is not None:
            movs.append({"path": p, "name": os.path.basename(p), "t_start": t, "dur": d})

    stream_files = sorted(glob.glob(os.path.join(VIDEOS_RUN_DIR, "stream_*.mp4")))
    runs = {}
    for idx, sp in enumerate(stream_files, 1):
        bn = os.path.basename(sp)
        m = re.search(r"(\d{8}_\d{6})", bn)
        t_pov = datetime.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
        _, dur_pov = parse_mov_header(sp)

        run_dir = os.path.join(RUNS_DIR, f"run_{idx:02d}")
        pov_path = os.path.join(run_dir, "video.mp4")
        if not os.path.exists(pov_path):
            pov_path = sp

        best = min(movs, key=lambda x: abs((x["t_start"] - t_pov).total_seconds()))
        dt_meta = (best["t_start"] - t_pov).total_seconds()
        has_global = abs(dt_meta) <= 30.0

        runs[idx] = {
            "run_id": idx,
            "run_dir": run_dir,
            "pov_path": pov_path,
            "pov_t_start": t_pov,
            "pov_dur": dur_pov,
            "has_global": has_global,
            "glob_path": best["path"] if has_global else None,
            "glob_name": best["name"] if has_global else None,
            "glob_t_start": best["t_start"] if has_global else None,
            "glob_dur": best["dur"] if has_global else None,
            "dt_meta_s": dt_meta if has_global else 0.0,
        }
    return runs


def compute_motion_curve(path: str, roi_frac, step_hz: float = 10.0):
    """Extract frame-to-frame mean absolute luminance difference curve."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = nframes / fps
    stride = max(1, int(round(fps / step_hz)))
    times, vals = [], []
    prev = None
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            h, w = frame.shape[:2]
            y0, y1 = int(h * roi_frac[0]), int(h * roi_frac[1])
            x0, x1 = int(w * roi_frac[2]), int(w * roi_frac[3])
            crop = cv2.resize(frame[y0:y1, x0:x1], (160, 90))
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                times.append(idx / fps)
                vals.append(float(np.mean(np.abs(gray - prev))))
            prev = gray
        idx += 1
    cap.release()
    return np.array(times), np.array(vals), fps, dur


def refine_sync_lag(pov_path: str, glob_path: str, coarse_lag_s: float, search_radius_s: float = 5.0):
    """Find lag = (t_glob - t_pov) where an event at t_pov occurs at t_glob = t_pov + lag."""
    tp, vp, fp, dp = compute_motion_curve(pov_path, (0.18, 0.90, 0.10, 0.90), 10.0)
    tg, vg, fg, dg = compute_motion_curve(glob_path, (0.28, 0.68, 0.28, 0.68), 10.0)

    grid_dt = 0.05
    t_p = np.arange(0, dp, grid_dt)
    t_g = np.arange(0, dg, grid_dt)
    sp = np.interp(t_p, tp, vp)
    sg = np.interp(t_g, tg, vg)

    k = np.ones(5) / 5.0
    sp_s = np.convolve(sp, k, mode="same")
    sg_s = np.convolve(sg, k, mode="same")

    best_corr = -1e9
    best_lag = coarse_lag_s
    lags = np.arange(coarse_lag_s - search_radius_s, coarse_lag_s + search_radius_s + 1e-6, grid_dt)
    for lag in lags:
        t0 = max(0.0, -lag)
        t1 = min(dp, dg - lag)
        if t1 - t0 < 10.0:
            continue
        ts = np.arange(t0, t1, grid_dt)
        a = np.interp(ts, t_p, sp_s)
        b = np.interp(ts + lag, t_g, sg_s)
        sa, sb = a.std(), b.std()
        if sa < 1e-6 or sb < 1e-6:
            continue
        c = float(np.mean(((a - a.mean()) / sa) * ((b - b.mean()) / sb)))
        if c > best_corr:
            best_corr = c
            best_lag = float(lag)

    # Guard: if correlation is too weak (< 0.25), fall back to metadata coarse lag
    if best_corr < 0.25:
        return coarse_lag_s, best_corr, dp, dg
    return best_lag, best_corr, dp, dg


def load_telemetry(run_dir: str, pov_t_start: datetime.datetime):
    """Load flight_log.csv and compute offset relative to POV video t=0."""
    meta_path = os.path.join(run_dir, "metadata.json")
    csv_path = os.path.join(run_dir, "flight_log.csv")
    meta = {}
    csv_offset_s = 0.0
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        src_csv = meta.get("source_csv", "")
        m = re.search(r"(\d{8}_\d{6})", src_csv)
        if m:
            t_csv = datetime.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
            csv_offset_s = (t_csv - pov_t_start).total_seconds()

    if not os.path.exists(csv_path):
        return [], csv_offset_s, meta

    rows = []
    with open(csv_path, "r") as f:
        for r in csv.DictReader(f):
            try:
                t_s = float(r["time_s"])
                z_mm = float(r["ibvs_standoff_z_mm"])
                dx = float(r.get("ibvs_dist_x_mm", 0.0))
                dy = float(r.get("ibvs_dist_y_mm", 0.0))
                lat_mm = math.hypot(dx, dy)
                docked = int(float(r.get("ibvs_docked", 0))) == 1
                phase = r.get("ibvs_guidance_phase", "") or r.get("ibvs_docking_state", "")
                state = r.get("ibvs_docking_state", "")
                rows.append((t_s, z_mm, lat_mm, docked, phase, state))
            except (ValueError, KeyError):
                continue
    return rows, csv_offset_s, meta


def load_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def clean_phase_label(phase: str, state: str) -> str:
    raw = phase if phase not in ("", "IDLE") else state
    raw = raw.upper().replace("AXIS:", "").replace("_", " ").strip()
    if not raw:
        return "TRACKING"
    return raw[:15]


def render_hud_strip_video(out_path: str, run_id: int, duration_s: float, pov_trim_start: float,
                           telemetry_rows, csv_offset_s: float, hud_fps: int = 10):
    """Render a crisp 1280x56 telemetry divider strip as an MP4 file."""
    font_bold = load_font(20, bold=True)
    font_med = load_font(18, bold=False)
    font_badge = load_font(17, bold=True)

    times = np.array([r[0] for r in telemetry_rows]) if telemetry_rows else np.array([])

    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{PANEL_W}x{HUD_H}", "-r", str(hud_fps), "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    n_frames = int(math.ceil(duration_s * hud_fps))
    for i in range(n_frames):
        t_out = i / hud_fps
        t_pov = pov_trim_start + t_out
        t_csv = t_pov - csv_offset_s

        img = Image.new("RGB", (PANEL_W, HUD_H), (15, 23, 36))
        draw = ImageDraw.Draw(img)
        draw.line([(0, 0), (PANEL_W, 0)], fill=(56, 189, 248), width=2)
        draw.line([(0, HUD_H - 1), (PANEL_W, HUD_H - 1)], fill=(56, 189, 248), width=2)

        draw.text((20, 15), f"GRAVITAS HIL  |  RUN {run_id:02d}", fill=(241, 245, 249), font=font_bold)
        draw.text((295, 16), f"t = {t_out:5.1f} s", fill=(148, 163, 184), font=font_med)

        if len(times) > 0:
            if t_csv < times[0]:
                z_str = f"{telemetry_rows[0][1]:5.1f} mm"
                lat_str = f"{telemetry_rows[0][2]:4.1f} mm"
                badge_text = "STANDBY"
                badge_bg = (71, 85, 105)
                badge_fg = (241, 245, 249)
            else:
                idx = int(np.searchsorted(times, t_csv, side="right")) - 1
                idx = max(0, min(idx, len(telemetry_rows) - 1))
                _, z_mm, lat_mm, docked, phase, state = telemetry_rows[idx]
                if t_csv > times[-1]:
                    docked = telemetry_rows[-1][3]
                z_str = f"{z_mm:5.1f} mm"
                lat_str = f"{lat_mm:4.1f} mm"
                if docked:
                    badge_text = "DOCKED"
                    badge_bg = (16, 185, 129)
                    badge_fg = (255, 255, 255)
                elif state in ("APPROACHING", "ALIGNING", "VERIFYING", "ACQUIRING") or phase not in ("", "IDLE"):
                    badge_text = clean_phase_label(phase, state)
                    badge_bg = (14, 165, 233)
                    badge_fg = (255, 255, 255)
                else:
                    badge_text = "TRACKING"
                    badge_bg = (245, 158, 11)
                    badge_fg = (15, 23, 36)

            draw.text((435, 16), f"Standoff Z: {z_str}", fill=(226, 232, 240), font=font_med)
            draw.text((685, 16), f"Lat Error: {lat_str}", fill=(226, 232, 240), font=font_med)
        else:
            badge_text = "ACTIVE"
            badge_bg = (14, 165, 233)
            badge_fg = (255, 255, 255)

        pill_x0, pill_y0, pill_x1, pill_y1 = 1055, 11, 1260, 45
        draw.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=8, fill=badge_bg)
        bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = pill_x0 + (pill_x1 - pill_x0 - tw) // 2
        ty = pill_y0 + (pill_y1 - pill_y0 - th) // 2 - 2
        draw.text((tx, ty), badge_text, fill=badge_fg, font=font_badge)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    proc.wait()


def make_label_png(text: str, out_path: str):
    font = load_font(18, bold=True)
    dummy = Image.new("RGBA", (10, 10))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 14, 8
    w, h = tw + 2 * pad_x, th + 2 * pad_y
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 0, w - 1, h - 1], radius=6, fill=(15, 23, 36, 195), outline=(56, 189, 248, 220), width=1)
    draw.text((pad_x, pad_y - 2), text, fill=(248, 250, 252, 255), font=font)
    img.save(out_path)


def make_missing_global_panel(run_id: int, meta: dict, out_path: str):
    """Create a clean 1280x720 dark summary card when external MOV was not recorded."""
    img = Image.new("RGB", (PANEL_W, PANEL_H), (18, 26, 40))
    draw = ImageDraw.Draw(img)
    f_title = load_font(34, bold=True)
    f_sub = load_font(22, bold=False)
    f_stat = load_font(24, bold=True)

    # Border box
    draw.rounded_rectangle([120, 150, PANEL_W - 120, PANEL_H - 150], radius=18,
                           fill=(26, 37, 56), outline=(56, 189, 248), width=2)

    title = f"EXTERNAL GLOBAL CAMERA NOT RECORDED  (RUN {run_id:02d})"
    bbox = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((PANEL_W - (bbox[2] - bbox[0])) // 2, 205), title, fill=(241, 245, 249), font=f_title)

    sub = "Showing Full Onboard Chaser POV & Synchronized Hardware Telemetry"
    bbox2 = draw.textbbox((0, 0), sub, font=f_sub)
    draw.text(((PANEL_W - (bbox2[2] - bbox2[0])) // 2, 265), sub, fill=(148, 163, 184), font=f_sub)

    if meta:
        dock_t = meta.get("dock_time_s", 0.0)
        z0 = meta.get("start_standoff_z_mm", 0.0)
        zf = meta.get("final_standoff_z_mm", 0.0)
        latf = meta.get("final_lateral_mm", 0.0)
        rmse = meta.get("pos_3d_rmse_mm", 0.0)
        lines = [
            f"Standoff Z:   {z0:.1f} mm  ->  {zf:.1f} mm   |   Final Lateral Error:  {latf:.2f} mm",
            f"Dock Time:    {dock_t:.2f} s   |   3D Pose RMSE:  {rmse:.2f} mm   |   Outcome:  DOCKED",
        ]
        y = 355
        for ln in lines:
            b = draw.textbbox((0, 0), ln, font=f_stat)
            draw.text(((PANEL_W - (b[2] - b[0])) // 2, y), ln, fill=(56, 189, 248), font=f_stat)
            y += 55

    img.save(out_path)


def make_chapter_card_mp4(run_id: int, meta: dict, has_global: bool, out_path: str, dur_s: float = 1.5):
    """Render a 1.5s chapter divider clip matching 1280x1496, 30 fps, 48 kHz stereo AAC."""
    img = Image.new("RGB", (PANEL_W, STACK_H), (12, 19, 31))
    draw = ImageDraw.Draw(img)
    f_kicker = load_font(26, bold=True)
    f_big = load_font(64, bold=True)
    f_med = load_font(28, bold=False)
    f_small = load_font(22, bold=False)

    draw.line([(160, 560), (PANEL_W - 160, 560)], fill=(56, 189, 248), width=3)
    draw.line([(160, 930), (PANEL_W - 160, 930)], fill=(56, 189, 248), width=3)

    kicker = "GRAVITAS  |  AUTONOMOUS IBVS DOCKING HIL CAMPAIGN"
    bk = draw.textbbox((0, 0), kicker, font=f_kicker)
    draw.text(((PANEL_W - (bk[2] - bk[0])) // 2, 505), kicker, fill=(56, 189, 248), font=f_kicker)

    big = f"RUN {run_id:02d}  OF  21"
    bb = draw.textbbox((0, 0), big, font=f_big)
    draw.text(((PANEL_W - (bb[2] - bb[0])) // 2, 610), big, fill=(248, 250, 252), font=f_big)

    if meta:
        z0 = meta.get("start_standoff_z_mm", 0.0)
        zf = meta.get("final_standoff_z_mm", 0.0)
        lat0 = meta.get("start_lateral_mm", 0.0)
        latf = meta.get("final_lateral_mm", 0.0)
        dt = meta.get("dock_time_s", 0.0)
        line1 = f"Standoff Z:  {z0:.1f} mm  ->  {zf:.1f} mm    |    Lateral:  {lat0:.1f} mm  ->  {latf:.1f} mm"
        line2 = f"Dock Time:  {dt:.1f} s    |    Status:  DOCKED" + ("" if has_global else "    |    POV-Only")
        b1 = draw.textbbox((0, 0), line1, font=f_med)
        b2 = draw.textbbox((0, 0), line2, font=f_small)
        draw.text(((PANEL_W - (b1[2] - b1[0])) // 2, 740), line1, fill=(226, 232, 240), font=f_med)
        draw.text(((PANEL_W - (b2[2] - b2[0])) // 2, 815), line2, fill=(16, 185, 129), font=f_small)

    with tempfile.TemporaryDirectory() as tmp:
        png = os.path.join(tmp, "card.png")
        img.save(png)
        cmd = [
            FFMPEG, "-y",
            "-loop", "1", "-t", f"{dur_s:.2f}", "-i", png,
            "-f", "lavfi", "-t", f"{dur_s:.2f}", "-i", "anullsrc=r=48000:cl=stereo",
            "-c:v", "libx264", "-preset", PRESET, "-crf", CRF,
            "-r", str(OUT_FPS), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k",
            "-shortest", out_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stitch_run(pair: dict, out_dir: str, manual_lag: float = None):
    run_id = pair["run_id"]
    os.makedirs(out_dir, exist_ok=True)
    out_mp4 = os.path.join(out_dir, f"run_{run_id:02d}_stitched.mp4")

    telemetry_rows, csv_offset_s, meta = load_telemetry(pair["run_dir"], pair["pov_t_start"])

    if pair["has_global"]:
        coarse_lag = -pair["dt_meta_s"]
        if manual_lag is not None:
            lag, corr = manual_lag, 1.0
            dp, dg = pair["pov_dur"], pair["glob_dur"]
        else:
            lag, corr, dp, dg = refine_sync_lag(pair["pov_path"], pair["glob_path"], coarse_lag, search_radius_s=5.0)

        ss_pov = max(0.0, -lag)
        ss_glob = max(0.0, lag)
        dur_overlap = min(dp - ss_pov, dg - ss_glob)

        print(
            f"[run_{run_id:02d}] {pair['glob_name']} | coarse={coarse_lag:+.2f}s -> "
            f"refined={lag:+.2f}s (corr={corr:.3f}) | dur={dur_overlap:.2f}s",
            flush=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            hud_mp4 = os.path.join(tmp, "hud.mp4")
            lbl_pov = os.path.join(tmp, "lbl_pov.png")
            lbl_glob = os.path.join(tmp, "lbl_glob.png")

            render_hud_strip_video(hud_mp4, run_id, dur_overlap, ss_pov, telemetry_rows, csv_offset_s, hud_fps=10)
            make_label_png("CHASER POV  (ONBOARD CAMERA)", lbl_pov)
            make_label_png("EXTERNAL VIEW  (6-DOF CDPR TESTBED)", lbl_glob)

            fc = (
                f"[0:v]fps={OUT_FPS},scale={PANEL_W}:{PANEL_H}:flags=lanczos,format=yuv420p[pov_base];"
                f"[pov_base][3:v]overlay=x=W-w-16:y=H-h-46[pov_labeled];"
                f"[1:v]fps={OUT_FPS},"
                f"zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
                f"tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,"
                f"scale={PANEL_W}:{PANEL_H}:flags=lanczos,format=yuv420p[glob_base];"
                f"[glob_base][4:v]overlay=x=16:y=16[glob_labeled];"
                f"[2:v]fps={OUT_FPS},format=yuv420p[hud];"
                f"[pov_labeled][hud][glob_labeled]vstack=inputs=3[vout]"
            )

            cmd = [
                FFMPEG, "-y",
                "-ss", f"{ss_pov:.3f}", "-t", f"{dur_overlap:.3f}", "-i", pair["pov_path"],
                "-ss", f"{ss_glob:.3f}", "-t", f"{dur_overlap:.3f}", "-i", pair["glob_path"],
                "-i", hud_mp4,
                "-i", lbl_pov,
                "-i", lbl_glob,
                "-filter_complex", fc,
                "-map", "[vout]",
                "-map", "1:a:0?",
                "-c:v", "libx264", "-preset", PRESET, "-crf", CRF,
                "-r", str(OUT_FPS), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k",
                "-movflags", "+faststart",
                out_mp4,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print("FFMPEG ERROR:\n", res.stderr[-1500:], file=sys.stderr)
                raise RuntimeError(f"ffmpeg failed for run_{run_id:02d}")
    else:
        lag, corr = 0.0, 0.0
        ss_pov = 0.0
        dur_overlap = pair["pov_dur"]
        print(f"[run_{run_id:02d}] POV-ONLY (no global MOV) | dur={dur_overlap:.2f}s", flush=True)

        with tempfile.TemporaryDirectory() as tmp:
            hud_mp4 = os.path.join(tmp, "hud.mp4")
            lbl_pov = os.path.join(tmp, "lbl_pov.png")
            bottom_png = os.path.join(tmp, "bottom.png")

            render_hud_strip_video(hud_mp4, run_id, dur_overlap, 0.0, telemetry_rows, csv_offset_s, hud_fps=10)
            make_label_png("CHASER POV  (ONBOARD CAMERA)", lbl_pov)
            make_missing_global_panel(run_id, meta, bottom_png)

            fc = (
                f"[0:v]fps={OUT_FPS},scale={PANEL_W}:{PANEL_H}:flags=lanczos,format=yuv420p[pov_base];"
                f"[pov_base][3:v]overlay=x=W-w-16:y=H-h-46[pov_labeled];"
                f"[2:v]fps={OUT_FPS},format=yuv420p[hud];"
                f"[1:v]fps={OUT_FPS},format=yuv420p[bot];"
                f"[pov_labeled][hud][bot]vstack=inputs=3[vout]"
            )

            cmd = [
                FFMPEG, "-y",
                "-t", f"{dur_overlap:.3f}", "-i", pair["pov_path"],
                "-loop", "1", "-t", f"{dur_overlap:.3f}", "-i", bottom_png,
                "-i", hud_mp4,
                "-i", lbl_pov,
                "-f", "lavfi", "-t", f"{dur_overlap:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                "-filter_complex", fc,
                "-map", "[vout]",
                "-map", "4:a:0",
                "-c:v", "libx264", "-preset", PRESET, "-crf", CRF,
                "-r", str(OUT_FPS), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k",
                "-shortest", "-movflags", "+faststart",
                out_mp4,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print("FFMPEG ERROR:\n", res.stderr[-1500:], file=sys.stderr)
                raise RuntimeError(f"ffmpeg failed for run_{run_id:02d}")

    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"  -> Saved {out_mp4} ({sz_mb:.1f} MB)", flush=True)
    return {
        "run_id": run_id,
        "has_global": pair["has_global"],
        "glob_name": pair["glob_name"],
        "lag_s": round(lag, 3),
        "corr": round(corr, 4),
        "dur_s": round(dur_overlap, 2),
        "size_mb": round(sz_mb, 2),
        "out_mp4": out_mp4,
    }


def render_four_stage_video(out_mp4: str):
    """Render IMG_6571.MOV (04:56:37) + flight_20261129_045645.csv (04:56:45) with live 6-DOF banner."""
    mov_path = os.path.join(VIDEOS_GLOBAL_DIR, "IMG_6571.MOV")
    csv_path = os.path.join(FOUR_STAGE_DIR, "logs", "flight_20261129_045645.csv")
    if not os.path.exists(mov_path):
        print("Warning: IMG_6571.MOV not found; skipping 4-stage video.")
        return None

    t_mov, dur_mov = parse_mov_header(mov_path)
    t_csv_start = datetime.datetime(2026, 11, 29, 4, 56, 45)
    csv_offset_s = (t_csv_start - t_mov).total_seconds()  # +8.0 s

    rows = []
    with open(csv_path, "r") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((
                    float(r["time_s"]),
                    float(r["ref_x_mm"]), float(r["ref_y_mm"]), float(r["ref_z_mm"]),
                    float(r["ref_roll_deg"]), float(r["ref_pitch_deg"]), float(r["ref_yaw_deg"]),
                    r.get("mode", "MISSION"),
                ))
            except (ValueError, KeyError):
                continue

    times = np.array([r[0] for r in rows])
    banner_h = 64
    font_bold = load_font(20, bold=True)
    font_med = load_font(18, bold=False)
    font_badge = load_font(17, bold=True)

    print(f"[4-Stage Mission] IMG_6571.MOV (dur={dur_mov:.1f}s, csv_offset={csv_offset_s:+.1f}s)", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        hud_mp4 = os.path.join(tmp, "hud4.mp4")
        lbl_png = os.path.join(tmp, "lbl4.png")
        make_label_png("GRAVITAS  |  FOUR-STAGE 6-DOF MISSION VALIDATION", lbl_png)

        hud_fps = 10
        cmd_hud = [
            FFMPEG, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{PANEL_W}x{banner_h}", "-r", str(hud_fps), "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
            hud_mp4,
        ]
        proc = subprocess.Popen(cmd_hud, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        n_frames = int(math.ceil(dur_mov * hud_fps))
        for i in range(n_frames):
            t_out = i / hud_fps
            t_csv = t_out - csv_offset_s
            img = Image.new("RGB", (PANEL_W, banner_h), (15, 23, 36))
            draw = ImageDraw.Draw(img)
            draw.line([(0, banner_h - 1), (PANEL_W, banner_h - 1)], fill=(56, 189, 248), width=2)

            draw.text((20, 19), f"4-STAGE 6-DOF TEST  |  t = {t_out:5.1f} s", fill=(241, 245, 249), font=font_bold)

            if t_csv < times[0]:
                x, y, z, rl, pt, yw, mode = rows[0][1:]
                mode_lbl = "PRE-START"
                bg = (71, 85, 105)
            else:
                idx = max(0, min(int(np.searchsorted(times, t_csv, side="right")) - 1, len(rows) - 1))
                _, x, y, z, rl, pt, yw, mode = rows[idx]
                mode_lbl = mode.upper()
                bg = (14, 165, 233) if mode_lbl == "MISSION" else (16, 185, 129)

            draw.text((385, 20), f"Pos: [{x:+5.1f}, {y:+5.1f}, {z:+6.1f}] mm", fill=(226, 232, 240), font=font_med)
            draw.text((740, 20), f"Att: [{rl:+4.1f}, {pt:+4.1f}, {yw:+4.1f}] deg", fill=(226, 232, 240), font=font_med)

            px0, py0, px1, py1 = 1090, 14, 1260, 50
            draw.rounded_rectangle([px0, py0, px1, py1], radius=8, fill=bg)
            bb = draw.textbbox((0, 0), mode_lbl, font=font_badge)
            draw.text((px0 + (px1 - px0 - (bb[2] - bb[0])) // 2, py0 + (py1 - py0 - (bb[3] - bb[1])) // 2 - 2),
                      mode_lbl, fill=(255, 255, 255), font=font_badge)
            proc.stdin.write(img.tobytes())

        proc.stdin.close()
        proc.wait()

        fc = (
            f"[0:v]fps={OUT_FPS},"
            f"zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            f"tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,"
            f"scale={PANEL_W}:{PANEL_H}:flags=lanczos,format=yuv420p[vid_base];"
            f"[vid_base][2:v]overlay=x=16:y=16[vid_lbl];"
            f"[1:v]fps={OUT_FPS},format=yuv420p[hud];"
            f"[hud][vid_lbl]vstack=inputs=2[vout]"
        )
        cmd = [
            FFMPEG, "-y",
            "-i", mov_path,
            "-i", hud_mp4,
            "-i", lbl_png,
            "-filter_complex", fc,
            "-map", "[vout]",
            "-map", "0:a:0?",
            "-c:v", "libx264", "-preset", PRESET, "-crf", CRF,
            "-r", str(OUT_FPS), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k",
            "-movflags", "+faststart",
            out_mp4,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("FFMPEG 4-STAGE ERROR:\n", res.stderr[-1500:], file=sys.stderr)
            raise RuntimeError("ffmpeg failed for 4-stage video")

    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"  -> Saved {out_mp4} ({sz_mb:.1f} MB)", flush=True)
    return out_mp4


def build_test_folder(runs_dict: dict, stitched_dir: str, test_dir: str):
    """Assemble test/ with end-to-end 21-run compilation, individual runs, and 4-stage test."""
    os.makedirs(test_dir, exist_ok=True)
    ibvs_runs_dir = os.path.join(test_dir, "ibvs_runs")
    os.makedirs(ibvs_runs_dir, exist_ok=True)

    # Hard-link (or copy) all 21 individual stitched runs into test/ibvs_runs/
    for rid in range(1, 22):
        src = os.path.join(stitched_dir, f"run_{rid:02d}_stitched.mp4")
        dst = os.path.join(ibvs_runs_dir, f"run_{rid:02d}_stitched.mp4")
        if os.path.exists(src):
            if os.path.exists(dst):
                os.remove(dst)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    # Build end-to-end compilation of all 21 runs with 1.5s chapter cards
    e2e_mp4 = os.path.join(test_dir, "ibvs_all_21_runs_end_to_end.mp4")
    print("[End-to-End] Building 21-run compilation with chapter cards...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        concat_list = os.path.join(tmp, "concat.txt")
        entries = []
        for rid in range(1, 22):
            run_mp4 = os.path.join(stitched_dir, f"run_{rid:02d}_stitched.mp4")
            if not os.path.exists(run_mp4):
                continue
            _, _, meta = load_telemetry(runs_dict[rid]["run_dir"], runs_dict[rid]["pov_t_start"])
            card_mp4 = os.path.join(tmp, f"card_{rid:02d}.mp4")
            make_chapter_card_mp4(rid, meta, runs_dict[rid]["has_global"], card_mp4, dur_s=1.5)
            entries.append(card_mp4)
            entries.append(run_mp4)

        with open(concat_list, "w") as f:
            for e in entries:
                escaped = e.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        cmd = [
            FFMPEG, "-y",
            "-f", "concat", "-safe", "0", "-i", concat_list,
            "-c", "copy",
            "-movflags", "+faststart",
            e2e_mp4,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("FFMPEG CONCAT ERROR:\n", res.stderr[-1500:], file=sys.stderr)
            raise RuntimeError("ffmpeg concat failed")

    sz_mb = os.path.getsize(e2e_mp4) / (1024 * 1024)
    print(f"  -> Saved {e2e_mp4} ({sz_mb:.1f} MB)", flush=True)

    # Render 4-stage mission test video into test/
    four_stage_mp4 = os.path.join(test_dir, "four_stage_mission_test.mp4")
    render_four_stage_video(four_stage_mp4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, nargs="+", help="Run IDs to stitch (e.g. 1 2 3)")
    parser.add_argument("--all-21", action="store_true", help="Stitch all 21 runs (including POV-only 19 & 20)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs whose stitched MP4 already exists")
    parser.add_argument("--build-test-folder", action="store_true", help="Build test/ folder with e2e video & 4-stage video")
    parser.add_argument("--four-stage-only", action="store_true", help="Only render 4-stage video")
    parser.add_argument("--lag", type=float, default=None, help="Manual lag override (t_glob - t_pov)")
    args = parser.parse_args()

    runs_dict = discover_all_runs()

    if args.four_stage_only:
        os.makedirs(TEST_DIR, exist_ok=True)
        render_four_stage_video(os.path.join(TEST_DIR, "four_stage_mission_test.mp4"))
        return

    if args.all_21:
        target_ids = sorted(runs_dict.keys())
    elif args.runs:
        target_ids = [r for r in args.runs if r in runs_dict]
    else:
        target_ids = []

    summary = []
    for rid in target_ids:
        out_mp4 = os.path.join(STITCHED_DIR, f"run_{rid:02d}_stitched.mp4")
        if args.skip_existing and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 100000:
            print(f"[run_{rid:02d}] Skipping (already exists)", flush=True)
            continue
        info = stitch_run(runs_dict[rid], STITCHED_DIR, manual_lag=args.lag)
        summary.append(info)

    if summary:
        os.makedirs(STITCHED_DIR, exist_ok=True)
        with open(os.path.join(STITCHED_DIR, "sync_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    if args.build_test_folder:
        build_test_folder(runs_dict, STITCHED_DIR, TEST_DIR)


if __name__ == "__main__":
    main()
