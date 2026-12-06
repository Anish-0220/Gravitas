"""
Interactive Camera Calibration Utility for USB Webcam on Jetson Orin Nano.

Object-oriented architecture:
  - CalibrationPreviewServer : Headless MJPEG web preview server for SSH/Jetson use.
  - CameraCalibrator         : Checkerboard acquisition, subpixel corner refinement,
                               intrinsic calibration solver, and NPZ export.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import sys
import threading
import time
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class CalibrationPreviewServer:
    """Headless MJPEG preview HTTP server with manual click-to-capture controls."""

    def __init__(self, port: int = 8080, manual_mode: bool = True):
        self.port = int(port)
        self.manual_mode = bool(manual_mode)
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._running: bool = False
        self._server: Optional[_ReusableThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._capture_requested: bool = False
        self._undo_requested: bool = False
        self._finish_requested: bool = False
        self._status: dict = {
            "found": False,
            "samples": 0,
            "target": 20,
            "message": "Waiting for camera...",
        }

    def update_frame(self, frame: np.ndarray, quality: int = 70) -> None:
        """Downscale and encode a preview frame for connected browsers."""
        stream_frame = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA)
        ok_jpg, buf = cv2.imencode(".jpg", stream_frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok_jpg:
            with self._lock:
                self._latest_jpeg = buf.tobytes()

    def update_status(self, found: bool, samples: int, target: int, message: str = "") -> None:
        with self._lock:
            self._status = {
                "found": bool(found),
                "samples": int(samples),
                "target": int(target),
                "message": str(message),
            }

    def consume_actions(self) -> Tuple[bool, bool, bool]:
        with self._lock:
            cap = self._capture_requested
            undo = self._undo_requested
            fin = self._finish_requested
            self._capture_requested = False
            self._undo_requested = False
            self._finish_requested = False
            return cap, undo, fin

    def start(self) -> None:
        """Start the calibration preview server in a daemon thread."""
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send_json(self, payload: dict) -> None:
                import json as _json
                body = _json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path == "/capture":
                    with outer._lock:
                        outer._capture_requested = True
                    self._send_json({"ok": True})
                elif self.path == "/undo":
                    with outer._lock:
                        outer._undo_requested = True
                    self._send_json({"ok": True})
                elif self.path == "/finish":
                    with outer._lock:
                        outer._finish_requested = True
                    self._send_json({"ok": True})
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_GET(self):
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while outer._running:
                            with outer._lock:
                                jpg = outer._latest_jpeg
                            if jpg is not None:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                                )
                            time.sleep(0.05)
                    except Exception:
                        pass
                elif self.path == "/status":
                    with outer._lock:
                        st = dict(outer._status)
                    self._send_json(st)
                else:
                    html = (
                        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                        "<title>GRAVITAS Camera Calibration</title>"
                        "<style>"
                        "body{background:#0f172a;color:#f1f5f9;font-family:sans-serif;text-align:center;margin:16px;}"
                        "img{max-width:92%;border:3px solid #334155;border-radius:8px;}"
                        ".bar{margin:14px auto;display:flex;justify-content:center;gap:12px;flex-wrap:wrap;}"
                        "button{padding:12px 22px;font-size:16px;font-weight:700;border:none;border-radius:8px;cursor:pointer;}"
                        "#btnCap{background:#16a34a;color:#fff;} #btnCap:disabled{background:#475569;cursor:not-allowed;}"
                        "#btnUndo{background:#d97706;color:#fff;}"
                        "#btnFin{background:#2563eb;color:#fff;} #btnFin:disabled{background:#475569;cursor:not-allowed;}"
                        ".pill{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:700;margin:6px;}"
                        ".ok{background:#14532d;color:#86efac;} .bad{background:#7f1d1d;color:#fca5a5;}"
                        "</style></head><body>"
                        "<h2>GRAVITAS Camera Calibration (Manual Capture)</h2>"
                        "<div><span id='pill' class='pill bad'>Looking for checkerboard...</span>"
                        "<span id='cnt' class='pill' style='background:#1e293b'>Samples: 0 / 20</span></div>"
                        "<div class='bar'>"
                        "<button id='btnCap' onclick='doAct(\"/capture\")'>Capture Image (SPACE)</button>"
                        "<button id='btnUndo' onclick='doAct(\"/undo\")'>Undo Last</button>"
                        "<button id='btnFin' onclick='doAct(\"/finish\")' disabled>Finish &amp; Calibrate (need >= 10)</button>"
                        "</div>"
                        "<div id='msg' style='min-height:22px;color:#38bdf8;font-weight:600;margin-bottom:8px;'></div>"
                        "<img src='/stream'/>"
                        "<script>"
                        "async function doAct(p){await fetch(p,{method:'POST'}); poll();}"
                        "async function poll(){"
                        " try{const r=await fetch('/status'); const s=await r.json();"
                        " const pill=document.getElementById('pill');"
                        " pill.textContent=s.found?'Checkerboard DETECTED':'Looking for checkerboard...';"
                        " pill.className='pill '+(s.found?'ok':'bad');"
                        " document.getElementById('cnt').textContent='Samples: '+s.samples+' / '+s.target;"
                        " document.getElementById('btnCap').disabled=!s.found;"
                        " const bf=document.getElementById('btnFin');"
                        " bf.disabled=(s.samples<10);"
                        " bf.textContent=(s.samples>=10)?'Finish & Calibrate ('+s.samples+' samples)':'Finish & Calibrate (need >= 10)';"
                        " document.getElementById('msg').textContent=s.message||'';"
                        " }catch(e){}"
                        "}"
                        "document.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();const b=document.getElementById('btnCap');if(!b.disabled)doAct('/capture');}});"
                        "setInterval(poll,250); poll();"
                        "</script></body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)

        self._running = True
        self._server = _ReusableThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Shutdown server and close listening socket cleanly."""
        self._running = False
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None


class CameraCalibrator:
    """
    Calibrates the HP w300 webcam at native 1280x720 @ 30 FPS MJPG.
    Captures checkerboard images, computes intrinsic matrix (fx, fy, cx, cy) and
    distortion coefficients (k1, k2, p1, p2, k3), and exports to camera_calibration.npz.
    """

    def __init__(
        self,
        device_id: int = 0,
        width: int = 1280,
        height: int = 720,
        checkerboard_rows: int = 6,
        checkerboard_cols: int = 9,
        square_size_mm: float = 25.0,
        output_file: str = "camera_calibration.npz",
        target_samples: int = 20,
        headless: bool = False,
        web_port: int = 8080,
        auto_capture: bool = False,
    ):
        self.device_id = int(device_id)
        self.width = int(width)
        self.height = int(height)
        self.checkerboard_rows = int(checkerboard_rows)
        self.checkerboard_cols = int(checkerboard_cols)
        self.square_size_mm = float(square_size_mm)
        self.output_file = str(output_file)
        self.target_samples = int(target_samples)
        self.use_headless = bool(
            headless or (sys.platform.startswith("linux") and not os.environ.get("DISPLAY"))
        )
        self.web_port = int(web_port)
        self.auto_capture = bool(auto_capture)

        self.pattern_size: Tuple[int, int] = (self.checkerboard_cols, self.checkerboard_rows)
        self.objp = np.zeros((self.checkerboard_rows * self.checkerboard_cols, 3), np.float32)
        self.objp[:, :2] = (
            np.mgrid[0:self.checkerboard_cols, 0:self.checkerboard_rows].T.reshape(-1, 2)
            * (self.square_size_mm / 1000.0)
        )

    def _print_banner(self) -> None:
        print("=" * 65)
        print(f"HP w300 CAMERA CALIBRATION UTILITY ({self.width}x{self.height})")
        print("=" * 65)
        print(
            f"Target: {self.checkerboard_cols}x{self.checkerboard_rows} inner corners, "
            f"{self.square_size_mm} mm square size"
        )
        print(f"Camera Format: {self.width}x{self.height} MJPG")
        if self.use_headless:
            print(f"[Headless Mode] Streaming live preview at http://192.168.55.1:{self.web_port}")
            print("Instructions:")
            if self.auto_capture:
                print(" - Auto-capture ON: samples auto-capture every 1.5 s when moved to a new pose.")
            else:
                print(" - MANUAL CAPTURE ON: open the browser link and click [Capture Image] or press [SPACE].")
                print(" - Use [Undo Last] to discard a blurry shot, and [Finish & Calibrate] anytime after >= 10 samples.")
            print(" - Move the board to different distances, angles, and edges of the frame.")
            print(f" - Target: {self.target_samples} samples.")
        else:
            print("Instructions:")
            print(" - Press [SPACE] to capture a calibration sample when corners are drawn.")
            print(" - Move the board to different distances, angles, and edges of the frame.")
            print(f" - Collect at least {self.target_samples} samples.")
            print(" - Press [ESC] or [Q] to finish and calculate calibration.")
        print("=" * 65)

    def _compute_and_save(
        self,
        obj_points: list,
        img_points: list,
        image_size: Tuple[int, int],
    ) -> Optional[float]:
        print("\nComputing camera calibration...")
        ret, cam_mat, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, image_size, None, None
        )

        total_error = 0.0
        for i in range(len(obj_points)):
            img_points2, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], cam_mat, dist)
            error = cv2.norm(img_points[i], img_points2, cv2.NORM_L2) / len(img_points2)
            total_error += error
        mean_error = total_error / max(1, len(obj_points))

        print("\n" + "=" * 60)
        print("CALIBRATION RESULTS:")
        print("=" * 60)
        print(f"Overall RMS Reprojection Error: {ret:.4f} pixels")
        print(f"Mean Reprojection Error:       {mean_error:.4f} pixels")
        print(f"Focal Length fx: {cam_mat[0, 0]:.2f} px, fy: {cam_mat[1, 1]:.2f} px")
        print(f"Principal Point cx: {cam_mat[0, 2]:.2f} px, cy: {cam_mat[1, 2]:.2f} px")
        print(f"Distortion Coefficients [k1, k2, p1, p2, k3]:\n  {dist.ravel()}")
        print("=" * 60)

        np.savez(self.output_file, camera_matrix=cam_mat, dist_coeffs=dist, rms_error=ret)
        print(f"[Calib] Saved calibration parameters to: {os.path.abspath(self.output_file)}")
        return float(ret)

    def run(self) -> Optional[float]:
        """Run interactive or headless calibration capture and solve intrinsics."""
        self._print_banner()
        obj_points = []
        img_points = []

        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.device_id, backend)
        if not cap.isOpened():
            print(f"Error: Cannot open video device {self.device_id}")
            return None

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.width
        act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.height
        image_size: Tuple[int, int] = (act_w, act_h)
        print(f"[Camera] Streaming active at: {act_w}x{act_h}")

        sample_count = 0
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        preview_server = CalibrationPreviewServer(self.web_port, manual_mode=not self.auto_capture) if self.use_headless else None
        if preview_server is not None:
            preview_server.start()

        last_cap_time = 0.0
        last_cap_corners = None
        status_msg = "Hold checkerboard steady and click Capture Image (or press SPACE)."
        flash_until = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                image_size = (gray.shape[1], gray.shape[0])
                display_frame = frame.copy()

                scale = 0.5
                gray_small = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                found, corners_small = cv2.findChessboardCorners(
                    gray_small,
                    self.pattern_size,
                    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE,
                )

                corners_subpix = None
                if found:
                    corners = corners_small / scale
                    corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                    cv2.drawChessboardCorners(display_frame, self.pattern_size, corners_subpix, found)

                # Rotate preview 180 deg to match upside-down mount while solving in raw sensor frame
                display_frame = cv2.rotate(display_frame, cv2.ROTATE_180)
                if found:
                    if self.use_headless:
                        msg = "Auto-capturing..." if self.auto_capture else "DETECTED! Click Capture or press [SPACE]"
                    else:
                        msg = "Ready! Press [SPACE] to capture"
                    cv2.putText(display_frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                else:
                    cv2.putText(
                        display_frame, "Looking for checkerboard...", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                    )

                cv2.putText(
                    display_frame, f"Samples captured: {sample_count} / {self.target_samples}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2,
                )

                if self.use_headless:
                    now = time.time()
                    cap_req, undo_req, fin_req = (
                        preview_server.consume_actions() if preview_server is not None else (False, False, False)
                    )
                    if undo_req and sample_count > 0:
                        obj_points.pop()
                        img_points.pop()
                        sample_count -= 1
                        status_msg = f"Removed last sample. Now at {sample_count} / {self.target_samples}."
                        print(f"[Calib] {status_msg}")
                    if fin_req:
                        if sample_count >= 10:
                            status_msg = f"Finishing calibration with {sample_count} samples..."
                            if preview_server is not None:
                                preview_server.update_status(found, sample_count, self.target_samples, status_msg)
                            break
                        else:
                            status_msg = f"Need at least 10 samples before finishing (have {sample_count})."
                    if self.auto_capture:
                        if found and corners_subpix is not None and (now - last_cap_time) >= 1.5:
                            moved = (
                                last_cap_corners is None
                                or float(np.mean(np.linalg.norm(corners_subpix - last_cap_corners, axis=2))) > 25.0
                            )
                            if moved:
                                obj_points.append(self.objp)
                                img_points.append(corners_subpix)
                                last_cap_corners = corners_subpix.copy()
                                last_cap_time = now
                                sample_count += 1
                                status_msg = f"Auto-captured sample #{sample_count} / {self.target_samples}"
                                flash_until = now + 0.25
                                print(f"[Calib] {status_msg}")
                    else:
                        if cap_req:
                            if found and corners_subpix is not None:
                                obj_points.append(self.objp)
                                img_points.append(corners_subpix)
                                sample_count += 1
                                status_msg = f"Captured sample #{sample_count} / {self.target_samples}!"
                                flash_until = now + 0.25
                                print(f"[Calib] {status_msg}")
                            else:
                                status_msg = "Checkerboard not detected in frame -- hold steady and retry."
                    if now < flash_until:
                        cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1] - 1, display_frame.shape[0] - 1), (0, 255, 0), 18)
                    if preview_server is not None:
                        preview_server.update_frame(display_frame)
                        preview_server.update_status(found, sample_count, self.target_samples, status_msg)
                    if sample_count >= self.target_samples:
                        break
                    time.sleep(0.01)
                else:
                    cv2.imshow("Camera Calibration", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 32 and found and corners_subpix is not None:
                        obj_points.append(self.objp)
                        img_points.append(corners_subpix)
                        sample_count += 1
                        print(f"[Calib] Captured sample #{sample_count} / {self.target_samples}")
                        cv2.imshow("Camera Calibration", 255 - display_frame)
                        cv2.waitKey(80)
                    elif key in (27, ord("q")) or sample_count >= self.target_samples:
                        break
        except KeyboardInterrupt:
            print("\n[Calib] Interrupted by user, computing with collected samples...")
        finally:
            cap.release()
            if preview_server is not None:
                preview_server.stop()
            if not self.use_headless:
                cv2.destroyAllWindows()

        if sample_count < 10:
            print(f"[Calib] Warning: Only {sample_count} samples collected (recommend >= 15). Calibration aborted.")
            return None

        return self._compute_and_save(obj_points, img_points, image_size)

    @classmethod
    def from_cli(cls, argv: Optional[Sequence[str]] = None) -> "CameraCalibrator":
        parser = argparse.ArgumentParser(description="Calibrate HP w300 USB Webcam for Jetson Orin Nano")
        parser.add_argument("--device", type=int, default=0, help="V4L2 Video Device ID (default: 0)")
        parser.add_argument("--width", type=int, default=1280, help="Resolution width in pixels (default: 1280)")
        parser.add_argument("--height", type=int, default=720, help="Resolution height in pixels (default: 720)")
        parser.add_argument("--rows", type=int, default=6, help="Checkerboard inner rows")
        parser.add_argument("--cols", type=int, default=9, help="Checkerboard inner columns")
        parser.add_argument("--square", type=float, default=25.0, help="Square dimension in mm")
        parser.add_argument("--out", type=str, default="camera_calibration.npz", help="Output calibration file")
        parser.add_argument("--samples", type=int, default=20, help="Target number of samples (default: 20)")
        parser.add_argument("--headless", action="store_true", help="Force headless web-stream mode")
        parser.add_argument("--auto", action="store_true", help="Enable automatic capture in headless mode (default is manual click)")
        parser.add_argument("--web-port", type=int, default=8080, help="Web preview port in headless mode (default: 8080)")
        args = parser.parse_args(argv)
        return cls(
            device_id=args.device,
            width=args.width,
            height=args.height,
            checkerboard_rows=args.rows,
            checkerboard_cols=args.cols,
            square_size_mm=args.square,
            output_file=args.out,
            target_samples=args.samples,
            headless=args.headless,
            web_port=args.web_port,
            auto_capture=args.auto,
        )


def calibrate_camera(
    device_id: int = 0,
    width: int = 1280,
    height: int = 720,
    checkerboard_rows: int = 6,
    checkerboard_cols: int = 9,
    square_size_mm: float = 25.0,
    output_file: str = "camera_calibration.npz",
    target_samples: int = 20,
    headless: bool = False,
    web_port: int = 8080,
) -> Optional[float]:
    """Backward-compatible wrapper invoking CameraCalibrator.run()."""
    calibrator = CameraCalibrator(
        device_id=device_id,
        width=width,
        height=height,
        checkerboard_rows=checkerboard_rows,
        checkerboard_cols=checkerboard_cols,
        square_size_mm=square_size_mm,
        output_file=output_file,
        target_samples=target_samples,
        headless=headless,
        web_port=web_port,
    )
    return calibrator.run()


if __name__ == "__main__":
    CameraCalibrator.from_cli().run()
