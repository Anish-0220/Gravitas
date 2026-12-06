#!/usr/bin/env python3
"""
GRAVITAS Jetson Diagnostic Tool.
Run this script on the Jetson Orin Nano to verify every layer of the IBVS vision stack
and immediately isolate any camera, OpenCV, ArUco, or networking issue.

Usage on Jetson:
    python3 diagnose_jetson.py
"""

from __future__ import annotations

import socket
import sys
import time
from typing import Dict


class JetsonSystemDiagnostics:
    """Object-oriented multi-layer diagnostic suite for the Jetson Orin Nano IBVS stack."""

    def __init__(self, camera_device: int = 0, web_port: int = 8080):
        self.camera_device = int(camera_device)
        self.web_port = int(web_port)
        self.results: Dict[str, bool] = {}

    def check_python_env(self) -> bool:
        print("\n[1/6] Python Environment:")
        print(f"  Python executable: {sys.executable}")
        print(f"  Python version:    {sys.version.split()[0]}")
        print(f"  Platform:          {sys.platform}")
        self.results["python"] = True
        return True

    def check_opencv(self) -> bool:
        print("\n[2/6] OpenCV Configuration:")
        try:
            import cv2
            print(f"  OpenCV version:    {cv2.__version__}")
            print(f"  V4L2 backend:      {'AVAILABLE' if hasattr(cv2, 'CAP_V4L2') else 'MISSING'}")
            print(f"  GStreamer backend: {'AVAILABLE' if hasattr(cv2, 'CAP_GSTREAMER') else 'MISSING'}")
            self.results["opencv"] = True
            return True
        except Exception as e:
            print(f"  [FAIL] Cannot import cv2: {e}")
            self.results["opencv"] = False
            return False

    def check_aruco(self) -> bool:
        print("\n[3/6] ArUco Fiducial Tracking Engine:")
        aruco_ok = False
        try:
            import cv2
            if hasattr(cv2, "aruco"):
                print("  cv2.aruco module:  PRESENT")
                if hasattr(cv2.aruco, "getPredefinedDictionary"):
                    _ = cv2.aruco.getPredefinedDictionary(0)
                    print("  Dictionary loader: OK (getPredefinedDictionary)")
                elif hasattr(cv2.aruco, "Dictionary_get"):
                    _ = cv2.aruco.Dictionary_get(0)
                    print("  Dictionary loader: OK (Dictionary_get)")
                else:
                    print("  [WARN] No standard dictionary loader found.")

                if hasattr(cv2.aruco, "DetectorParameters_create"):
                    _ = cv2.aruco.DetectorParameters_create()
                    print("  Parameters engine: OK (DetectorParameters_create - OpenCV <= 4.6)")
                    aruco_ok = True
                elif hasattr(cv2.aruco, "DetectorParameters"):
                    _ = cv2.aruco.DetectorParameters()
                    print("  Parameters engine: OK (DetectorParameters - OpenCV >= 4.7)")
                    aruco_ok = True
                else:
                    print("  [WARN] No DetectorParameters factory found.")
            else:
                print("  [WARN] cv2.aruco is NOT compiled into this OpenCV build.")
        except Exception as e:
            print(f"  [FAIL] ArUco test raised: {e}")
        self.results["aruco"] = aruco_ok
        return aruco_ok

    def check_ibvs_nodes(self) -> bool:
        print("\n[4/6] IBVS Vision & Control Nodes:")
        try:
            import numpy as np
            from feature_detector import DockingTargetDetector
            from ibvs_controller_node import IBVSControllerNode

            cam_mat = np.array([
                [1108.5, 0.0, 640.0],
                [0.0, 1108.5, 360.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            dist = np.zeros((5, 1), dtype=np.float64)

            det = DockingTargetDetector(cam_mat, dist, target_type="circular", outer_size_m=0.10, inner_size_m=0.02)
            print("  DockingTargetDetector: INITIALIZED OK")

            ctrl = IBVSControllerNode(cam_mat, standoff_depth_m=0.065, outer_size_m=0.10, inner_size_m=0.02)
            ctrl.set_mode("IBVS_ACTIVE")
            print("  IBVSControllerNode:    INITIALIZED OK")

            dummy_frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
            res = det.detect(dummy_frame)
            print(f"  Synthetic frame detect: OK (detected={res['detected']})")
            self.results["ibvs_nodes"] = True
            return True
        except Exception as e:
            print(f"  [FAIL] Node check error: {e}")
            self.results["ibvs_nodes"] = False
            return False

    def check_camera(self) -> bool:
        print(f"\n[5/6] USB Camera Hardware (/dev/video{self.camera_device}):")
        try:
            import cv2
            backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
            cap = cv2.VideoCapture(self.camera_device, backend)
            if not cap.isOpened():
                print(f"  [FAIL] Cannot open /dev/video{self.camera_device}!")
                print("  Fix permissions: sudo chmod 666 /dev/video*")
                self.results["camera"] = False
                return False
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)

                act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                act_fps = cap.get(cv2.CAP_PROP_FPS)
                print(f"  Camera stream opened: {act_w}x{act_h} @ {act_fps:.1f} FPS")

                frames_ok = 0
                for _ in range(5):
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        frames_ok += 1
                    time.sleep(0.02)
                print(f"  Frame capture test:   {frames_ok}/5 frames read successfully")
                ok = frames_ok > 0
            finally:
                cap.release()
            self.results["camera"] = ok
            return ok
        except Exception as e:
            print(f"  [FAIL] Camera check raised: {e}")
            self.results["camera"] = False
            return False

    def check_http_port(self) -> bool:
        print(f"\n[6/6] HTTP Port {self.web_port} Check:")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", self.web_port))
            print(f"  Port {self.web_port}: AVAILABLE for streaming server")
            self.results["http_port"] = True
            return True
        except Exception as e:
            print(f"  Port {self.web_port} check note: {e}")
            self.results["http_port"] = False
            return False
        finally:
            sock.close()

    def run_all(self) -> Dict[str, bool]:
        """Run all 6 diagnostic layers and print summary."""
        print("=" * 70)
        print("  GRAVITAS JETSON ORIN NANO SYSTEM & IBVS DIAGNOSTIC SUITE")
        print("=" * 70)

        self.check_python_env()
        if not self.check_opencv():
            return self.results
        self.check_aruco()
        self.check_ibvs_nodes()
        self.check_camera()
        self.check_http_port()

        print("\n" + "=" * 70)
        print("  ALL DIAGNOSTIC CHECKS COMPLETE")
        print("=" * 70)
        print("\nNext step: Run the live IBVS verification web monitor:")
        print("  ./run_live_web.sh")
        print(f"Then open in your browser on Windows: http://192.168.55.1:{self.web_port}\n")
        return self.results


def main() -> int:
    suite = JetsonSystemDiagnostics()
    res = suite.run_all()
    return 0 if res.get("opencv", False) else 1


if __name__ == "__main__":
    sys.exit(main())
