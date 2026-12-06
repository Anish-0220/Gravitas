"""
HP w300 Web Streaming Server for NVIDIA Jetson Orin Nano.

Object-oriented MJPEG streamer wrapping ThreadedCamera and WebStreamServer so
multiple browser clients share a single thread-safe capture pipeline without
concurrent cv2.VideoCapture.read() race conditions.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Sequence

try:
    from camera_stream import ThreadedCamera, WebStreamServer
except ImportError:
    from fcc_jetson.camera_stream import ThreadedCamera, WebStreamServer


class CameraWebStreamer:
    """Thread-safe MJPEG camera streamer supporting multiple concurrent browser clients."""

    def __init__(
        self,
        device_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        port: int = 8080,
        flip_180: bool = False,
        jpeg_quality: int = 80,
    ):
        self.device_id = int(device_id)
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1, int(fps))
        self.port = int(port)
        self.flip_180 = bool(flip_180)
        self.jpeg_quality = int(jpeg_quality)

        self.camera: Optional[ThreadedCamera] = None
        self.server: Optional[WebStreamServer] = None
        self.running: bool = False

    def start(self) -> bool:
        """Open camera capture thread and launch HTTP MJPEG streaming server."""
        print("=" * 65)
        print("HP w300 Web Streaming Server - NVIDIA Jetson Orin Nano")
        print("=" * 65)
        print(f"Connecting to Camera Device: /dev/video{self.device_id}")
        print(f"Requested Format: {self.width}x{self.height} @ {self.fps} FPS (MJPG)")
        print("=" * 65)

        self.camera = ThreadedCamera(
            device_id=self.device_id,
            width=self.width,
            height=self.height,
            fps=self.fps,
            calibration_file=None,
            flip_180=self.flip_180,
        )
        if not self.camera.start():
            print(f"\n[ERROR] Could not open camera device /dev/video{self.device_id}!")
            print("Troubleshooting steps:")
            print(" 1. Verify USB connection: ls -l /dev/video*")
            print(" 2. Grant permissions: sudo chmod 666 /dev/video*")
            print(" 3. Check if another process is using the camera: fuser -v /dev/video*")
            return False

        self.server = WebStreamServer(
            host="0.0.0.0",
            port=self.port,
            title="HP w300 Live Camera Stream",
        )
        if not self.server.start():
            self.camera.stop()
            self.camera = None
            return False

        self.running = True
        return True

    def serve_forever(self) -> int:
        """Continuously push latest camera frames to the web server until interrupted."""
        if not self.start():
            return 1

        assert self.camera is not None
        assert self.server is not None

        frame_interval = 1.0 / float(self.fps)
        last_ts = 0.0
        try:
            while self.running:
                t0 = time.time()
                ret, frame, ts = self.camera.read()
                if ret and frame is not None and ts != last_ts:
                    last_ts = ts
                    self.server.update_frame(frame, quality=self.jpeg_quality)
                elapsed = time.time() - t0
                time.sleep(max(0.002, frame_interval - elapsed))
        except KeyboardInterrupt:
            print("\n[Server] Shutting down...")
        finally:
            self.stop()
        return 0

    def stop(self) -> None:
        """Stop HTTP server and release camera hardware safely."""
        self.running = False
        if self.server is not None:
            self.server.stop()
            self.server = None
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        print("[Server] Camera released and server stopped.")

    @staticmethod
    def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="HP w300 Web Streaming Server on Jetson Orin Nano"
        )
        parser.add_argument("--device", type=int, default=0, help="Camera device index (default: 0)")
        parser.add_argument("--width", type=int, default=1280, help="Capture width in pixels (default: 1280)")
        parser.add_argument("--height", type=int, default=720, help="Capture height in pixels (default: 720)")
        parser.add_argument("--fps", type=int, default=30, help="Target framerate (default: 30)")
        parser.add_argument("--port", "--web-port", type=int, default=8080, help="HTTP server port (default: 8080)")
        parser.add_argument("--flip-180", action="store_true", default=False, help="Rotate video 180 deg")
        return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = CameraWebStreamer.build_arg_parser().parse_args(argv)
    streamer = CameraWebStreamer(
        device_id=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
        port=args.port,
        flip_180=args.flip_180,
    )
    return streamer.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
