#!/usr/bin/env bash
# HP w300 Web Streaming Launcher on Jetson Orin Nano
# Streams directly to http://192.168.55.1:8080

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==================================================================="
echo "  HP w300 Web Video Streamer - Jetson Orin Nano"
echo "  Stream URL: http://192.168.55.1:8080"
echo "==================================================================="

pkill -f "stream_web.py" 2>/dev/null || true
pkill -f "main_fcc_runner.py" 2>/dev/null || true
sleep 0.3

# Ensure read/write access to video devices
sudo chmod 666 /dev/video* 2>/dev/null || chmod 666 /dev/video* 2>/dev/null || true

python3 stream_web.py --device 0 --width 1280 --height 720 --port 8080 "$@"
