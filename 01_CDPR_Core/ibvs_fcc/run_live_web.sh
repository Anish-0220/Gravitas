#!/usr/bin/env bash
# Live IBVS Verification Web Monitor on Jetson Orin Nano
# Streams interactive dashboard to http://192.168.55.1:8080

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==================================================================="
echo "  GRAVITAS Live IBVS Verification Monitor (HP w300 720p)"
echo "  Mission Dashboard: http://192.168.55.1:8080"
echo "==================================================================="

pkill -f "test_vision_ibvs_live.py" 2>/dev/null || true
pkill -f "main_fcc_runner.py" 2>/dev/null || true
pkill -f "stream_web.py" 2>/dev/null || true
sleep 0.3

# Ensure read/write access to video devices
sudo chmod 666 /dev/video* 2>/dev/null || chmod 666 /dev/video* 2>/dev/null || true

python3 test_vision_ibvs_live.py --control-law AXIS --web --port 8080 --width 1280 --height 720 --outer-size 100 --inner-size 20 --standoff 70 "$@"
