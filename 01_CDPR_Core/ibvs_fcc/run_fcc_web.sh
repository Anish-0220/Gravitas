#!/usr/bin/env bash
# GRAVITAS FCC Autonomous Flight Control Computer with Live Web Monitor
# Streams FCC flight HUD to http://192.168.55.1:8080

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==================================================================="
echo "  GRAVITAS FCC Autonomous Docking Flight Runner"
echo "  Live Web HUD: http://192.168.55.1:8080"
echo "==================================================================="

# Kill any stale python processes holding the camera or sockets
pkill -INT -f "main_fcc_runner.py" 2>/dev/null || true
pkill -INT -f "stream_web.py" 2>/dev/null || true
sleep 0.5
pkill -9 -f "main_fcc_runner.py" 2>/dev/null || true
sudo fuser -k /dev/video0 2>/dev/null || true
sleep 0.5

# Ensure read/write access to video and serial devices
sudo chmod 666 /dev/video* 2>/dev/null || chmod 666 /dev/video* 2>/dev/null || true
sudo chmod 666 /dev/ttyTHS* /dev/ttyUSB* 2>/dev/null || true

# Connects to Host PC at 192.168.55.100 (Windows RNDIS interface over USB-C)
python3 main_fcc_runner.py --control-law AXIS --web --web-port 8080 --width 1280 --height 720 --host-ip 192.168.55.100 "$@"
