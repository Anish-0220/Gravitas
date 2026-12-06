#!/usr/bin/env bash
# Quick 1-command launcher for Jetson Orin Nano
cd "$(dirname "$0")"

# Permissions
chmod +x *.sh 2>/dev/null || true
sudo chmod 666 /dev/video* 2>/dev/null || chmod 666 /dev/video* 2>/dev/null || true

# Kill stale instances
pkill -f "main_fcc_runner.py" 2>/dev/null || true
sleep 0.3

echo "==================================================================="
echo "  Starting GRAVITAS FCC on Jetson Orin Nano"
echo "  Web HUD: http://192.168.55.1:8080"
echo "==================================================================="
python3 main_fcc_runner.py --control-law AXIS --web --web-port 8080 --host-ip 192.168.55.100 "$@"
