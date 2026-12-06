#!/usr/bin/env bash
# GRAVITAS Jetson Orin Nano Setup and Permission Configuration Script
# Run once after copying files to Jetson:
#   bash setup_jetson.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==================================================================="
echo "  GRAVITAS Jetson Orin Nano Environment Setup"
echo "==================================================================="
echo "User: $USER"
echo "Directory: $SCRIPT_DIR"
echo

# 1. Make all shell scripts executable
echo "[1/4] Making all .sh scripts executable..."
chmod +x *.sh 2>/dev/null || true
echo "  -> Executable permissions set."

# 2. Configure video and serial device permissions
echo "[2/4] Setting up hardware permissions (camera & serial)..."
if command -v sudo >/dev/null 2>&1; then
    sudo usermod -aG video,dialout "$USER" 2>/dev/null || true
    sudo chmod 666 /dev/video* 2>/dev/null || true
    sudo chmod 666 /dev/ttyTHS* /dev/ttyUSB* 2>/dev/null || true
    echo "  -> Hardware access permissions applied."
else
    chmod 666 /dev/video* 2>/dev/null || true
fi

# 3. Check video devices
echo "[3/4] Scanning for video devices..."
if ls /dev/video* 1>/dev/null 2>&1; then
    echo "  Available video devices:"
    ls -l /dev/video*
else
    echo "  [WARNING] No /dev/video* devices found! Please plug in the HP w300 USB camera."
fi

# 4. Check Python environment
echo "[4/4] Verifying Python 3 dependencies..."
python3 -c "
import sys
print(f'  Python: {sys.version.split()[0]}')
try:
    import cv2
    print(f'  OpenCV: {cv2.__version__}')
except ImportError:
    print('  [WARNING] OpenCV (cv2) not found! Run: sudo apt-get install -y python3-opencv')
try:
    import numpy as np
    print(f'  NumPy:  {np.__version__}')
except ImportError:
    print('  [WARNING] NumPy not found! Run: pip3 install numpy')
"

echo
echo "==================================================================="
echo "  Setup Complete! You can now run the FCC runner with:"
echo "    bash run_fcc_web.sh   (or   bash start_jetson.sh)"
echo "==================================================================="
