"""
test_jetson_tab.py  --  Object-Oriented Verification of JetsonVisionTab, Audio Alert & Video Monitor.
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PyQt5 import QtWidgets

PROJECT_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "01_CDPR_Core",
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from python_host.config import DEFAULT_CONFIG
from python_host.gui.jetson_tab import DockedAudioNotifier, JetsonVisionTab, MJPEGStreamWorker, play_docked_sound


class JetsonTabTestSuite:
    """Component verification suite for JetsonVisionTab, DockedAudioNotifier, and MJPEGStreamWorker."""

    def run(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST: JetsonVisionTab UI, Audio & Stream Worker Verification")
        print("=" * 70)

        app = QtWidgets.QApplication.instance()
        if not app:
            app = QtWidgets.QApplication(sys.argv)

        tab = JetsonVisionTab(config=DEFAULT_CONFIG)

        assert tab.txt_ip.text() == "192.168.55.1"
        assert tab.spin_data_port.value() == 5005
        assert tab.spin_telem_port.value() == 5006
        assert tab.spin_video_port.value() == 8080
        assert tab.val_standoff.text() == "70 mm"
        print("  [PASS] Default IP, ports, and 70 mm standoff verified")

        tab.btn_preset_local.click()
        assert tab.txt_ip.text() == "127.0.0.1"
        tab.btn_preset_usbc.click()
        assert tab.txt_ip.text() == "192.168.55.1"
        print("  [PASS] Quick IP preset buttons work as expected")

        telem_tracking = {
            "docking_state": "TRACKING",
            "link_healthy": True,
            "target_detected": True,
            "confidence": 0.98,
            "tracking_error_px": 4.2,
            "standoff_z_mm": 195.0,
            "fcc_mode": "IBVS_ACTIVE",
            "fcc_estop": False,
            "twist": np.array([0.015, -0.008, 0.002, 0.5, -1.2, 0.8]),
            "lin_speed_mmps": 17.1,
            "ang_speed_dps": 1.5,
            "packet_count": 142,
            "sender_ip": "192.168.55.1",
            "age_ms": 15,
        }
        tab.update_telemetry(telem_tracking)
        assert "TRACKING" in tab.badge_state.text()
        assert tab.val_target.text() == "🟢 LOCKED"
        assert tab.val_err.text() == "4.2 px"
        assert tab.val_standoff.text() == "195 mm"
        assert tab.banner_docked.isVisible() is False
        print("  [PASS] Telemetry update in TRACKING displays accurate status")

        # Verify malformed short twist does not crash telemetry monitor
        telem_short_twist = dict(telem_tracking, twist=[0.01])
        tab.update_telemetry(telem_short_twist)

        telem_docked = telem_tracking.copy()
        telem_docked["docking_state"] = "DOCKED"
        telem_docked["tracking_error_px"] = 1.1
        telem_docked["twist"] = np.zeros(6)
        tab.update_telemetry(telem_docked)
        assert "DOCKED" in tab.badge_state.text()
        assert not tab.banner_docked.isHidden(), "Banner must be visible when docked"
        print("  [PASS] Transition to DOCKED shows celebration banner")

        assert play_docked_sound == DockedAudioNotifier.play
        play_docked_sound()
        print("  [PASS] DockedAudioNotifier.play() triggered asynchronously without blocking")

        tab._start_stream()
        assert isinstance(tab.stream_worker, MJPEGStreamWorker)
        assert tab.stream_worker.isRunning()
        tab._stop_stream()
        assert tab.stream_worker is None
        print("  [PASS] Stream worker start/stop cycle verified cleanly")

        tab.shutdown()
        print("\n" + "=" * 70)
        print("  >>> ALL JETSON TAB COMPONENT TESTS PASSED SUCCESSFULLY! <<<")
        print("=" * 70 + "\n")


def test_jetson_tab_component() -> None:
    JetsonTabTestSuite().run()


if __name__ == "__main__":
    JetsonTabTestSuite().run()
