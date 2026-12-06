"""
test_diagnostic_buttons.py -- Object-Oriented Verification Suite for Diagnostic Centre Batch Controls.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Ensure offscreen Qt platform
os.environ["QT_QPA_PLATFORM"] = "offscreen"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent / "01_CDPR_Core"
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from PyQt5 import QtWidgets
from python_host.gui.dashboard import Dashboard


class DiagnosticButtonsTestSuite:
    """Verification suite for upper/lower motor spooling and stop controls in DiagnosticTab."""

    def run(self) -> None:
        print("=" * 70)
        print("  TEST: Diagnostic Centre Upper & Lower Motor Spooling Buttons")
        print("=" * 70)

        _ = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        dash = Dashboard()
        diag = dash.diag_tab

        assert hasattr(diag, "btn_spin_all"), "Missing btn_spin_all on diag_tab"
        assert hasattr(diag, "btn_spin_upper"), "Missing btn_spin_upper on diag_tab"
        assert hasattr(diag, "btn_spin_lower"), "Missing btn_spin_lower on diag_tab"
        assert dash.btn_spin_all is diag.btn_spin_all
        assert dash.btn_spin_upper is diag.btn_spin_upper
        assert dash.btn_spin_lower is diag.btn_spin_lower
        print("[PASS] Test 1: Button existence and Dashboard aliases verified.")

        assert diag.combo_all_dir.currentIndex() == 0
        assert "Spool In" in diag.btn_spin_all.text()
        assert "Spool In Upper" in diag.btn_spin_upper.text()
        assert "Spool In Lower" in diag.btn_spin_lower.text()
        print("[PASS] Test 2: Initial Spool In button labels verified.")

        diag.combo_all_dir.setCurrentIndex(1)
        assert "Spool Out" in diag.btn_spin_all.text()
        assert "Spool Out Upper" in diag.btn_spin_upper.text()
        assert "Spool Out Lower" in diag.btn_spin_lower.text()
        print("[PASS] Test 3: Dynamic label update on direction toggle verified.")

        diag.combo_all_dir.setCurrentIndex(0)
        diag.spin_all_duty.setValue(2800)

        emitted = []
        dash.raw_command_requested.connect(lambda cmd: emitted.append(cmd))

        dash.btn_spin_upper.click()
        assert emitted == ["M1:F:2800", "M2:F:2800", "M5:F:2800", "M6:F:2800"]
        print(f"[PASS] Test 4: Upper motors command emission (Pull In): {emitted}")
        emitted.clear()

        dash.btn_spin_lower.click()
        assert emitted == ["M3:F:2800", "M4:F:2800", "M7:F:2800", "M8:F:2800"]
        print(f"[PASS] Test 5: Lower motors command emission (Pull In): {emitted}")
        emitted.clear()

        diag.combo_all_dir.setCurrentIndex(1)
        diag.spin_all_duty.setValue(1500)

        dash.btn_spin_upper.click()
        assert emitted == ["M1:R:1500", "M2:R:1500", "M5:R:1500", "M6:R:1500"]
        print(f"[PASS] Test 6a: Upper motors command emission (Spool Out): {emitted}")
        emitted.clear()

        dash.btn_spin_lower.click()
        assert emitted == ["M3:R:1500", "M4:R:1500", "M7:R:1500", "M8:R:1500"]
        print(f"[PASS] Test 6b: Lower motors command emission (Spool Out): {emitted}")
        emitted.clear()

        diag._on_stop_upper()
        assert emitted == ["M1:0", "M2:0", "M5:0", "M6:0"]
        print(f"[PASS] Test 7a: Stop Upper command emission: {emitted}")
        emitted.clear()

        diag._on_stop_lower()
        assert emitted == ["M3:0", "M4:0", "M7:0", "M8:0"]
        print(f"[PASS] Test 7b: Stop Lower command emission: {emitted}")
        emitted.clear()

        dash.diag_tab.btn_stop_all.click()
        assert emitted == ["STOP"]
        print(f"[PASS] Test 8: STOP ALL button emission: {emitted}")
        emitted.clear()

        print("\n>>> ALL 8 DIAGNOSTIC BATCH CONTROL TESTS PASSED SUCCESSFULLY! <<<\n")


def test_diagnostic_buttons() -> None:
    DiagnosticButtonsTestSuite().run()


if __name__ == "__main__":
    DiagnosticButtonsTestSuite().run()
