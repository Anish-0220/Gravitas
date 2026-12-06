"""
gui  –  PyQt5 & pyqtgraph Operator Dashboard and 3D Visualization Widgets.
"""

from python_host.gui.dashboard import (
    UITheme,
    CDPRViewport,
    TensionGaugeWidget,
    TensionMonitorPanel,
    SetpointPanel,
    TrajectoryControlPanel,
    ActuatorStatusPanel,
    SystemStatusPanel,
    Dashboard,
)

from python_host.gui.jetson_tab import JetsonVisionTab

__all__ = [
    "UITheme",
    "CDPRViewport",
    "TensionGaugeWidget",
    "TensionMonitorPanel",
    "SetpointPanel",
    "TrajectoryControlPanel",
    "ActuatorStatusPanel",
    "SystemStatusPanel",
    "Dashboard",
    "JetsonVisionTab",
]
