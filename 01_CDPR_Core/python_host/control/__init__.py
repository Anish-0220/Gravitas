"""
control  –  CDPR Kinematics, Actuator Modeling, Trajectory Planning, LQR Control, and Simulation.
"""

from python_host.control.kinematics import (
    CDPRKinematics,
    euler_to_rotation_matrix,
    rotation_matrix_to_euler,
    euler_rate_matrix,
    compute_cable_vectors,
    compute_structure_matrix,
    compute_geometric_lengths,
)
from python_host.control.actuator_mapping import (
    ActuatorModel,
    tensions_to_motor_lengths,
    motor_lengths_to_encoder_ticks,
    encoder_ticks_to_lengths,
    compute_actual_tensions,
    compute_target_cable_lengths,
)
from python_host.control.trajectory import (
    BaseTrajectory,
    HoverTrajectory,
    HomingCalibrationTrajectory,
    ReturnToFloorLandingTrajectory,
    AttitudeValidationTrajectory,
    FourStageMissionTrajectory,
    PointToPointTrajectory,
    TrajectoryManager,
)
from python_host.control.lqr_controller import (
    PrestressSolver,
    LQRController,
)
from python_host.control.simulation import CDPRPlantSimulator
from python_host.control.gamepad_controller import (
    GamepadState,
    GamepadController,
)
from python_host.control.ibvs_bridge_adapter import (
    IBVSBridgeAdapter,
    DockingState,
)

__all__ = [
    "CDPRKinematics",
    "euler_to_rotation_matrix",
    "rotation_matrix_to_euler",
    "euler_rate_matrix",
    "compute_cable_vectors",
    "compute_structure_matrix",
    "compute_geometric_lengths",
    "ActuatorModel",
    "tensions_to_motor_lengths",
    "motor_lengths_to_encoder_ticks",
    "encoder_ticks_to_lengths",
    "compute_actual_tensions",
    "compute_target_cable_lengths",
    "BaseTrajectory",
    "HoverTrajectory",
    "HomingCalibrationTrajectory",
    "ReturnToFloorLandingTrajectory",
    "AttitudeValidationTrajectory",
    "FourStageMissionTrajectory",
    "PointToPointTrajectory",
    "TrajectoryManager",

    "PrestressSolver",
    "LQRController",
    "CDPRPlantSimulator",
    "GamepadState",
    "GamepadController",
    "IBVSBridgeAdapter",
    "DockingState",
]


