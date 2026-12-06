"""
gamepad_controller.py  –  Object-Oriented Dual-Joystick & Gamepad Subsystem for the CDPR.

Provides:
    • GamepadState       -- Immutable snapshot of normalized joystick axes, triggers, and buttons.
    • GamepadController  -- Real-time hardware joystick polling via SDL_GameController / Pygame,
                            deadzone conditioning, progressive response curves, 6-DOF velocity
                            integration, workspace boundary clamping, and safety event dispatching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Callable, Dict, Any
import os
import sys
import numpy as np

# Hide pygame prompt banner
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
try:
    import pygame
    PYGAME_AVAILABLE = True
    try:
        import pygame._sdl2.controller as sdl2_controller
        SDL2_CONTROLLER_AVAILABLE = True
    except ImportError:
        sdl2_controller = None
        SDL2_CONTROLLER_AVAILABLE = False
except ImportError:
    pygame = None
    sdl2_controller = None
    PYGAME_AVAILABLE = False
    SDL2_CONTROLLER_AVAILABLE = False

from python_host.config import CDPRConfig, DEFAULT_CONFIG


@dataclass
class GamepadState:
    """
    Normalized instantaneous snapshot of gamepad inputs.
    All axes are conditioned in range [-1.0, 1.0].
    """
    is_connected: bool = False
    device_name: str = "None"
    num_axes: int = 0
    num_buttons: int = 0

    # ── Left Stick (Translation X & Y) ───────────────────────────────────────
    left_stick_x: float = 0.0     # Horizontal: -1.0 (Left) to +1.0 (Right) -> End-Effector X
    left_stick_y: float = 0.0     # Vertical:   +1.0 (Forward) to -1.0 (Backward) -> End-Effector Y

    # ── Right Stick (Z Altitude & Yaw Rotation) ──────────────────────────────
    right_stick_x: float = 0.0    # Horizontal: -1.0 (Left/CCW) to +1.0 (Right/CW) -> End-Effector Yaw
    right_stick_y: float = 0.0    # Vertical:   +1.0 (Up) to -1.0 (Down) -> End-Effector Z

    # ── Analog Triggers (0.0 to 1.0) ─────────────────────────────────────────
    trigger_left: float = 0.0     # LT / L2
    trigger_right: float = 0.0    # RT / R2

    # ── Directional Pad (Hats) ───────────────────────────────────────────────
    dpad_x: int = 0               # -1 (Left), 0 (Center), +1 (Right) -> Roll tilt
    dpad_y: int = 0               # -1 (Down), 0 (Center), +1 (Up)    -> Pitch tilt

    # ── Primary Action Buttons ───────────────────────────────────────────────
    btn_a: bool = False           # A / Cross     (Reset to Origin)
    btn_b: bool = False           # B / Circle    (Emergency Stop / ESTOP)
    btn_x: bool = False           # X / Square    (Hold Position / Sync)
    btn_y: bool = False           # Y / Triangle  (Toggle Autonomous Mission)

    # ── Shoulder Bumpers ─────────────────────────────────────────────────────
    btn_lb: bool = False          # Left Bumper   (Precision creep mode: 0.25x speed)
    btn_rb: bool = False          # Right Bumper  (Turbo boost mode: 2.0x speed)

    # ── System / Utility Buttons ─────────────────────────────────────────────
    btn_back: bool = False        # Back / Select / Share (Zero Setpoint)
    btn_start: bool = False       # Start / Options       (Clear ESTOP)
    btn_l3: bool = False          # Left Stick Click      (Zero Translation X, Y, Z)
    btn_r3: bool = False          # Right Stick Click     (Zero Attitude Roll, Pitch, Yaw)

    # ── Active Mode Multiplier ───────────────────────────────────────────────
    speed_multiplier: float = 1.0


class GamepadController:
    """
    Object-oriented dual-joystick reader and 6-DOF setpoint velocity integrator.
    
    Coordinates:
        • End-Effector X  <-- Left Stick X (±35 mm/s)
        • End-Effector Y  <-- Left Stick Y (±35 mm/s)
        • End-Effector Z  <-- Right Stick Y (±35 mm/s)
        • End-Effector Ψ  <-- Right Stick X (±15 deg/s)  [Yaw]
        • End-Effector θ  <-- D-Pad Y (±12 deg/s)        [Pitch]
        • End-Effector φ  <-- D-Pad X (±12 deg/s)        [Roll]
    """

    def __init__(self, config: Optional[CDPRConfig] = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.deadzone = self.config.gamepad_deadzone
        self.max_trans_speed = self.config.gamepad_max_trans_speed_mps
        self.max_rot_speed = self.config.gamepad_max_rot_speed_radps
        self.turbo_mult = self.config.gamepad_turbo_multiplier
        self.prec_mult = self.config.gamepad_precision_multiplier
        self.pos_limit = self.config.gamepad_pos_limit_m
        self.angle_limit = self.config.gamepad_angle_limit_rad

        self._controller: Optional[Any] = None
        self._raw_joystick: Optional[Any] = None
        self._use_sdl2_controller: bool = False

        self._state = GamepadState()
        self._last_button_states: Dict[int, bool] = {}

        # Integrated target pose [X, Y, Z (m), Roll, Pitch, Yaw (rad)]
        self._target_pose = np.zeros(6, dtype=np.float64)

        # Virtual / Manual input overrides (for testing or UI sliders)
        self._virtual_override: bool = False
        self._virtual_axes = np.zeros(6, dtype=np.float64)

        # Event callbacks
        self.on_estop: Optional[Callable[[], None]] = None
        self.on_reset_origin: Optional[Callable[[], None]] = None
        self.on_mission_toggle: Optional[Callable[[], None]] = None
        self.on_clear_estop: Optional[Callable[[], None]] = None

        self._init_subsystem()

    def _init_subsystem(self) -> None:
        """Initialize the Pygame and SDL2 joystick subsystem."""
        if not PYGAME_AVAILABLE:
            print("[Gamepad] Warning: pygame is not installed. Running in Virtual Controller mode.")
            return

        try:
            if not pygame.get_init():
                pygame.init()
            if not pygame.joystick.get_init():
                pygame.joystick.init()
            if SDL2_CONTROLLER_AVAILABLE and not sdl2_controller.get_init():
                sdl2_controller.init()
            self.refresh_devices()
        except Exception as e:
            print(f"[Gamepad] Initialization warning: {e}")

    def refresh_devices(self) -> bool:
        """Scan and connect to the primary available physical joystick/gamepad."""
        if not PYGAME_AVAILABLE:
            return False

        try:
            # 1. Try modern SDL2 GameController API first
            if SDL2_CONTROLLER_AVAILABLE:
                count = sdl2_controller.get_count()
                if count > 0:
                    self._controller = sdl2_controller.Controller(0)
                    self._controller.init()
                    self._use_sdl2_controller = True
                    self._raw_joystick = None

                    name = self._controller.name or "SDL Gamepad"
                    self._state.is_connected = True
                    self._state.device_name = name
                    self._state.num_axes = 6
                    self._state.num_buttons = 15
                    print(f"[Gamepad] Connected via SDL2 GameController: '{name}'.")
                    return True

            # 2. Fallback to standard Pygame Joystick API
            pygame.joystick.quit()
            pygame.joystick.init()
            count = pygame.joystick.get_count()

            if count > 0:
                self._raw_joystick = pygame.joystick.Joystick(0)
                self._raw_joystick.init()
                self._controller = None
                self._use_sdl2_controller = False

                name = self._raw_joystick.get_name()
                num_axes = self._raw_joystick.get_numaxes()
                num_buttons = self._raw_joystick.get_numbuttons()
                self._state.is_connected = True
                self._state.device_name = name
                self._state.num_axes = num_axes
                self._state.num_buttons = num_buttons
                print(f"[Gamepad] Connected via Standard Joystick: '{name}' ({num_axes} axes, {num_buttons} btns).")
                return True
            else:
                self._controller = None
                self._raw_joystick = None
                self._use_sdl2_controller = False
                self._state.is_connected = False
                self._state.device_name = "Virtual / Simulation Mode"
                return False
        except Exception as e:
            print(f"[Gamepad] Device scan error: {e}")
            self._controller = None
            self._raw_joystick = None
            self._state.is_connected = False
            return False

    @property
    def is_connected(self) -> bool:
        return self._state.is_connected

    @property
    def device_name(self) -> str:
        return self._state.device_name

    @property
    def target_pose(self) -> np.ndarray:
        return self._target_pose.copy()

    def set_target_pose(self, pose: np.ndarray) -> None:
        """Explicitly set target pose [X, Y, Z (m), Roll, Pitch, Yaw (rad)]."""
        self._target_pose = np.asarray(pose, dtype=np.float64).flatten()[:6]
        self._clamp_workspace_limits()

    def reset_target_to_origin(self) -> None:
        """Smoothly reset target pose to center origin [0, 0, 0, 0, 0, 0]."""
        self._target_pose[:] = 0.0

    def set_translation_speed(self, speed_mps: float) -> None:
        """Update max translation speed (m/s)."""
        self.max_trans_speed = max(0.005, min(float(speed_mps), 0.200))

    def set_rotation_speed(self, speed_radps: float) -> None:
        """Update max rotation speed (rad/s)."""
        self.max_rot_speed = max(0.05, min(float(speed_radps), 1.0))

    def set_deadzone(self, deadzone: float) -> None:
        """Update stick deadzone (0.02 - 0.30)."""
        self.deadzone = max(0.02, min(float(deadzone), 0.30))

    def _condition_axis(self, raw_val: float) -> float:
        """
        Apply deadband filtering and progressive response curve.
        f(u) = sign(u) * ((|u| - dz) / (1 - dz))^1.8
        This provides sub-millimeter precision near center and smooth travel at full stroke.
        """
        abs_val = abs(raw_val)
        if abs_val <= self.deadzone:
            return 0.0
        scaled = (abs_val - self.deadzone) / (1.0 - self.deadzone)
        scaled = max(0.0, min(scaled, 1.0))
        curved = scaled ** 1.8
        return float(np.copysign(curved, raw_val))

    def poll(self, dt: float = 0.02) -> GamepadState:
        """
        Poll joystick hardware, update state, process button trigger events,
        and integrate rate-based end-effector setpoint motion over time step dt.
        """
        if PYGAME_AVAILABLE:
            try:
                # Pump pygame event queue to refresh hardware buffers
                pygame.event.pump()
            except Exception:
                pass

        if self._virtual_override:
            self._apply_virtual_inputs()
        elif self._use_sdl2_controller and self._controller is not None:
            try:
                self._read_sdl2_controller_inputs()
            except Exception as e:
                self.refresh_devices()
        elif self._raw_joystick is not None:
            try:
                self._read_raw_joystick_inputs()
            except Exception as e:
                self.refresh_devices()
        else:
            self._apply_virtual_inputs()

        # Compute speed multiplier from bumpers
        speed_mult = 1.0
        if self._state.btn_rb:
            speed_mult = self.turbo_mult
        elif self._state.btn_lb:
            speed_mult = self.prec_mult
        self._state.speed_multiplier = speed_mult

        # ── 1. Calculate Velocity Demands ────────────────────────────────────
        # Translation velocities (m/s)
        vx = self._state.left_stick_x * self.max_trans_speed * speed_mult
        vy = self._state.left_stick_y * self.max_trans_speed * speed_mult
        vz = self._state.right_stick_y * self.max_trans_speed * speed_mult

        # Attitude angular rates (rad/s)
        # Yaw from Right Stick X
        w_yaw = self._state.right_stick_x * self.max_rot_speed * speed_mult
        # Pitch from D-Pad Y
        w_pitch = float(self._state.dpad_y) * (self.max_rot_speed * 0.75) * speed_mult
        # Roll from D-Pad X
        w_roll = float(self._state.dpad_x) * (self.max_rot_speed * 0.75) * speed_mult

        # ── 2. Integrate Target Pose ─────────────────────────────────────────
        self._target_pose[0] += vx * dt
        self._target_pose[1] += vy * dt
        self._target_pose[2] += vz * dt
        self._target_pose[3] += w_roll * dt
        self._target_pose[4] += w_pitch * dt
        self._target_pose[5] += w_yaw * dt

        # ── 3. Strict Boundary Clamping ──────────────────────────────────────
        self._clamp_workspace_limits()

        # ── 4. Process One-Shot Button Actions ────────────────────────────────
        self._handle_button_events()

        return self._state

    def _read_sdl2_controller_inputs(self) -> None:
        """
        Read standard standardized named axes & buttons via SDL_GameController API.
        Guarantees 100% accurate mapping across Xbox, PlayStation (PS4/PS5), and PC gamepads.
        """
        c = self._controller

        # Normalized to [-1.0, 1.0] from 16-bit signed integer [-32768, 32767]
        raw_lx = c.get_axis(pygame.CONTROLLER_AXIS_LEFTX) / 32767.0
        # Invert Left Stick Y so UP = +Y forward
        raw_ly = -c.get_axis(pygame.CONTROLLER_AXIS_LEFTY) / 32767.0
        # Right Stick X is Yaw rotation (Clockwise / Counter-Clockwise)
        raw_rx = c.get_axis(pygame.CONTROLLER_AXIS_RIGHTX) / 32767.0
        # Invert Right Stick Y so UP = +Z altitude
        raw_ry = -c.get_axis(pygame.CONTROLLER_AXIS_RIGHTY) / 32767.0

        raw_lt = max(0.0, c.get_axis(pygame.CONTROLLER_AXIS_TRIGGERLEFT) / 32767.0)
        raw_rt = max(0.0, c.get_axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT) / 32767.0)

        self._state.left_stick_x = self._condition_axis(raw_lx)
        self._state.left_stick_y = self._condition_axis(raw_ly)
        self._state.right_stick_x = self._condition_axis(raw_rx)
        self._state.right_stick_y = self._condition_axis(raw_ry)
        self._state.trigger_left = raw_lt
        self._state.trigger_right = raw_rt

        # D-Pad
        d_up = bool(c.get_button(pygame.CONTROLLER_BUTTON_DPAD_UP))
        d_dn = bool(c.get_button(pygame.CONTROLLER_BUTTON_DPAD_DOWN))
        d_lt = bool(c.get_button(pygame.CONTROLLER_BUTTON_DPAD_LEFT))
        d_rt = bool(c.get_button(pygame.CONTROLLER_BUTTON_DPAD_RIGHT))

        self._state.dpad_y = 1 if d_up else (-1 if d_dn else 0)
        self._state.dpad_x = 1 if d_rt else (-1 if d_lt else 0)

        # Action Buttons (PS4: Cross=A, Circle=B, Square=X, Triangle=Y)
        self._state.btn_a = bool(c.get_button(pygame.CONTROLLER_BUTTON_A))
        self._state.btn_b = bool(c.get_button(pygame.CONTROLLER_BUTTON_B))
        self._state.btn_x = bool(c.get_button(pygame.CONTROLLER_BUTTON_X))
        self._state.btn_y = bool(c.get_button(pygame.CONTROLLER_BUTTON_Y))
        self._state.btn_lb = bool(c.get_button(pygame.CONTROLLER_BUTTON_LEFTSHOULDER))
        self._state.btn_rb = bool(c.get_button(pygame.CONTROLLER_BUTTON_RIGHTSHOULDER))
        self._state.btn_back = bool(c.get_button(pygame.CONTROLLER_BUTTON_BACK))
        self._state.btn_start = bool(c.get_button(pygame.CONTROLLER_BUTTON_START))
        self._state.btn_l3 = bool(c.get_button(pygame.CONTROLLER_BUTTON_LEFTSTICK))
        self._state.btn_r3 = bool(c.get_button(pygame.CONTROLLER_BUTTON_RIGHTSTICK))

    def _read_raw_joystick_inputs(self) -> None:
        """
        Fallback reader for generic joysticks with intelligent trigger-resting offset rejection.
        """
        js = self._raw_joystick
        num_axes = js.get_numaxes()

        raw_lx = js.get_axis(0) if num_axes > 0 else 0.0
        raw_ly = -js.get_axis(1) if num_axes > 1 else 0.0

        raw_rx = 0.0
        raw_ry = 0.0
        raw_lt = 0.0
        raw_rt = 0.0

        if num_axes >= 6:
            a2 = js.get_axis(2)
            a3 = js.get_axis(3)
            a4 = js.get_axis(4)
            a5 = js.get_axis(5) if num_axes > 5 else 0.0

            # If axis 2 is Left Trigger (ranges -1 to 1) and axis 3/4 is right stick
            if abs(a2 - -1.0) < 0.05 and abs(a5 - -1.0) < 0.05:
                raw_rx = a3
                raw_ry = -a4
                raw_lt = (a2 + 1.0) / 2.0
                raw_rt = (a5 + 1.0) / 2.0
            else:
                # DirectInput / DualShock layout: 0:LX, 1:LY, 2:RX, 3:RY, 4:LT, 5:RT
                raw_rx = a2
                raw_ry = -a3
                raw_lt = (a4 + 1.0) / 2.0 if abs(a4 - -1.0) < 0.05 else a4
                raw_rt = (a5 + 1.0) / 2.0 if abs(a5 - -1.0) < 0.05 else a5
        elif num_axes >= 4:
            raw_rx = js.get_axis(2)
            raw_ry = -js.get_axis(3)

        self._state.left_stick_x = self._condition_axis(raw_lx)
        self._state.left_stick_y = self._condition_axis(raw_ly)
        self._state.right_stick_x = self._condition_axis(raw_rx)
        self._state.right_stick_y = self._condition_axis(raw_ry)
        self._state.trigger_left = max(0.0, min(raw_lt, 1.0))
        self._state.trigger_right = max(0.0, min(raw_rt, 1.0))

        # D-Pad
        if js.get_numhats() > 0:
            hat = js.get_hat(0)
            self._state.dpad_x = int(hat[0])
            self._state.dpad_y = int(hat[1])
        else:
            self._state.dpad_x = 0
            self._state.dpad_y = 0

        # Buttons
        num_btns = js.get_numbuttons()
        self._state.btn_a = bool(js.get_button(0)) if num_btns > 0 else False
        self._state.btn_b = bool(js.get_button(1)) if num_btns > 1 else False
        self._state.btn_x = bool(js.get_button(2)) if num_btns > 2 else False
        self._state.btn_y = bool(js.get_button(3)) if num_btns > 3 else False
        self._state.btn_lb = bool(js.get_button(4)) if num_btns > 4 else False
        self._state.btn_rb = bool(js.get_button(5)) if num_btns > 5 else False
        self._state.btn_back = bool(js.get_button(6)) if num_btns > 6 else False
        self._state.btn_start = bool(js.get_button(7)) if num_btns > 7 else False
        self._state.btn_l3 = bool(js.get_button(8)) if num_btns > 8 else False
        self._state.btn_r3 = bool(js.get_button(9)) if num_btns > 9 else False

    def _apply_virtual_inputs(self) -> None:
        """Apply virtual axis inputs when in simulation or testing mode."""
        self._state.left_stick_x = self._condition_axis(self._virtual_axes[0])
        self._state.left_stick_y = self._condition_axis(self._virtual_axes[1])
        self._state.right_stick_y = self._condition_axis(self._virtual_axes[2])
        self._state.right_stick_x = self._condition_axis(self._virtual_axes[5])

    def set_virtual_axes(self, lx: float, ly: float, rz: float, ryaw: float) -> None:
        """Feed simulated joystick deflections for testing/GUI."""
        self._virtual_override = True
        self._virtual_axes[0] = lx
        self._virtual_axes[1] = ly
        self._virtual_axes[2] = rz
        self._virtual_axes[5] = ryaw

    def set_virtual_dpad(self, dx: int, dy: int) -> None:
        """Feed simulated D-pad input for testing/GUI."""
        self._virtual_override = True
        self._state.dpad_x = dx
        self._state.dpad_y = dy

    def set_virtual_button(self, btn_attr: str, pressed: bool) -> None:
        """Feed simulated button press for testing/GUI."""
        self._virtual_override = True
        if hasattr(self._state, btn_attr):
            setattr(self._state, btn_attr, pressed)

    def clear_virtual_override(self) -> None:
        """Return to live hardware polling."""
        self._virtual_override = False
        self._virtual_axes[:] = 0.0


    def _clamp_workspace_limits(self) -> None:
        """Clamp integrated target setpoint inside safe physical CDPR boundaries."""
        # Translation limits (±220 mm inside 250 mm half-frame)
        self._target_pose[0] = np.clip(self._target_pose[0], -self.pos_limit, self.pos_limit)
        self._target_pose[1] = np.clip(self._target_pose[1], -self.pos_limit, self.pos_limit)
        self._target_pose[2] = np.clip(self._target_pose[2], -self.pos_limit, self.pos_limit)

        # Attitude limits (Roll/Pitch ±25°, Yaw ±30°)
        self._target_pose[3] = np.clip(self._target_pose[3], -np.deg2rad(25.0), np.deg2rad(25.0))
        self._target_pose[4] = np.clip(self._target_pose[4], -np.deg2rad(25.0), np.deg2rad(25.0))
        self._target_pose[5] = np.clip(self._target_pose[5], -self.angle_limit, self.angle_limit)

    def _handle_button_events(self) -> None:
        """Detect rising-edge button transitions to trigger one-shot callbacks."""
        current_buttons = {
            0: self._state.btn_a,
            1: self._state.btn_b,
            2: self._state.btn_x,
            3: self._state.btn_y,
            6: self._state.btn_back,
            7: self._state.btn_start,
            8: self._state.btn_l3,
            9: self._state.btn_r3,
        }

        def just_pressed(btn_id: int) -> bool:
            return current_buttons.get(btn_id, False) and not self._last_button_states.get(btn_id, False)

        # Button A or Back: Reset / Zero target pose
        if just_pressed(0) or just_pressed(6):
            self.reset_target_to_origin()
            if self.on_reset_origin:
                self.on_reset_origin()

        # Button B: Emergency Stop (ESTOP)
        if just_pressed(1):
            if self.on_estop:
                self.on_estop()

        # Button Y: Toggle Mission
        if just_pressed(3):
            if self.on_mission_toggle:
                self.on_mission_toggle()

        # Button Start: Clear ESTOP
        if just_pressed(7):
            if self.on_clear_estop:
                self.on_clear_estop()

        # L3: Zero Translation only
        if just_pressed(8):
            self._target_pose[0:3] = 0.0

        # R3: Zero Attitude only
        if just_pressed(9):
            self._target_pose[3:6] = 0.0

        self._last_button_states = current_buttons

    def get_reference_state_vector(self) -> np.ndarray:
        """
        Return the 12-element state vector x_ref = [P, theta, v, w]^T for LQR control.
        """
        x_ref = np.zeros(12, dtype=np.float64)
        x_ref[0:6] = self._target_pose
        return x_ref
