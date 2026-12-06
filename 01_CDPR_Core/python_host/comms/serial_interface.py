"""
serial_interface.py  –  Object-Oriented Threaded Serial Bridge for the STM32 MCU.

Provides:
    • BaseSerialInterface  (Abstract base for serial devices)
    • SerialInterface      (pyserial hardware link with background daemon thread)
    • MockSerialInterface  (Simulated loopback interface for testing and offline GUI)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import threading
import time
from typing import Optional, List
import numpy as np

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

from python_host.config import (
    CDPRConfig, DEFAULT_CONFIG,
    SERIAL_BAUD, SERIAL_PORT_WIN, SERIAL_TIMEOUT, NUM_CABLES,
)
from python_host.comms.protocol import (
    CRC16CCITT, CommandPacket, TelemetryPacket, TextProtocol,
)

# Export for backward compatibility
crc16_ccitt = CRC16CCITT.calculate


class BaseSerialInterface(ABC):
    """Abstract interface for CDPR serial bridges."""

    @abstractmethod
    def start(self) -> bool:
        pass

    @abstractmethod
    def stop(self) -> None:
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        pass

    @abstractmethod
    def send_tensions(self, tensions: np.ndarray) -> None:
        pass

    @abstractmethod
    def send_cable_lengths(self, lengths_m: np.ndarray) -> None:
        pass

    @abstractmethod
    def get_latest_encoder_ticks(self) -> np.ndarray:
        pass

    @abstractmethod
    def get_latest_encoder_velocities(self) -> np.ndarray:
        pass

    def send_raw_command(self, cmd: str) -> None:
        pass

    def get_and_clear_logs(self) -> List[str]:
        return []


class SerialInterface(BaseSerialInterface):
    """
    Non-blocking, multi-threaded serial communication bridge to the STM32H7 MCU.
    """

    def __init__(
        self,
        port: str = SERIAL_PORT_WIN,
        baud: int = SERIAL_BAUD,
        timeout: float = SERIAL_TIMEOUT,
        config: Optional[CDPRConfig] = None,
        use_binary: bool = False,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.use_binary = use_binary

        self._ser: Optional[serial.Serial] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Telemetry storage
        self._encoder_ticks = np.zeros(NUM_CABLES, dtype=np.int32)
        self._encoder_vel = np.zeros(NUM_CABLES, dtype=np.float64)

        # Outbound queues
        self._tx_tensions = np.zeros(NUM_CABLES, dtype=np.float64)
        self._tx_updated = False

        self._tx_cable_lengths = np.zeros(NUM_CABLES, dtype=np.float64)
        self._tx_lengths_updated = False
        self._seq_counter = 0

        # Raw ASCII command & log message queues
        self._raw_cmd_queue: List[str] = []
        self._log_messages: List[str] = []

        # Diagnostics
        self.tx_count = 0
        self.rx_count = 0
        self.rx_errors = 0
        self.last_rx_time: float = 0.0
        self.rx_rate_hz: float = 0.0
        self._last_rate_calc_time: float = time.perf_counter()
        self._rx_count_since_last_calc = 0

    def send_raw_command(self, cmd: str) -> None:
        """Send raw text ASCII command (e.g. 'M1:F:2500', 'STOP', 'SCAN') directly to MCU."""
        with self._lock:
            clean = cmd.strip() + "\n"
            self._raw_cmd_queue.append(clean)

    def get_and_clear_logs(self) -> List[str]:
        """Retrieve and drain all received non-telemetry log lines from MCU."""
        with self._lock:
            logs = list(self._log_messages)
            self._log_messages.clear()
            return logs

    @property
    def is_connected(self) -> bool:
        return self._ser is not None and self._ser.is_open

    @property
    def is_receiving_data(self) -> bool:
        """True if valid telemetry packets were received within the last 1.0 second."""
        return self.is_connected and (time.perf_counter() - self.last_rx_time < 1.0) and (self.rx_count > 0)

    def get_diagnostics(self) -> dict:
        """Return snapshot of communication link health and streaming statistics."""
        now = time.perf_counter()
        with self._lock:
            last_rx_time = self.last_rx_time
            tx_count = self.tx_count
            rx_count = self.rx_count
            rx_errors = self.rx_errors
            rx_rate_hz = self.rx_rate_hz
        last_ms = (now - last_rx_time) * 1000.0 if last_rx_time > 0 else -1.0
        connected = self.is_connected
        receiving = connected and (now - last_rx_time < 1.0) and (rx_count > 0)
        return {
            "connected": connected,
            "receiving": receiving,
            "port": self.port,
            "baud": self.baud,
            "tx_count": tx_count,
            "rx_count": rx_count,
            "rx_errors": rx_errors,
            "rx_rate_hz": rx_rate_hz,
            "last_rx_ms_ago": last_ms,
        }

    def start(self) -> bool:
        """Open serial port and start background RX/TX thread."""
        if not HAS_SERIAL:
            print("[SerialInterface] pyserial not installed — offline mode.")
            return False

        try:
            self._ser = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout,
                write_timeout=self.timeout,
            )
            self._running = True
            self.last_rx_time = 0.0
            self.rx_rate_hz = 0.0
            self._last_rate_calc_time = time.perf_counter()
            self._rx_count_since_last_calc = 0
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            print(f"[SerialInterface] Connected to {self.port} @ {self.baud} baud.")
            return True
        except (serial.SerialException, OSError) as e:
            print(f"[SerialInterface] Failed to open {self.port}: {e}")
            self._ser = None
            return False

    def stop(self) -> None:
        """Stop background worker and close serial connection."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._ser is not None:
            try:
                if self._ser.is_open:
                    self._ser.close()
                    print("[SerialInterface] Port closed.")
            finally:
                self._ser = None

    def send_tensions(self, tensions: np.ndarray) -> None:
        """Queue desired tension setpoints."""
        with self._lock:
            self._tx_tensions[:] = tensions
            self._tx_updated = True

    def send_cable_lengths(self, lengths_m: np.ndarray) -> None:
        """Queue target motor cable lengths."""
        with self._lock:
            self._tx_cable_lengths[:] = lengths_m
            self._tx_lengths_updated = True

    def get_latest_encoder_ticks(self) -> np.ndarray:
        with self._lock:
            return self._encoder_ticks.copy()

    def get_latest_encoder_velocities(self) -> np.ndarray:
        with self._lock:
            return self._encoder_vel.copy()

    @staticmethod
    def list_ports() -> List[str]:
        """List available serial communication ports."""
        if not HAS_SERIAL:
            return []
        return [p.device for p in serial.tools.list_ports.comports()]

    def _run_loop(self) -> None:
        """Daemon worker loop."""
        while self._running and self._ser is not None and self._ser.is_open:
            try:
                # ── TX Handling ──────────────────────────────────────────────
                with self._lock:
                    send_tensions_flag = self._tx_updated
                    tensions_copy = self._tx_tensions.copy() if send_tensions_flag else None
                    self._tx_updated = False

                    send_lengths_flag = self._tx_lengths_updated
                    lengths_copy = self._tx_cable_lengths.copy() if send_lengths_flag else None
                    self._tx_lengths_updated = False

                if send_tensions_flag and tensions_copy is not None:
                    if self.use_binary:
                        cmd = CommandPacket(seq_num=self._seq_counter, tensions=tensions_copy)
                        self._ser.write(cmd.pack())
                    else:
                        self._ser.write(TextProtocol.encode_tensions(tensions_copy))
                    self._seq_counter = (self._seq_counter + 1) & 0xFF
                    self.tx_count += 1

                # ── Raw Commands TX ──────────────────────────────────────────
                with self._lock:
                    raw_cmds = list(self._raw_cmd_queue)
                    self._raw_cmd_queue.clear()

                for raw_cmd in raw_cmds:
                    self._ser.write(raw_cmd.encode("ascii"))
                    self.tx_count += 1

                if send_lengths_flag and lengths_copy is not None:
                    self._ser.write(TextProtocol.encode_cable_lengths_mm(lengths_copy))
                    self.tx_count += 1

                # ── RX Handling ──────────────────────────────────────────────
                if self._ser.in_waiting > 0:
                    now = time.perf_counter()
                    if self.use_binary and self._ser.in_waiting >= 78:
                        raw = self._ser.read(78)
                        tlm = TelemetryPacket.unpack(raw)
                        if tlm is not None:
                            with self._lock:
                                self._encoder_ticks[:] = tlm.encoder_ticks
                                self._encoder_vel[:] = tlm.encoder_vel
                            self.rx_count += 1
                            self._rx_count_since_last_calc += 1
                            self.last_rx_time = now
                        else:
                            self.rx_errors += 1
                    elif not self.use_binary:
                        raw_line = self._ser.readline()
                        ticks = TextProtocol.decode_encoder_ticks(raw_line)
                        if ticks is not None:
                            with self._lock:
                                self._encoder_ticks[:] = ticks
                            self.rx_count += 1
                            self._rx_count_since_last_calc += 1
                            self.last_rx_time = now
                        else:
                            text = raw_line.decode("latin1", errors="ignore").strip()
                            if text:
                                with self._lock:
                                    self._log_messages.append(text)
                                    if len(self._log_messages) > 300:
                                        self._log_messages.pop(0)

                # ── Compute Rolling RX Rate (Hz) ─────────────────────────────
                now_rate = time.perf_counter()
                dt_rate = now_rate - self._last_rate_calc_time
                if dt_rate >= 0.5:
                    self.rx_rate_hz = self._rx_count_since_last_calc / dt_rate
                    self._rx_count_since_last_calc = 0
                    self._last_rate_calc_time = now_rate

            except (serial.SerialException, OSError):
                self.rx_errors += 1
            except Exception:
                self.rx_errors += 1

            time.sleep(0.001)


class MockSerialInterface(BaseSerialInterface):
    """
    Mock serial interface for simulation, unit testing, and offline GUI mode.
    """

    def __init__(self, config: Optional[CDPRConfig] = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self._connected = False
        self._encoder_ticks = np.zeros(NUM_CABLES, dtype=np.int32)
        self._encoder_vel = np.zeros(NUM_CABLES, dtype=np.float64)
        self._tensions = np.full(NUM_CABLES, 5.0, dtype=np.float64)
        self._lengths = np.zeros(NUM_CABLES, dtype=np.float64)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def start(self) -> bool:
        self._connected = True
        return True

    def stop(self) -> None:
        self._connected = False

    def send_tensions(self, tensions: np.ndarray) -> None:
        self._tensions[:] = tensions

    def send_cable_lengths(self, lengths_m: np.ndarray) -> None:
        self._lengths[:] = lengths_m
        self._encoder_ticks[:] = np.round(lengths_m / self.config.meters_per_tick).astype(np.int32)

    def get_latest_encoder_ticks(self) -> np.ndarray:
        return self._encoder_ticks.copy()

    def get_latest_encoder_velocities(self) -> np.ndarray:
        return self._encoder_vel.copy()
