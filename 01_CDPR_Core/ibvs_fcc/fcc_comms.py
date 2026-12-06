"""
FCC Communication Client Module for NVIDIA Jetson Orin Nano.

Manages:
1. Sub-5ms UDP socket communications with the GRAVITAS Host PC (192.168.1.10:5005).
2. Binary serialized telemetry packet over UART DMA at 50 Hz containing:
   Header (0xAA55) | Wrench F_u (6x float32) | Standoff Z (float32) | Status Flag (uint8) | CRC16
"""

import socket
import json
import time
import struct
import threading
from typing import Optional, Dict, Any, Tuple, Union


class BinaryTelemetryCodec:
    """
    Object-oriented serializer/parser for the 33-byte UART DMA binary telemetry packet:
        Header (0xAA55, uint16)      : 2 bytes
        Wrench F_u (6x float32)      : 24 bytes [Fx, Fy, Fz, Tx, Ty, Tz]
        Standoff Z (float32)         : 4 bytes
        Status Flag (uint8)          : 1 byte
        CRC16 (uint16)               : 2 bytes
        Total: 33 bytes
    """

    HEADER = 0xAA55
    PACKET_SIZE = 33
    PAYLOAD_SIZE = 31
    CRC_POLY = 0x1021
    CRC_INIT = 0xFFFF

    @classmethod
    def compute_crc16(cls, data: bytes, poly: int = 0x1021, init: int = 0xFFFF) -> int:
        """
        Compute CRC-16-CCITT across payload bytes.

        Args:
            data: Raw payload bytes
            poly: CRC polynomial (default: 0x1021)
            init: Initial register value (default: 0xFFFF)

        Returns:
            16-bit CRC integer
        """
        crc = init
        for byte in data:
            crc ^= (byte << 8)
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ poly) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    @classmethod
    def serialize_binary_packet(cls,
                                wrench_Fu: Any,
                                standoff_z_m: float,
                                status_flag: int) -> bytes:
        """
        Serialize 33-byte binary packet for UART DMA transmission at 50 Hz.

        Args:
            wrench_Fu: Array-like 6-DOF wrench vector
            standoff_z_m: Standoff distance in meters
            status_flag: Status bitmask (uint8)

        Returns:
            33 bytes ready for UART DMA transmit
        """
        fx, fy, fz = float(wrench_Fu[0]), float(wrench_Fu[1]), float(wrench_Fu[2])
        tx, ty, tz = float(wrench_Fu[3]), float(wrench_Fu[4]), float(wrench_Fu[5])
        z = float(standoff_z_m)
        flag = int(status_flag) & 0xFF

        # Pack Header + Payload (31 bytes)
        payload = struct.pack('>H6ffB', cls.HEADER, fx, fy, fz, tx, ty, tz, z, flag)

        # Compute CRC16 over the 31 bytes
        crc = cls.compute_crc16(payload)

        # Append CRC16 (2 bytes) -> Total 33 bytes
        return payload + struct.pack('>H', crc)

    @classmethod
    def parse_binary_packet(cls, packet: bytes) -> Optional[Dict[str, Any]]:
        """
        Parse and validate a 33-byte binary telemetry packet.

        Returns:
            Dictionary with parsed fields if CRC passes, else None.
        """
        if len(packet) != cls.PACKET_SIZE:
            return None

        # Verify Header
        header = struct.unpack('>H', packet[:2])[0]
        if header != cls.HEADER:
            return None

        # Verify CRC
        data_to_check = packet[:cls.PAYLOAD_SIZE]
        expected_crc = struct.unpack('>H', packet[cls.PAYLOAD_SIZE:cls.PACKET_SIZE])[0]
        computed_crc = cls.compute_crc16(data_to_check)

        if expected_crc != computed_crc:
            return None

        # Unpack fields
        _, fx, fy, fz, tx, ty, tz, z, flag = struct.unpack('>H6ffB', data_to_check)

        return {
            'header': header,
            'wrench_Fu': [fx, fy, fz, tx, ty, tz],
            'standoff_z_m': z,
            'status_flag': flag,
            'crc16': expected_crc,
            'valid': True
        }


# Backward-compatible module-level aliases
compute_crc16 = BinaryTelemetryCodec.compute_crc16
serialize_binary_packet = BinaryTelemetryCodec.serialize_binary_packet
parse_binary_packet = BinaryTelemetryCodec.parse_binary_packet


class FCCCommsClient:
    """
    UDP Telemetry & UART DMA Command Client running on the Jetson Orin Nano.
    Connects to the GRAVITAS Host PC running at 192.168.1.10:5005.
    """
    def __init__(self,
                 host_ip: str = "127.0.0.1",
                 host_port: int = 5005,
                 bind_port: int = 5006,
                 serial_port: Optional[str] = None,
                 baudrate: int = 921600):
        """
        Initialize communications client.

        Args:
            host_ip: IP address of the GRAVITAS Host PC
            host_port: Inbound port on Host PC for FCC commands
            bind_port: Local port to receive Host PC telemetry
            serial_port: Optional UART serial device path (e.g. '/dev/ttyTHS1' or 'COM3')
            baudrate: Baudrate for high-speed UART DMA (default: 921600)
        """
        self.host_ip = host_ip
        self.host_port = host_port
        self.bind_port = bind_port
        self.serial_port_name = serial_port
        self.baudrate = baudrate

        self.sock: Optional[socket.socket] = None
        self.serial_handle = None
        self.seq_num: int = 0
        self.running: bool = False
        self.lock = threading.Lock()

        # Telemetry State from Host PC
        self.last_telemetry: Dict[str, Any] = {}
        self.last_telemetry_time: float = 0.0
        self.rtt_ms: float = 0.0
        self.watchdog_healthy: bool = False

        self.recv_thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        """Create socket, bind local port, open UART if specified, and start listener."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.settimeout(0.5)
            self.sock.bind(("", self.bind_port))
            self.running = True

            self.recv_thread = threading.Thread(target=self._recv_worker, daemon=True)
            self.recv_thread.start()
            print(f"[Comms] Bound local UDP port {self.bind_port}, targeting {self.host_ip}:{self.host_port}")

            # Open serial port if specified
            if self.serial_port_name:
                try:
                    import serial
                    self.serial_handle = serial.Serial(self.serial_port_name, self.baudrate, timeout=0.02)
                    print(f"[Comms] Opened UART DMA device {self.serial_port_name} @ {self.baudrate} baud")
                except Exception as ser_err:
                    print(f"[Comms] Serial device notice: {ser_err}")

            return True
        except Exception as e:
            print(f"[Comms] Error starting socket: {e}")
            return False

    def send_binary_telemetry(self,
                              wrench_Fu: Any,
                              standoff_z_m: float,
                              status_flag: int) -> bytes:
        """
        Serialize and transmit 33-byte binary DMA packet over UART / loopback.

        Returns:
            Raw 33 bytes transmitted
        """
        packet = serialize_binary_packet(wrench_Fu, standoff_z_m, status_flag)
        if self.serial_handle and self.serial_handle.is_open:
            try:
                self.serial_handle.write(packet)
            except Exception as e:
                print(f"[Comms] UART write error: {e}")
        return packet

    def send_command(self,
                     mode: str,
                     control_type: str,
                     twist: Any,
                     pose: Optional[Dict[str, float]] = None,
                     vision_status: Optional[Dict[str, Any]] = None,
                     estop: bool = False) -> bool:
        """
        Transmit command packet to GRAVITAS Host PC over UDP socket.
        """
        if not self.sock or not self.running:
            return False

        with self.lock:
            self.seq_num = (self.seq_num + 1) % 65536
            seq_val = self.seq_num
        now_ms = int(time.time() * 1000)

        if pose is None:
            pose = {
                "x_m": 0.0, "y_m": 0.0, "z_m": 0.0,
                "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0
            }

        if hasattr(twist, '__len__') and len(twist) >= 6:
            twist_dict = {
                "vx_mps": round(float(twist[0]), 5),
                "vy_mps": round(float(twist[1]), 5),
                "vz_mps": round(float(twist[2]), 5),
                "wx_degps": round(float(twist[3]), 3),
                "wy_degps": round(float(twist[4]), 3),
                "wz_degps": round(float(twist[5]), 3)
            }
        else:
            twist_dict = {"vx_mps": 0.0, "vy_mps": 0.0, "vz_mps": 0.0,
                          "wx_degps": 0.0, "wy_degps": 0.0, "wz_degps": 0.0}

        if vision_status is None:
            vision_status = {
                "target_detected": False,
                "confidence": 0.0,
                "tracking_error_px": 0.0
            }

        packet = {
            "timestamp_ms": now_ms,
            "seq": seq_val,
            "mode": mode,
            "control_type": control_type,
            "pose": pose,
            "twist": twist_dict,
            "vision_status": vision_status,
            "estop": estop
        }

        try:
            payload = json.dumps(packet).encode("utf-8")
            self.sock.sendto(payload, (self.host_ip, self.host_port))
            return True
        except Exception as e:
            print(f"[Comms] Send error: {e}")
            return False

    def _recv_worker(self):
        """Worker thread receiving real-time 50 Hz telemetry from Host PC."""
        while self.running and self.sock:
            try:
                data, _ = self.sock.recvfrom(2048)
                packet = json.loads(data.decode("utf-8"))
                recv_time = time.time()

                with self.lock:
                    self.last_telemetry = packet
                    self.last_telemetry_time = recv_time
                    now_ms = int(recv_time * 1000)
                    # True round trip: the host echoes our own command timestamp, so both ends of
                    # the measurement use the Jetson clock. The old "now - host timestamp" mixed
                    # two unsynchronised clocks and was not an RTT at all.
                    echo_ms = packet.get("ack_timestamp_ms")
                    if echo_ms:
                        self.rtt_ms = max(0.0, float(now_ms - int(echo_ms)))
                    else:
                        self.rtt_ms = max(0.0, float(now_ms - packet.get("timestamp_ms", 0)))
                    self.watchdog_healthy = True

            except socket.timeout:
                with self.lock:
                    if (time.time() - self.last_telemetry_time) > 0.3:
                        self.watchdog_healthy = False
            except Exception:
                if self.running:
                    time.sleep(0.01)

    def get_telemetry(self) -> Tuple[bool, Dict[str, Any], float]:
        """Get latest telemetry packet from Host PC (healthy = a packet within the 0.5 s watchdog)."""
        with self.lock:
            healthy = self.watchdog_healthy and (time.time() - self.last_telemetry_time) < 0.5
            return healthy, self.last_telemetry.copy(), self.rtt_ms

    def stop(self):
        """Shutdown communications."""
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        if self.serial_handle:
            try:
                self.serial_handle.close()
            except Exception:
                pass
            self.serial_handle = None
        if self.recv_thread and self.recv_thread.is_alive():
            self.recv_thread.join(timeout=1.0)
        print("[Comms] Socket closed.")
