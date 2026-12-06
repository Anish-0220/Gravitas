"""
protocol.py  –  Object-Oriented Serial Communication Protocol & Binary Packet Definitions.

Implements the MCU_INTERFACE_SPEC.md binary and text protocols:
    • CMD_SET_TENSIONS  (39 bytes binary, Host -> MCU)
    • TLM_FEEDBACK      (78 bytes binary, MCU -> Host)
    • CSV Text Protocol (Bring-up and debugging mode)
    • CRC-16 CCITT      (Polynomial 0x1021, Initial value 0xFFFF)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


class CRC16CCITT:
    """
    CRC-16-CCITT implementation (Polynomial: 0x1021, Initial: 0xFFFF).
    Matches MCU_INTERFACE_SPEC.md §5 and STM32 hardware CRC peripheral.
    """

    POLY = 0x1021
    INIT = 0xFFFF

    @classmethod
    def calculate(cls, data: bytes) -> int:
        """Calculate 16-bit CRC over byte buffer."""
        crc = cls.INIT
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ cls.POLY) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    @classmethod
    def verify(cls, data_with_crc: bytes) -> bool:
        """Verify data where last 2 bytes are little-endian or big-endian CRC."""
        if len(data_with_crc) < 2:
            return False
        payload = data_with_crc[:-2]
        expected_crc = struct.unpack("<H", data_with_crc[-2:])[0]
        return cls.calculate(payload) == expected_crc


@dataclass
class CommandPacket:
    """
    Binary Host-to-MCU Command Packet (39 bytes total).
    Matches MCU_INTERFACE_SPEC.md §4.1:
        [0..1]   HEADER        uint16_t (0xABCD)
        [2]      MSG_TYPE      uint8_t  (0x01)
        [3]      SEQ_NUM       uint8_t  (0..255)
        [4]      CONTROL_MODE  uint8_t  (0x00: IDLE, 0x01: ACTIVE, 0x02: CALIB, 0xFF: ESTOP)
        [5..36]  T1..T8        8 x float32 (Little Endian)
        [37..38] CRC16         uint16_t (CRC-16-CCITT across bytes 0..36)
    """

    HEADER: int = 0xABCD
    MSG_TYPE: int = 0x01
    seq_num: int = 0
    control_mode: int = 0x01  # ACTIVE_LQR
    tensions: np.ndarray = None  # (8,) float32

    def __post_init__(self):
        if self.tensions is None:
            self.tensions = np.zeros(8, dtype=np.float32)
        else:
            self.tensions = np.asarray(self.tensions, dtype=np.float32)

    def pack(self) -> bytes:
        """Serialize command packet into 39 binary bytes with CRC-16."""
        # Format: < (little-endian), H (uint16), B (uint8), B (uint8), B (uint8), 8f (8 floats)
        payload = struct.pack(
            "<HBBB8f",
            self.HEADER,
            self.MSG_TYPE,
            self.seq_num & 0xFF,
            self.control_mode & 0xFF,
            *self.tensions[:8]
        )
        crc = CRC16CCITT.calculate(payload)
        return payload + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> Optional[CommandPacket]:
        """Deserialize and validate binary buffer into CommandPacket."""
        if len(data) != 39:
            return None
        if not CRC16CCITT.verify(data):
            return None

        header, msg_type, seq_num, mode, *tensions = struct.unpack("<HBBB8f", data[:37])
        if header != cls.HEADER or msg_type != cls.MSG_TYPE:
            return None

        return cls(
            seq_num=seq_num,
            control_mode=mode,
            tensions=np.array(tensions, dtype=np.float32)
        )


@dataclass
class TelemetryPacket:
    """
    Binary MCU-to-Host Telemetry Packet (78 bytes total).
    Matches MCU_INTERFACE_SPEC.md §4.2:
        [0..1]   HEADER        uint16_t (0xDCBA)
        [2]      MSG_TYPE      uint8_t  (0x10)
        [3]      SEQ_NUM       uint8_t  (0..255)
        [4..7]   TIMESTAMP_MS  uint32_t (HAL_GetTick)
        [8..11]  SYS_STATUS    uint32_t (bitmask)
        [12..43] ENC_POS       8 x int32_t
        [44..75] ENC_VEL       8 x float32
        [76..77] CRC16         uint16_t
    """

    HEADER: int = 0xDCBA
    MSG_TYPE: int = 0x10
    seq_num: int = 0
    timestamp_ms: int = 0
    sys_status: int = 0
    encoder_ticks: np.ndarray = None  # (8,) int32
    encoder_vel: np.ndarray = None    # (8,) float32

    def __post_init__(self):
        if self.encoder_ticks is None:
            self.encoder_ticks = np.zeros(8, dtype=np.int32)
        else:
            self.encoder_ticks = np.asarray(self.encoder_ticks, dtype=np.int32)

        if self.encoder_vel is None:
            self.encoder_vel = np.zeros(8, dtype=np.float32)
        else:
            self.encoder_vel = np.asarray(self.encoder_vel, dtype=np.float32)

    def pack(self) -> bytes:
        """Serialize telemetry into 78 bytes binary."""
        payload = struct.pack(
            "<HBBII8i8f",
            self.HEADER,
            self.MSG_TYPE,
            self.seq_num & 0xFF,
            self.timestamp_ms,
            self.sys_status,
            *self.encoder_ticks[:8],
            *self.encoder_vel[:8]
        )
        crc = CRC16CCITT.calculate(payload)
        return payload + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> Optional[TelemetryPacket]:
        """Deserialize and validate 78 bytes binary buffer into TelemetryPacket."""
        if len(data) != 78:
            return None
        if not CRC16CCITT.verify(data):
            return None

        header, msg_type, seq, ts, status, *rest = struct.unpack("<HBBII8i8f", data[:76])
        if header != cls.HEADER or msg_type != cls.MSG_TYPE:
            return None

        ticks = np.array(rest[:8], dtype=np.int32)
        vels = np.array(rest[8:16], dtype=np.float32)

        return cls(
            seq_num=seq,
            timestamp_ms=ts,
            sys_status=status,
            encoder_ticks=ticks,
            encoder_vel=vels
        )


class TextProtocol:
    """
    CSV Text-based communication protocol for bring-up and diagnostics.
    """

    @staticmethod
    def encode_tensions(tensions: np.ndarray) -> bytes:
        """Encode 8 tensions into comma-separated text ending in newline."""
        line = ",".join(f"{float(v):.4f}" for v in tensions[:8]) + "\n"
        return line.encode("ascii")

    @staticmethod
    def encode_cable_lengths_mm(lengths_m: np.ndarray) -> bytes:
        """Encode 8 cable lengths into 'L:'-prefixed mm CSV ending in newline."""
        lengths_mm = np.asarray(lengths_m, dtype=np.float64) * 1000.0
        line = "L:" + ",".join(f"{float(v):.2f}" for v in lengths_mm[:8]) + "\n"
        return line.encode("ascii")

    @staticmethod
    def decode_encoder_ticks(raw_bytes: bytes) -> Optional[np.ndarray]:
        """Parse comma-separated encoder ticks from line of text."""
        try:
            text = raw_bytes.decode("ascii", errors="ignore").strip()
            if not text:
                return None
            parts = text.split(",")
            if len(parts) >= 8:
                return np.array([int(p) for p in parts[:8]], dtype=np.int32)
        except (ValueError, IndexError):
            pass
        return None
