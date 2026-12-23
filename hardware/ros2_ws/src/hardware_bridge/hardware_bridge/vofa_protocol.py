"""Receive-only decoders for legacy VOFA and binary actuator snapshots.

Only binary snapshots carry MCU time, sequence, CRC and driver outputs.
Never infer those fields from legacy packet arrival counts or zeros.
"""
from __future__ import annotations

import math
import struct

VOFA_VALUES = struct.Struct("<15f")
VOFA_TAIL = b"\x00\x00\x80\x7f"
VOFA_FIELDS = (
    "roll_rad", "pitch_rad", "yaw_rad", "depth_m", "target_depth_m",
    "roll_rate_rps", "pitch_rate_rps", "yaw_rate_rps",
    "target_roll_rate_rps", "target_pitch_rate_rps", "target_yaw_rate_rps",
    "target_yaw_rad", "pitch_pid_output", "forward_mixer_input", "lateral_mixer_input",
)


class VofaStreamParser:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.rejected = 0

    def feed(self, data: bytes) -> list[tuple[float, ...]]:
        self.buffer.extend(data)
        packets = []
        while True:
            end = self.buffer.find(VOFA_TAIL)
            if end < 0:
                if len(self.buffer) > 63:
                    del self.buffer[:-63]
                return packets
            if end >= VOFA_VALUES.size:
                values = VOFA_VALUES.unpack(self.buffer[end - VOFA_VALUES.size:end])
                if all(math.isfinite(v) for v in values):
                    packets.append(values)
                else:
                    self.rejected += 1
            del self.buffer[:end + len(VOFA_TAIL)]


def rpy_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, ...]:
    """The firmware already applies its IMU mounting rotation; do not repeat it."""
    sr, cr = math.sin(roll / 2), math.cos(roll / 2)
    sp, cp = math.sin(pitch / 2), math.cos(pitch / 2)
    sy, cy = math.sin(yaw / 2), math.cos(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


SNAPSHOT_HEADER = struct.Struct("<2sBBHHI")
SNAPSHOT_PAYLOAD = struct.Struct("<15f8f8H8HBBH4I2fI")
SNAPSHOT_SIZE = SNAPSHOT_HEADER.size + SNAPSHOT_PAYLOAD.size + 2


def crc16_modbus(data: bytes) -> int:
    crc = 0xffff
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xa001 if crc & 1 else 0)
    return crc


class SnapshotStreamParser:
    """CRC checked type-3 snapshots; works across arbitrary UART/UDP chunks.

    The normalized output describes the packet currently held by the driver,
    not measured thrust, measured RPM or an ESC acknowledgement.
    """
    def __init__(self):
        self.buffer = bytearray()
        self.rejected = 0

    def feed(self, data: bytes) -> list[dict]:
        self.buffer.extend(data)
        packets = []
        while True:
            start = self.buffer.find(b"\xa5\x5a")
            if start < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer.endswith(b"\xa5") else b""
                return packets
            del self.buffer[:start]
            if len(self.buffer) < SNAPSHOT_HEADER.size:
                return packets
            _, kind, version, size, sequence, tick = SNAPSHOT_HEADER.unpack_from(self.buffer)
            if (kind, version, size) != (3, 1, SNAPSHOT_PAYLOAD.size):
                self.rejected += 1
                del self.buffer[0]
                continue
            if len(self.buffer) < SNAPSHOT_SIZE:
                return packets
            frame = bytes(self.buffer[:SNAPSHOT_SIZE])
            if crc16_modbus(frame[2:-2]) != struct.unpack_from("<H", frame, SNAPSHOT_SIZE - 2)[0]:
                self.rejected += 1
                del self.buffer[0]  # Retain possible next frame after a damaged/truncated one.
                continue
            del self.buffer[:SNAPSHOT_SIZE]
            fields = SNAPSHOT_PAYLOAD.unpack_from(frame, SNAPSHOT_HEADER.size)
            if not all(math.isfinite(v) for v in (*fields[:23], *fields[46:48])):
                self.rejected += 1
                continue
            throttle, dshot, enabled = fields[15:23], fields[23:31], fields[40]
            if (any(abs(v) > 1.00001 for v in throttle) or any(v > 2047 for v in dshot)
                    or fields[39] > 3 or any(
                        not (enabled & (1 << i)) and (dshot[i] != 0 or throttle[i] != 0)
                        for i in range(8))):
                self.rejected += 1
                continue
            packets.append({
                **dict(zip(VOFA_FIELDS, fields[:15])),
                "mcu_sequence": sequence, "mcu_time_ms": tick,
                "motor_throttle": list(throttle), "dshot_value": list(dshot),
                "output_age_ms": list(fields[31:39]), "control_state": fields[39],
                "motor_enabled_mask": enabled, "motor_enabled": enabled != 0,
                "valid_flags": fields[41], "attitude_time_ms": fields[42],
                "gyro_time_ms": fields[43], "pressure_time_ms": list(fields[44:46]),
                "absolute_pressure_pa": list(fields[46:48]), "tx_busy_count": fields[48],
                "output_order": "physical_dshot_channels_1_to_8",
                "output_semantics": "driver_packet_not_esc_acknowledgement",
            })
