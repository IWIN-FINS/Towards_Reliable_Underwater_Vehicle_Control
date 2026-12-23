"""Passive v4pro1 UDP telemetry to ROS. No actuator transport or subscriptions."""
from __future__ import annotations

import json
import socket
import time

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String

from .vofa_protocol import SnapshotStreamParser, rpy_quaternion
from .time_sync import McuClockMapper, McuPacketOrder


class VofaTelemetryNode(Node):
    def __init__(self) -> None:
        super().__init__("vofa_telemetry")
        address = str(self.declare_parameter("bind_ip", "0.0.0.0").value)
        port = int(self.declare_parameter("bind_port", 54321).value)
        self.mirror_port = int(self.declare_parameter("local_mirror_port", 0).value)
        if not 0 <= self.mirror_port <= 65535 or self.mirror_port == port:
            raise ValueError("local_mirror_port must be 0 (off) or a different UDP port")
        self.peer_ip = socket.gethostbyname(str(self.declare_parameter("jetson_ip", "192.168.0.2").value))
        self.parser = SnapshotStreamParser()
        self.clock_mapper = McuClockMapper()
        self.packet_order = McuPacketOrder()
        self.latest = None
        self.last_tick = self.last_sequence = None
        self.sequence_gaps = self.out_of_order = self.reboots = 0
        self.datagrams = self.frames = self.foreign = 0
        self.last_receive = None
        self.imu_pub = self.create_publisher(Imu, "/finsrov/hardware/imu_raw", 10)
        self.depth_pub = self.create_publisher(PoseWithCovarianceStamped, "/finsrov/hardware/depth_raw", 10)
        self.telemetry_pub = self.create_publisher(String, "/finsrov/hardware/vofa_telemetry", 10)
        self.raw_pub = self.create_publisher(String, "/finsrov/hardware/vofa_datagram", 50)
        self.status_pub = self.create_publisher(String, "/finsrov/hardware/vofa_status", 10)
        self.actuator_pub = self.create_publisher(String, "/finsrov/hardware/actuator_snapshot", 50)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Exclusive port ownership; never steal packets from the joystick UI.
            self.sock.bind((address, port))
            self.sock.setblocking(False)
        except OSError:
            self.sock.close()
            raise
        self.create_timer(0.005, self.receive)
        self.create_timer(0.5, self.publish_status)
        self.get_logger().info(f"Receive ONLY: UDP {address}:{port}, peer={self.peer_ip}; no motor commands")

    @staticmethod
    def json_message(value: dict) -> String:
        return String(data=json.dumps(value, separators=(",", ":"), allow_nan=False))

    def receive(self) -> None:
        for _ in range(128):
            try:
                data, peer = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            if peer[0] != self.peer_ip:
                self.foreign += 1
                continue
            receive_ns = self.get_clock().now().nanoseconds
            if self.mirror_port:
                # Optional localhost-only copy for the joystick UI. The MCU/NX
                # destination is never used for this; no control packet is made.
                try:
                    self.sock.sendto(data, ("127.0.0.1", self.mirror_port))
                except OSError as exc:
                    self.get_logger().warn(f"local telemetry mirror failed: {exc}")
            self.datagrams += 1
            self.raw_pub.publish(self.json_message({
                "host_receive_time_ns": receive_ns, "peer": list(peer), "hex": data.hex(),
            }))
            for packet in self.parser.feed(data):
                tick, seq = packet["mcu_time_ms"], packet["mcu_sequence"]
                order = self.packet_order.observe(tick, seq, time.monotonic())
                if order == "reject":
                    self.out_of_order += 1
                    continue
                if order == "reboot":
                    self.clock_mapper = McuClockMapper()
                    self.last_sequence = None
                    self.reboots += 1
                    self.get_logger().warn("MCU clock restarted; opening a new telemetry clock segment")
                if self.last_sequence is not None:
                    delta = (seq - self.last_sequence) & 0xffff
                    self.sequence_gaps += delta - 1
                self.last_tick, self.last_sequence = tick, seq
                self.frames += 1
                self.last_receive = time.monotonic()
                estimate = self.clock_mapper.update(tick, receive_ns * 1e-9)
                mapped_ns = int(estimate.mapped_ros_time_sec * 1e9)
                flags = packet["valid_flags"]

                def sensor_stamp(sample_tick):
                    age_ms = (tick - sample_tick) & 0xffffffff
                    ns = max(0, mapped_ns - int(age_ms * 1e6 * estimate.clock_scale))
                    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)

                imu = Imu()
                # Orientation/gyro must both be recent. Use the older cache time;
                # raw per-sensor times remain in the atomic JSON packet.
                ages = [(tick - packet[k]) & 0xffffffff for k in ("attitude_time_ms", "gyro_time_ms")]
                imu.header.stamp = sensor_stamp((tick - max(ages)) & 0xffffffff)
                imu.header.frame_id = "finsrov_base_link"
                q = rpy_quaternion(packet["roll_rad"], packet["pitch_rad"], packet["yaw_rad"])
                imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = q
                imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (
                    packet["roll_rate_rps"], packet["pitch_rate_rps"], packet["yaw_rate_rps"])
                imu.orientation_covariance = [0.02, 0., 0., 0., 0.02, 0., 0., 0., 0.05]
                imu.angular_velocity_covariance = [0.01, 0., 0., 0., 0.01, 0., 0., 0., 0.01]
                imu.linear_acceleration_covariance[0] = -1.0  # Unavailable on this wire format.
                depth = PoseWithCovarianceStamped()
                pressure_ages = [(tick - t) & 0xffffffff for t in packet["pressure_time_ms"]]
                depth.header.stamp = sensor_stamp((tick - max(pressure_ages)) & 0xffffffff)
                depth.header.frame_id = "finsrov_depth_link"
                depth.pose.pose.position.z = packet["depth_m"]
                depth.pose.covariance[14] = 0.0025
                if flags & 3 == 3 and max(ages) <= 200:
                    self.imu_pub.publish(imu)
                if flags & 12 == 12 and max(pressure_ages) <= 500:
                    self.depth_pub.publish(depth)
                self.latest = {
                    "host_receive_time_ns": receive_ns, "host_frame_count": self.frames,
                    "mapped_snapshot_time_ns": mapped_ns,
                    "timestamp_source": "mcu_cache_update_mapped_to_host",
                    "clock_segment": self.reboots,
                    "motor_rpm": None, **packet,
                }
                msg = self.json_message(self.latest)
                self.telemetry_pub.publish(msg)
                self.actuator_pub.publish(msg)

    def publish_status(self) -> None:
        age = None if self.last_receive is None else time.monotonic() - self.last_receive
        self.status_pub.publish(self.json_message({
            "receive_only": True, "frames": self.frames, "datagrams": self.datagrams,
            "rejected_frames": self.parser.rejected, "foreign_datagrams": self.foreign,
            "age_sec": age, "fresh": age is not None and age < 0.3,
            "timestamp_source": "mcu_cache_update_mapped_to_host", "crc_available": True,
            "protocol": "binary_snapshot_type3_version1", "sequence_gaps": self.sequence_gaps,
            "out_of_order": self.out_of_order, "mcu_reboots": self.reboots,
            "motor_enabled_mask": None if self.latest is None else self.latest["motor_enabled_mask"],
            "clock": self.clock_mapper.diagnostics(),
            "imu_mounting": "already_applied_by_v4pro1_firmware_unvalidated",
            "missing": ["motor_rpm", "linear_acceleration", "calibrated_input_wrench"],
        }))

    def destroy_node(self):
        self.sock.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = VofaTelemetryNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
