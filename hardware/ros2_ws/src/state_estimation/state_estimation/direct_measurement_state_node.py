"""Direct-measurement state branch for the EKF ablation.

This node is intentionally separate from :mod:`state_fusion_node`.  It never
replaces the production fused topics and does not instantiate an EKF, apply a
Mahalanobis gate, or coast/hold a lost visual measurement.  It exists solely
to expose the measurement-level state seen by a controller during a recorded
ablation trial, while the normal state-fusion node remains available for
evaluation.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String

from .transforms import inverse_rotate_vector, normalize_quat_xyzw, quat_to_rpy_xyzw, rpy_to_quat_xyzw


class DirectMeasurementStateNode(Node):
    """Publish a controller-safe, but deliberately non-filtered, state stream.

    Horizontal position and yaw are copied from the refractive AprilTag pose;
    body height is obtained from the pressure measurement using the same
    surveyed water-surface and sensor-offset convention as ``state_fusion``.
    Roll and pitch are copied from the raw IMU.  The velocity stream is the
    finite difference of successive direct positions, expressed in body axes.
    Consequently this node is a full state-input ablation rather than a
    pose-only substitution that would still feed EKF velocity into a policy.
    """

    def __init__(self) -> None:
        super().__init__("direct_measurement_state")

        self._vision_topic = str(
            self.declare_parameter("vision_6d_topic", "/finsrov/vision/refracted_pose_6d").value
        )
        self._imu_raw_topic = str(self.declare_parameter("imu_raw_topic", "/finsrov/hardware/imu_raw").value)
        self._depth_raw_topic = str(self.declare_parameter("depth_raw_topic", "/finsrov/hardware/depth_raw").value)
        self._pose_topic = str(
            self.declare_parameter("pose_topic", "/finsrov/ablation/no_ekf/pose").value
        )
        self._imu_topic = str(
            self.declare_parameter("imu_topic", "/finsrov/ablation/no_ekf/imu_link").value
        )
        self._depth_topic = str(
            self.declare_parameter("depth_topic", "/finsrov/ablation/no_ekf/depth_link").value
        )
        self._dvl_topic = str(
            self.declare_parameter("dvl_topic", "/finsrov/ablation/no_ekf/dvl_link").value
        )
        self._status_topic = str(
            self.declare_parameter("status_topic", "/finsrov/ablation/no_ekf/status").value
        )
        self._world_frame_id = str(self.declare_parameter("world_frame_id", "pool_world").value)
        self._body_frame_id = str(self.declare_parameter("body_frame_id", "finsrov_base_link").value)
        self._depth_frame_id = str(self.declare_parameter("depth_frame_id", "finsrov_depth_link").value)

        self._publish_rate_hz = float(self.declare_parameter("publish_rate_hz", 60.0).value)
        self._vision_timeout_sec = float(self.declare_parameter("vision_timeout_sec", 0.25).value)
        self._imu_timeout_sec = float(self.declare_parameter("imu_timeout_sec", 0.10).value)
        self._depth_timeout_sec = float(self.declare_parameter("depth_timeout_sec", 0.30).value)
        self._water_surface_z_m = float(self.declare_parameter("water_surface_z_m", 1.0).value)
        self._depth_sign = float(self.declare_parameter("depth_sign", -1.0).value)
        self._pressure_sensor_offset_z_body = float(
            self.declare_parameter("pressure_sensor_offset_z_body", -0.0678).value
        )
        self._velocity_difference_max_dt_sec = float(
            self.declare_parameter("velocity_difference_max_dt_sec", 0.25).value
        )
        self._vision_position_covariance_xy = float(
            self.declare_parameter("vision_position_covariance_xy", 0.0025).value
        )
        self._vision_yaw_covariance = float(self.declare_parameter("vision_yaw_covariance", 0.05).value)
        self._depth_covariance = float(self.declare_parameter("depth_covariance", 0.0025).value)
        self._direct_velocity_covariance = float(
            self.declare_parameter("direct_velocity_covariance", 0.10).value
        )

        self._vision: PoseWithCovarianceStamped | None = None
        self._imu: Imu | None = None
        self._depth_raw: PoseWithCovarianceStamped | None = None
        self._last_vision_time: float | None = None
        self._last_imu_time: float | None = None
        self._last_depth_time: float | None = None
        self._last_velocity_position: np.ndarray | None = None
        self._last_velocity_time: float | None = None
        self._last_velocity_source_stamps: tuple[float, float] | None = None
        self._velocity_world = np.zeros(3, dtype=np.float64)

        self._pose_pub = self.create_publisher(PoseWithCovarianceStamped, self._pose_topic, 10)
        self._imu_pub = self.create_publisher(Imu, self._imu_topic, 10)
        self._depth_pub = self.create_publisher(PoseWithCovarianceStamped, self._depth_topic, 10)
        self._dvl_pub = self.create_publisher(TwistWithCovarianceStamped, self._dvl_topic, 10)
        self._status_pub = self.create_publisher(String, self._status_topic, 10)
        self.create_subscription(PoseWithCovarianceStamped, self._vision_topic, self._vision_callback, 10)
        self.create_subscription(Imu, self._imu_raw_topic, self._imu_callback, 10)
        self.create_subscription(PoseWithCovarianceStamped, self._depth_raw_topic, self._depth_callback, 10)
        self._timer = self.create_timer(1.0 / max(self._publish_rate_hz, 1.0), self._publish)

        self.get_logger().warn(
            "NO-EKF ABLATION ONLY: direct measurement state started; "
            f"vision={self._vision_topic}, imu={self._imu_raw_topic}, depth={self._depth_raw_topic}; "
            f"outputs pose={self._pose_topic}, dvl={self._dvl_topic}. "
            "No production state-fusion topic is replaced."
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _msg_stamp_sec(message) -> float:
        stamp = message.header.stamp
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _stamp_or_now(self, message) -> float:
        stamp = self._msg_stamp_sec(message)
        return stamp if stamp > 0.0 else self._now_sec()

    @staticmethod
    def _covariance_or_default(value: float, default: float) -> float:
        value = float(value)
        return value if 0.0 < value < 1e5 else float(default)

    def _vision_callback(self, message: PoseWithCovarianceStamped) -> None:
        self._vision = message
        self._last_vision_time = self._stamp_or_now(message)

    def _imu_callback(self, message: Imu) -> None:
        self._imu = message
        self._last_imu_time = self._stamp_or_now(message)

    def _depth_callback(self, message: PoseWithCovarianceStamped) -> None:
        self._depth_raw = message
        self._last_depth_time = self._stamp_or_now(message)

    @staticmethod
    def _fresh(stamp_sec: float | None, timeout_sec: float, now_sec: float) -> bool:
        return stamp_sec is not None and (timeout_sec <= 0.0 or now_sec - stamp_sec <= timeout_sec)

    def _body_z_from_pressure_sensor_z(self, sensor_z: float, roll: float, pitch: float) -> float:
        offset_world_z = self._pressure_sensor_offset_z_body * math.cos(roll) * math.cos(pitch)
        return float(sensor_z - offset_world_z)

    def _direct_state(self) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        assert self._vision is not None
        assert self._imu is not None
        assert self._depth_raw is not None
        vision_pose = self._vision.pose.pose
        imu_quat = normalize_quat_xyzw([
            self._imu.orientation.x,
            self._imu.orientation.y,
            self._imu.orientation.z,
            self._imu.orientation.w,
        ])
        roll, pitch, _ = quat_to_rpy_xyzw(imu_quat)
        vision_quat = normalize_quat_xyzw([
            vision_pose.orientation.x,
            vision_pose.orientation.y,
            vision_pose.orientation.z,
            vision_pose.orientation.w,
        ])
        _, _, yaw = quat_to_rpy_xyzw(vision_quat)
        sensor_z = self._water_surface_z_m + float(self._depth_raw.pose.pose.position.z) * self._depth_sign
        position = np.asarray([
            float(vision_pose.position.x),
            float(vision_pose.position.y),
            self._body_z_from_pressure_sensor_z(sensor_z, roll, pitch),
        ], dtype=np.float64)
        return position, rpy_to_quat_xyzw(roll, pitch, yaw), roll, pitch, yaw

    def _update_direct_velocity(self, position: np.ndarray) -> None:
        assert self._last_vision_time is not None
        assert self._last_depth_time is not None
        source_stamps = (self._last_vision_time, self._last_depth_time)
        if source_stamps == self._last_velocity_source_stamps:
            return
        sample_time = max(source_stamps)
        if self._last_velocity_position is None or self._last_velocity_time is None:
            self._velocity_world.fill(0.0)
        else:
            dt = sample_time - self._last_velocity_time
            if 0.0 < dt <= self._velocity_difference_max_dt_sec:
                self._velocity_world = (position - self._last_velocity_position) / dt
            else:
                # This is not a coast/hold policy: a discontinuous direct
                # measurement has no valid finite-difference velocity.
                self._velocity_world.fill(0.0)
        self._last_velocity_position = position.copy()
        self._last_velocity_time = sample_time
        self._last_velocity_source_stamps = source_stamps

    def _publish(self) -> None:
        now_sec = self._now_sec()
        vision_fresh = self._fresh(self._last_vision_time, self._vision_timeout_sec, now_sec)
        imu_fresh = self._fresh(self._last_imu_time, self._imu_timeout_sec, now_sec)
        depth_fresh = self._fresh(self._last_depth_time, self._depth_timeout_sec, now_sec)
        initialized = self._vision is not None and self._imu is not None and self._depth_raw is not None
        ready = bool(initialized and vision_fresh and imu_fresh and depth_fresh)
        vision_mode = "fresh" if vision_fresh else ("lost" if self._vision is not None else "uninitialized")
        stamp = self.get_clock().now().to_msg()

        if initialized:
            position, quat, _, _, _ = self._direct_state()
            self._update_direct_velocity(position)
            velocity_body = inverse_rotate_vector(quat, self._velocity_world)
            self._publish_imu(stamp, quat, imu_fresh)
            self._publish_depth(stamp, position[2], depth_fresh)
            if ready:
                self._publish_pose(stamp, position, quat)
                self._publish_dvl(stamp, velocity_body)
        self._publish_status(
            now_sec,
            ready=ready,
            initialized=initialized,
            vision_mode=vision_mode,
            vision_fresh=vision_fresh,
            imu_fresh=imu_fresh,
            depth_fresh=depth_fresh,
        )

    def _publish_pose(self, stamp, position: np.ndarray, quat: np.ndarray) -> None:
        assert self._vision is not None
        pose = PoseWithCovarianceStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self._world_frame_id
        pose.pose.pose.position.x, pose.pose.pose.position.y, pose.pose.pose.position.z = (float(v) for v in position)
        pose.pose.pose.orientation.x, pose.pose.pose.orientation.y, pose.pose.pose.orientation.z, pose.pose.pose.orientation.w = (
            float(v) for v in quat
        )
        pose.pose.covariance[0] = self._covariance_or_default(
            self._vision.pose.covariance[0], self._vision_position_covariance_xy
        )
        pose.pose.covariance[7] = self._covariance_or_default(
            self._vision.pose.covariance[7], self._vision_position_covariance_xy
        )
        pose.pose.covariance[14] = self._depth_covariance
        pose.pose.covariance[21] = 0.02
        pose.pose.covariance[28] = 0.02
        pose.pose.covariance[35] = self._covariance_or_default(
            self._vision.pose.covariance[35], self._vision_yaw_covariance
        )
        self._pose_pub.publish(pose)

    def _publish_imu(self, stamp, quat: np.ndarray, imu_fresh: bool) -> None:
        assert self._imu is not None
        imu = deepcopy(self._imu)
        imu.header.stamp = stamp
        imu.header.frame_id = self._body_frame_id
        imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = (float(v) for v in quat)
        imu.orientation_covariance[0] = 0.02 if imu_fresh else 2.0
        imu.orientation_covariance[4] = 0.02 if imu_fresh else 2.0
        imu.orientation_covariance[8] = self._vision_yaw_covariance if imu_fresh else self._vision_yaw_covariance * 10.0
        self._imu_pub.publish(imu)

    def _publish_depth(self, stamp, body_z: float, depth_fresh: bool) -> None:
        depth = PoseWithCovarianceStamped()
        depth.header.stamp = stamp
        depth.header.frame_id = self._depth_frame_id
        depth.pose.pose.position.z = float(body_z)
        depth.pose.covariance[14] = self._depth_covariance if depth_fresh else self._depth_covariance * 100.0
        self._depth_pub.publish(depth)

    def _publish_dvl(self, stamp, velocity_body: np.ndarray) -> None:
        dvl = TwistWithCovarianceStamped()
        dvl.header.stamp = stamp
        dvl.header.frame_id = self._body_frame_id
        dvl.twist.twist.linear.x, dvl.twist.twist.linear.y, dvl.twist.twist.linear.z = (
            float(v) for v in velocity_body
        )
        dvl.twist.covariance[0] = self._direct_velocity_covariance
        dvl.twist.covariance[7] = self._direct_velocity_covariance
        dvl.twist.covariance[14] = self._direct_velocity_covariance
        self._dvl_pub.publish(dvl)

    def _publish_status(
        self,
        now_sec: float,
        *,
        ready: bool,
        initialized: bool,
        vision_mode: str,
        vision_fresh: bool,
        imu_fresh: bool,
        depth_fresh: bool,
    ) -> None:
        payload = {
            "ready": ready,
            "initialized": initialized,
            "vision_mode": vision_mode,
            "state_source": "direct_measurement_no_ekf",
            "coordinate_convention": "pool_world_z_up_bottom_origin_depth_corrected_to_body_origin",
            "vision_fresh": vision_fresh,
            "imu_fresh": imu_fresh,
            "depth_fresh": depth_fresh,
            "age_vision": None if self._last_vision_time is None else now_sec - self._last_vision_time,
            "age_imu": None if self._last_imu_time is None else now_sec - self._last_imu_time,
            "age_depth": None if self._last_depth_time is None else now_sec - self._last_depth_time,
            "velocity_source": "finite_difference_of_successive_direct_measurements",
            "ekf_enabled": False,
            "mahalanobis_gate_enabled": False,
            "dropout_coast_hold_enabled": False,
        }
        message = String()
        message.data = json.dumps(payload, separators=(",", ":"))
        self._status_pub.publish(message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DirectMeasurementStateNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
