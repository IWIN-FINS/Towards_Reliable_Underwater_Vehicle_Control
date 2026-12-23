"""ROS2 wrapper for an opt-in localization-noise ablation channel.

The node never replaces a production topic.  It republishes perturbed state on
explicitly separate topics, so a controller must be launched with matching
state-adapter input overrides before the perturbation can affect actuation.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu

from .localization_noise import (
    GaussianPoseNoise,
    add_orientation_covariance,
    add_pose_covariance,
    nonnegative_vec3,
)


def _radians(values_deg: Sequence[float], *, name: str) -> np.ndarray:
    return np.deg2rad(nonnegative_vec3(values_deg, name=name))


class LocalizationNoiseInjector(Node):
    """Republish fused pose/IMU state with reproducible zero-mean Gaussian noise."""

    def __init__(self) -> None:
        super().__init__("localization_noise_injector")

        self._enabled = bool(self.declare_parameter("enabled", True).value)
        self._inject_covariance = bool(self.declare_parameter("inject_covariance", True).value)
        self._inject_imu_orientation = bool(self.declare_parameter("inject_imu_orientation", False).value)
        self._seed = int(self.declare_parameter("seed", 0).value)

        self._position_stddev_m = nonnegative_vec3(
            self.declare_parameter("position_stddev_m", [0.0, 0.0, 0.0]).value,
            name="position_stddev_m",
        )
        self._pose_rpy_stddev_rad = _radians(
            self.declare_parameter("pose_rpy_stddev_deg", [0.0, 0.0, 0.0]).value,
            name="pose_rpy_stddev_deg",
        )
        self._imu_rpy_stddev_rad = _radians(
            self.declare_parameter("imu_rpy_stddev_deg", [0.0, 0.0, 0.0]).value,
            name="imu_rpy_stddev_deg",
        )

        input_pose_topic = str(self.declare_parameter("input_pose_topic", "/finsrov/pose").value)
        output_pose_topic = str(self.declare_parameter("output_pose_topic", "/finsrov/pose_noisy").value)
        input_imu_topic = str(self.declare_parameter("input_imu_topic", "/finsrov/imu_link").value)
        output_imu_topic = str(self.declare_parameter("output_imu_topic", "/finsrov/imu_link_noisy").value)
        if not input_pose_topic or not output_pose_topic:
            raise ValueError("input_pose_topic and output_pose_topic must be non-empty")
        if self._inject_imu_orientation and (not input_imu_topic or not output_imu_topic):
            raise ValueError("IMU topics must be non-empty when inject_imu_orientation is true")

        # Separate generators prevent the pose sequence from depending on IMU
        # scheduling, which makes an experiment reproducible from its input log.
        self._pose_noise = GaussianPoseNoise.create(
            position_stddev_m=self._position_stddev_m,
            rpy_stddev_rad=self._pose_rpy_stddev_rad,
            seed=self._seed,
        )
        self._imu_noise = GaussianPoseNoise.create(
            position_stddev_m=[0.0, 0.0, 0.0],
            rpy_stddev_rad=self._imu_rpy_stddev_rad,
            seed=self._seed + 1,
        )

        self._pose_pub = self.create_publisher(PoseWithCovarianceStamped, output_pose_topic, 20)
        self.create_subscription(PoseWithCovarianceStamped, input_pose_topic, self._pose_callback, 20)
        self._imu_pub = None
        if input_imu_topic and output_imu_topic:
            self._imu_pub = self.create_publisher(Imu, output_imu_topic, 20)
            self.create_subscription(Imu, input_imu_topic, self._imu_callback, 20)

        self.get_logger().warn(
            "LOCALIZATION ABLATION ONLY: publishing separate noisy topics; "
            f"pose {input_pose_topic} -> {output_pose_topic}, enabled={self._enabled}, "
            f"position_stddev_m={self._position_stddev_m.tolist()}, "
            f"pose_rpy_stddev_deg={np.rad2deg(self._pose_rpy_stddev_rad).tolist()}, seed={self._seed}. "
            "No production topic or hardware command is modified by this node."
        )
        if self._inject_imu_orientation:
            self.get_logger().warn(
                f"IMU orientation perturbation enabled: {input_imu_topic} -> {output_imu_topic}, "
                f"imu_rpy_stddev_deg={np.rad2deg(self._imu_rpy_stddev_rad).tolist()}"
            )

    @staticmethod
    def _quat_from_pose(message: PoseWithCovarianceStamped) -> list[float]:
        orientation = message.pose.pose.orientation
        return [orientation.x, orientation.y, orientation.z, orientation.w]

    @staticmethod
    def _quat_from_imu(message: Imu) -> list[float]:
        orientation = message.orientation
        return [orientation.x, orientation.y, orientation.z, orientation.w]

    @staticmethod
    def _set_quat(orientation, quat_xyzw: Sequence[float]) -> None:
        orientation.x, orientation.y, orientation.z, orientation.w = (float(value) for value in quat_xyzw)

    def _pose_callback(self, message: PoseWithCovarianceStamped) -> None:
        output = deepcopy(message)
        if self._enabled:
            delta_position = self._pose_noise.sample_position()
            output.pose.pose.position.x += float(delta_position[0])
            output.pose.pose.position.y += float(delta_position[1])
            output.pose.pose.position.z += float(delta_position[2])
            self._set_quat(output.pose.pose.orientation, self._pose_noise.perturb_quaternion(self._quat_from_pose(message)))
            if self._inject_covariance:
                output.pose.covariance = add_pose_covariance(
                    message.pose.covariance,
                    position_stddev_m=self._position_stddev_m,
                    rpy_stddev_rad=self._pose_rpy_stddev_rad,
                )
        self._pose_pub.publish(output)

    def _imu_callback(self, message: Imu) -> None:
        if self._imu_pub is None:
            return
        output = deepcopy(message)
        if self._enabled and self._inject_imu_orientation:
            self._set_quat(output.orientation, self._imu_noise.perturb_quaternion(self._quat_from_imu(message)))
            if self._inject_covariance:
                output.orientation_covariance = add_orientation_covariance(
                    message.orientation_covariance,
                    rpy_stddev_rad=self._imu_rpy_stddev_rad,
                )
        self._imu_pub.publish(output)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LocalizationNoiseInjector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
