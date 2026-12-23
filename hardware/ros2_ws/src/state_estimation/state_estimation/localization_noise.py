"""Deterministic Gaussian perturbations for localization-ablation experiments.

The helpers in this module deliberately have no ROS dependency so the numerical
contract can be unit-tested independently of a running ROS graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .transforms import quat_to_rpy_xyzw, rpy_to_quat_xyzw


def nonnegative_vec3(values: Sequence[float], *, name: str) -> np.ndarray:
    """Return a finite non-negative length-three parameter vector."""
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if result.shape != (3,) or not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError(f"{name} must contain three finite non-negative values; got {list(values)!r}")
    return result


@dataclass
class GaussianPoseNoise:
    """Independent zero-mean Gaussian position and roll/pitch/yaw noise."""

    position_stddev_m: np.ndarray
    rpy_stddev_rad: np.ndarray
    rng: np.random.Generator

    @classmethod
    def create(
        cls,
        *,
        position_stddev_m: Sequence[float],
        rpy_stddev_rad: Sequence[float],
        seed: int,
    ) -> "GaussianPoseNoise":
        return cls(
            position_stddev_m=nonnegative_vec3(position_stddev_m, name="position_stddev_m"),
            rpy_stddev_rad=nonnegative_vec3(rpy_stddev_rad, name="rpy_stddev_rad"),
            rng=np.random.default_rng(int(seed)),
        )

    def sample_position(self) -> np.ndarray:
        return self.rng.normal(0.0, self.position_stddev_m, size=3)

    def sample_rpy(self) -> np.ndarray:
        return self.rng.normal(0.0, self.rpy_stddev_rad, size=3)

    def perturb_quaternion(self, quat_xyzw: Sequence[float]) -> np.ndarray:
        """Apply an additive world-attitude RPY perturbation and normalize it."""
        roll, pitch, yaw = quat_to_rpy_xyzw(quat_xyzw)
        return rpy_to_quat_xyzw(*(np.array([roll, pitch, yaw]) + self.sample_rpy()))


def add_pose_covariance(
    covariance: Sequence[float],
    *,
    position_stddev_m: Sequence[float],
    rpy_stddev_rad: Sequence[float],
) -> list[float]:
    """Add independent noise variances to a ROS PoseWithCovariance covariance."""
    position_stddev = nonnegative_vec3(position_stddev_m, name="position_stddev_m")
    rpy_stddev = nonnegative_vec3(rpy_stddev_rad, name="rpy_stddev_rad")
    matrix = np.asarray(covariance, dtype=np.float64).reshape(6, 6).copy()
    # ROS uses a negative first variance to denote an unknown covariance.  A
    # known injected covariance is more useful to a downstream experiment.
    if matrix[0, 0] < 0.0 or not np.all(np.isfinite(matrix)):
        matrix.fill(0.0)
    matrix[np.diag_indices(3)] += position_stddev * position_stddev
    matrix[3 + np.arange(3), 3 + np.arange(3)] += rpy_stddev * rpy_stddev
    return matrix.reshape(36).astype(float).tolist()


def add_orientation_covariance(
    covariance: Sequence[float], *, rpy_stddev_rad: Sequence[float]
) -> list[float]:
    """Add independent RPY noise variances to an IMU orientation covariance."""
    rpy_stddev = nonnegative_vec3(rpy_stddev_rad, name="rpy_stddev_rad")
    matrix = np.asarray(covariance, dtype=np.float64).reshape(3, 3).copy()
    if matrix[0, 0] < 0.0 or not np.all(np.isfinite(matrix)):
        matrix.fill(0.0)
    matrix[np.diag_indices(3)] += rpy_stddev * rpy_stddev
    return matrix.reshape(9).astype(float).tolist()
