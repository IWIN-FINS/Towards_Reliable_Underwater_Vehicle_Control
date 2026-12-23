"""Passively save the camera debug image displayed by Perception Monitor."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage


DEFAULT_IMAGE_TOPIC = "/finsrov/camera/raw/compressed"


def default_screenshot_root() -> Path:
    """Prefer the repository artifact directory when launched from this workspace."""
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "ros2_ws").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate / "artifacts" / "experiments" / "perception_monitor"
    return Path.home() / "finsrov_perception_captures"


def create_screenshot_session_dir(configured_root: str) -> Path:
    root = Path(configured_root).expanduser() if configured_root else default_screenshot_root()
    session_name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_perception_monitor"
    session_dir = root / session_name
    suffix = 1
    while session_dir.exists():
        session_dir = root / f"{session_name}_{suffix:02d}"
        suffix += 1
    session_dir.mkdir(parents=True, exist_ok=False)
    return session_dir


def image_extension(message_format: str) -> str:
    normalized = message_format.lower()
    if "png" in normalized:
        return "png"
    if "jpg" in normalized or "jpeg" in normalized:
        return "jpg"
    return "bin"


class PerceptionMonitorRecorder(Node):
    """A read-only recorder for the detector's unannotated camera feed."""

    def __init__(self) -> None:
        super().__init__("perception_monitor_recorder")
        self._image_topic = str(self.declare_parameter("image_topic", DEFAULT_IMAGE_TOPIC).value)
        self._interval_sec = float(self.declare_parameter("screenshot_interval_sec", 2.0).value)
        self._root_dir = str(self.declare_parameter("screenshot_root_dir", "").value).strip()
        self._latest_image: tuple[bytes, str] | None = None
        self._screenshot_index = 0
        self._last_wait_log = 0.0

        if self._interval_sec <= 0.0:
            raise ValueError("screenshot_interval_sec must be greater than zero")

        self._session_dir = create_screenshot_session_dir(self._root_dir)
        self.create_subscription(CompressedImage, self._image_topic, self._image_callback, 10)
        self._timer = self.create_timer(self._interval_sec, self._save_latest_image)
        self.get_logger().info(
            f"waiting for {self._image_topic}; save every {self._interval_sec:.3f}s -> {self._session_dir}"
        )

    def _image_callback(self, message: CompressedImage) -> None:
        self._latest_image = (bytes(message.data), image_extension(message.format))

    def _save_latest_image(self) -> None:
        if self._latest_image is None:
            self._log_waiting_for_image()
            return

        image_data, extension = self._latest_image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        output = self._session_dir / f"camera_{timestamp}_{self._screenshot_index:06d}.{extension}"
        try:
            output.write_bytes(image_data)
        except OSError as exc:
            self.get_logger().error(f"failed to save camera image {output}: {exc}")
            return

        self._screenshot_index += 1
        if self._screenshot_index == 1 or self._screenshot_index % 100 == 0:
            self.get_logger().info(f"saved {self._screenshot_index} camera image(s) in {self._session_dir}")

    def _log_waiting_for_image(self) -> None:
        now = time.monotonic()
        if now - self._last_wait_log >= 5.0:
            self.get_logger().warning(f"no image received yet on {self._image_topic}")
            self._last_wait_log = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node: PerceptionMonitorRecorder | None = None
    try:
        node = PerceptionMonitorRecorder()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
