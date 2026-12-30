"""Camera abstraction supporting Picamera2, OpenCV webcam, and laptop simulation."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class CameraInterface(ABC):
    """Base interface for capturing BGR image frames."""

    @abstractmethod
    def capture_frame(self) -> np.ndarray:
        """Capture and return a single image frame as a uint8 HxWx3 numpy array."""

    def close(self) -> None:
        """Release camera resources."""


class PiCamera(CameraInterface):
    """Raspberry Pi camera implementation backed by Picamera2."""

    def __init__(self, width: int, height: int, warmup_seconds: float) -> None:
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "Picamera2 is not available. On Raspberry Pi, create the venv with "
                "`python3 -m venv --system-site-packages .venv`."
            ) from exc

        self._picam = Picamera2()
        config = self._picam.create_still_configuration(main={"size": (width, height)})
        self._picam.configure(config)
        self._picam.start()
        time.sleep(warmup_seconds)
        logger.info("Initialized PiCamera (%dx%d)", width, height)

    def capture_frame(self) -> np.ndarray:
        frame = self._picam.capture_array()
        # Picamera2 returns RGB/RGBA; return 3-channel uint8 array.
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3]
        return np.asarray(frame, dtype=np.uint8)

    def close(self) -> None:
        try:
            self._picam.stop()
            self._picam.close()
        except Exception:
            logger.exception("Error closing PiCamera")


class OpenCVCamera(CameraInterface):
    """Optional USB/laptop webcam backend backed by OpenCV."""

    def __init__(self, device_index: int, width: int, height: int, warmup_seconds: float) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("opencv-python is required for OpenCVCamera.") from exc

        self._cap = cv2.VideoCapture(device_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open OpenCV camera at index {device_index}.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        time.sleep(warmup_seconds)
        logger.info("Initialized OpenCVCamera (index=%d, %dx%d)", device_index, width, height)

    def capture_frame(self) -> np.ndarray:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from OpenCVCamera.")
        return frame

    def close(self) -> None:
        self._cap.release()


class SimulatedCamera(CameraInterface):
    """Deterministic synthetic camera for running tests and simulation without hardware.

    Holds a consistent synthetic scene across `frames_per_item` consecutive captures
    (with slight per-frame sensor noise) so multi-frame probability averaging mirrors
    a real stationary item under the camera.
    """

    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 42,
        frames_per_item: int = 3,
    ) -> None:
        self._width = width
        self._height = height
        self._rng = np.random.default_rng(seed)
        self._frames_per_item = max(1, frames_per_item)
        self._capture_count = 0
        self._current_base = 0
        logger.info("Initialized SimulatedCamera (%dx%d)", width, height)

    def capture_frame(self) -> np.ndarray:
        if self._capture_count % self._frames_per_item == 0:
            item_index = self._capture_count // self._frames_per_item
            # Step by 1 so consecutive items map across all classes cleanly.
            self._current_base = int(((item_index * 17) + 12) % 240)
        self._capture_count += 1
        frame = np.full((self._height, self._width, 3), self._current_base, dtype=np.uint8)
        noise = self._rng.integers(0, 6, size=frame.shape, dtype=np.uint8)
        return np.clip(frame + noise, 0, 255).astype(np.uint8)


def build_camera(
    camera_cfg: dict[str, Any],
    simulate: bool,
    frames_per_item: int = 3,
) -> CameraInterface:
    """Create the appropriate camera backend based on configuration and simulation flag."""
    width = int(camera_cfg["width"])
    height = int(camera_cfg["height"])
    warmup = float(camera_cfg["warmup_seconds"])

    if simulate or camera_cfg.get("backend") == "simulated":
        return SimulatedCamera(width=width, height=height, frames_per_item=frames_per_item)
    if camera_cfg.get("backend") == "opencv":
        return OpenCVCamera(
            device_index=int(camera_cfg["device_index"]),
            width=width,
            height=height,
            warmup_seconds=warmup,
        )
    return PiCamera(width=width, height=height, warmup_seconds=warmup)
