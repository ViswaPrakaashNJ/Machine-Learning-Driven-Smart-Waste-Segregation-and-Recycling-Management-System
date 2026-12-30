"""Classifier abstraction supporting Ultralytics NCNN/PyTorch models and simulation."""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ClassifierInterface(ABC):
    """Base interface returning class probability distributions for a single frame."""

    @abstractmethod
    def predict(self, frame: np.ndarray) -> dict[str, float]:
        """Predict class probabilities for an image frame."""


class UltralyticsClassifier(ClassifierInterface):
    """Inference wrapper around an Ultralytics `.pt` or exported NCNN model."""

    def __init__(self, model_path: Path, image_size: int, classes: Sequence[str]) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        if not model_path.exists():
            raise FileNotFoundError(
                f"Classifier model not found at {model_path}. "
                "Train and export a model or run with --simulate."
            )

        self._model = YOLO(str(model_path), task="classify")
        self._image_size = image_size
        self._classes = list(classes)
        self._names: dict[int, str] = self._model.names
        logger.info("Loaded Ultralytics classifier from %s (imgsz=%d)", model_path, image_size)

    def predict(self, frame: np.ndarray) -> dict[str, float]:
        results = self._model.predict(source=frame, imgsz=self._image_size, verbose=False)
        probs_tensor = results[0].probs.data.cpu().numpy()
        output: dict[str, float] = {cls_name: 0.0 for cls_name in self._classes}
        for idx, value in enumerate(probs_tensor):
            cls_name = self._names.get(idx)
            if cls_name is not None:
                output[cls_name] = float(value)
        return output


class SimulatedClassifier(ClassifierInterface):
    """Deterministic simulated classifier for laptop runs and integration tests."""

    def __init__(
        self,
        classes: Sequence[str],
        seed: int = 42,
        low_confidence_rate: float = 0.2,
        scripted_outputs: Sequence[dict[str, float]] | None = None,
    ) -> None:
        if not classes:
            raise ValueError("classes must not be empty.")
        self._classes = list(classes)
        self._rng = random.Random(seed)
        self._low_confidence_rate = low_confidence_rate
        self._scripted = list(scripted_outputs) if scripted_outputs else None
        self._script_index = 0
        logger.info("Initialized SimulatedClassifier with %d classes", len(self._classes))

    def predict(self, frame: np.ndarray) -> dict[str, float]:
        if self._scripted:
            output = self._scripted[self._script_index % len(self._scripted)]
            self._script_index += 1
            return dict(output)

        # Slightly tie randomness to frame checksum so frames of one item vary gently.
        chosen = self._classes[int(frame.mean()) % len(self._classes)]
        is_low_conf = self._rng.random() < self._low_confidence_rate
        top_prob = self._rng.uniform(0.40, 0.65) if is_low_conf else self._rng.uniform(0.78, 0.97)
        remaining = 1.0 - top_prob
        others = [c for c in self._classes if c != chosen]
        weights = [self._rng.uniform(0.1, 1.0) for _ in others]
        weight_sum = sum(weights) or 1.0

        probs: dict[str, float] = {chosen: round(top_prob, 4)}
        for cls_name, w in zip(others, weights, strict=True):
            probs[cls_name] = round(remaining * (w / weight_sum), 4)
        return probs


def build_classifier(config: dict[str, Any], simulate: bool) -> ClassifierInterface:
    """Create the configured classifier or a simulated fallback when `--simulate` is set."""
    classes = config["classes"]
    ml_cfg = config["ml"]
    if simulate:
        return SimulatedClassifier(classes=classes, seed=int(ml_cfg["seed"]))

    model_path = Path(ml_cfg["exported_model_path"])
    return UltralyticsClassifier(
        model_path=model_path,
        image_size=int(ml_cfg["image_size"]),
        classes=classes,
    )
