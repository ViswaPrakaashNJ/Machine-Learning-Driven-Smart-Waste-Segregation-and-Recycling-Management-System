"""Pure decision and bin fill-level calculation logic (no hardware or I/O)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionResult:
    """Routing decision produced from averaged frame probabilities."""

    predicted_class: str
    confidence: float
    assigned_bin: str
    rejected: bool
    reason: str
    frames_averaged: int


def average_probabilities(
    frame_probabilities: Sequence[Mapping[str, float]],
    classes: Sequence[str] | None = None,
) -> dict[str, float]:
    """Average class probability dictionaries across multiple captured frames.

    If `classes` is provided, every frame is evaluated over that ordered class list
    (missing keys contribute 0.0). Otherwise the union of keys across frames is used.
    """
    if not frame_probabilities:
        raise ValueError("frame_probabilities must contain at least one frame.")

    if classes is not None:
        if not classes:
            raise ValueError("classes must not be empty when provided.")
        class_list = list(classes)
    else:
        seen: dict[str, None] = {}
        for frame in frame_probabilities:
            for key in frame:
                seen[key] = None
        if not seen:
            raise ValueError("Frames contain no class probabilities.")
        class_list = list(seen.keys())

    count = len(frame_probabilities)
    averaged: dict[str, float] = {}
    for cls_name in class_list:
        values: list[float] = []
        for frame in frame_probabilities:
            val = float(frame.get(cls_name, 0.0))
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(
                    f"Probability for '{cls_name}' must be finite and in [0, 1], got {val}."
                )
            values.append(val)
        averaged[cls_name] = sum(values) / count
    return averaged


def decide_bin(
    probabilities: Mapping[str, float],
    class_to_bin: Mapping[str, str],
    threshold: float,
    reject_bin: str,
    frames_averaged: int = 1,
) -> DecisionResult:
    """Choose the target bin from class probabilities and confidence threshold.

    Items with confidence strictly below `threshold`, or predicting an unmapped class,
    are routed to `reject_bin` while preserving the top predicted class and confidence.
    """
    if not probabilities:
        raise ValueError("probabilities must not be empty.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}.")

    top_class, top_confidence = max(probabilities.items(), key=lambda item: (item[1], item[0]))
    if not math.isfinite(top_confidence) or top_confidence < 0.0 or top_confidence > 1.0:
        raise ValueError(f"Invalid confidence value: {top_confidence}")

    if top_confidence < threshold:
        return DecisionResult(
            predicted_class=top_class,
            confidence=float(top_confidence),
            assigned_bin=reject_bin,
            rejected=True,
            reason="below_threshold",
            frames_averaged=frames_averaged,
        )

    target_bin = class_to_bin.get(top_class)
    if target_bin is None:
        return DecisionResult(
            predicted_class=top_class,
            confidence=float(top_confidence),
            assigned_bin=reject_bin,
            rejected=True,
            reason="unmapped_class",
            frames_averaged=frames_averaged,
        )

    return DecisionResult(
        predicted_class=top_class,
        confidence=float(top_confidence),
        assigned_bin=target_bin,
        rejected=(target_bin == reject_bin),
        reason="mapped_to_reject" if target_bin == reject_bin else "confident_match",
        frames_averaged=frames_averaged,
    )


def compute_fill_level(
    distance_cm: float,
    bin_height_cm: float,
    sensor_offset_cm: float = 0.0,
) -> float:
    """Convert an HC-SR04 distance reading into a clamped fill percentage in [0, 100].

    `bin_height_cm` is the usable interior height from the bin floor to the full line.
    `sensor_offset_cm` is the gap between the sensor face and the full line (top of bin).
    """
    if not math.isfinite(distance_cm) or distance_cm < 0.0:
        raise ValueError(f"distance_cm must be finite and >= 0, got {distance_cm}.")
    if not math.isfinite(bin_height_cm) or bin_height_cm <= 0.0:
        raise ValueError(f"bin_height_cm must be finite and > 0, got {bin_height_cm}.")
    if not math.isfinite(sensor_offset_cm) or sensor_offset_cm < 0.0:
        raise ValueError(f"sensor_offset_cm must be finite and >= 0, got {sensor_offset_cm}.")

    effective_distance = distance_cm - sensor_offset_cm
    raw_pct = (1.0 - (effective_distance / bin_height_cm)) * 100.0
    return round(max(0.0, min(100.0, raw_pct)), 2)


def compute_alert_level(fill_level_pct: float, warning_pct: float, full_pct: float) -> str:
    """Classify a bin fill percentage into `ok`, `warning`, or `full`."""
    if not math.isfinite(fill_level_pct):
        raise ValueError(f"fill_level_pct must be finite, got {fill_level_pct}.")
    if warning_pct < 0.0 or full_pct > 100.0 or warning_pct >= full_pct:
        raise ValueError(
            f"Expected 0 <= warning_pct < full_pct <= 100, got warning={warning_pct}, full={full_pct}."
        )
    if fill_level_pct >= full_pct:
        return "full"
    if fill_level_pct >= warning_pct:
        return "warning"
    return "ok"
