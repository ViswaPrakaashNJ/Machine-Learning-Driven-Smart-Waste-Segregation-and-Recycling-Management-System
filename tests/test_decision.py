"""Unit tests for pure decision logic and bin fill-level calculations."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from edge.config import load_settings
from edge.decision import (
    average_probabilities,
    compute_alert_level,
    compute_fill_level,
    decide_bin,
)


def test_settings_yaml_loads_and_maps_all_classes() -> None:
    cfg = load_settings(Path("config/settings.yaml"))
    classes = set(cfg["classes"])
    mapped = set(cfg["class_to_bin"].keys())
    assert classes == mapped
    assert cfg["decision"]["confidence_threshold"] == 0.70
    assert cfg["decision"]["frames_per_item"] == 3


def test_average_probabilities_over_three_frames() -> None:
    frames = [
        {"plastic": 0.9, "paper": 0.1},
        {"plastic": 0.6, "paper": 0.4},
        {"plastic": 0.9, "paper": 0.1},
    ]
    avg = average_probabilities(frames, classes=["plastic", "paper", "metal"])
    assert math.isclose(avg["plastic"], 0.8, rel_tol=1e-6)
    assert math.isclose(avg["paper"], 0.2, rel_tol=1e-6)
    assert avg["metal"] == 0.0


def test_average_probabilities_rejects_empty_and_out_of_range() -> None:
    with pytest.raises(ValueError):
        average_probabilities([])
    with pytest.raises(ValueError):
        average_probabilities([{"plastic": 1.2}])
    with pytest.raises(ValueError):
        average_probabilities([{"plastic": -0.1}])


def test_decide_bin_routes_above_and_equal_threshold() -> None:
    mapping = {"organic": "wet", "plastic": "dry", "special_care": "special_care", "other": "reject"}

    res = decide_bin({"organic": 0.70, "plastic": 0.30}, mapping, threshold=0.70, reject_bin="reject")
    assert res.predicted_class == "organic"
    assert res.assigned_bin == "wet"
    assert res.rejected is False
    assert res.reason == "confident_match"

    other_res = decide_bin({"other": 0.92, "plastic": 0.08}, mapping, threshold=0.70, reject_bin="reject")
    assert other_res.assigned_bin == "reject"
    assert other_res.rejected is True
    assert other_res.reason == "mapped_to_reject"


def test_decide_bin_rejects_below_threshold_preserving_prediction() -> None:
    mapping = {"plastic": "dry", "paper": "dry"}
    res = decide_bin({"plastic": 0.699, "paper": 0.301}, mapping, threshold=0.70, reject_bin="reject", frames_averaged=3)
    assert res.predicted_class == "plastic"
    assert math.isclose(res.confidence, 0.699, rel_tol=1e-6)
    assert res.assigned_bin == "reject"
    assert res.rejected is True
    assert res.reason == "below_threshold"
    assert res.frames_averaged == 3


def test_decide_bin_rejects_unmapped_class() -> None:
    res = decide_bin({"unknown_item": 0.95}, {"plastic": "dry"}, threshold=0.70, reject_bin="reject")
    assert res.assigned_bin == "reject"
    assert res.rejected is True
    assert res.reason == "unmapped_class"


def test_compute_fill_level_geometry_and_clamping() -> None:
    # Usable height = 40 cm, sensor offset = 5 cm (sensor face to full line).
    assert compute_fill_level(distance_cm=45.0, bin_height_cm=40.0, sensor_offset_cm=5.0) == 0.0
    assert compute_fill_level(distance_cm=25.0, bin_height_cm=40.0, sensor_offset_cm=5.0) == 50.0
    assert compute_fill_level(distance_cm=5.0, bin_height_cm=40.0, sensor_offset_cm=5.0) == 100.0
    # Clamping beyond empty / full lines.
    assert compute_fill_level(distance_cm=60.0, bin_height_cm=40.0, sensor_offset_cm=5.0) == 0.0
    assert compute_fill_level(distance_cm=2.0, bin_height_cm=40.0, sensor_offset_cm=5.0) == 100.0


def test_compute_fill_level_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_fill_level(-1.0, 40.0, 5.0)
    with pytest.raises(ValueError):
        compute_fill_level(10.0, 0.0, 5.0)
    with pytest.raises(ValueError):
        compute_fill_level(10.0, 40.0, -2.0)


def test_compute_alert_level() -> None:
    assert compute_alert_level(40.0, warning_pct=75.0, full_pct=90.0) == "ok"
    assert compute_alert_level(75.0, warning_pct=75.0, full_pct=90.0) == "warning"
    assert compute_alert_level(90.0, warning_pct=75.0, full_pct=90.0) == "full"
    with pytest.raises(ValueError):
        compute_alert_level(50.0, warning_pct=90.0, full_pct=75.0)
