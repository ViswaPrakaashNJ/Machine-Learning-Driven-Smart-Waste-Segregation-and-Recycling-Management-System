"""Tests for simulated edge loop, servo homing safety, and offline queue recovery."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import requests

from edge.actuators import SimulatedActuator
from edge.camera import SimulatedCamera
from edge.classifier import SimulatedClassifier
from edge.config import load_settings
from edge.main import process_one_item
from edge.sensors import SimulatedUltrasonicSensor
from edge.uploader import OfflineUploader


def test_process_one_item_averages_three_frames_and_homes_actuator(tmp_path: Path) -> None:
    cfg = load_settings(Path("config/settings.yaml"))
    camera = SimulatedCamera(width=64, height=64)
    # Two frames say plastic (0.80), one says paper (0.90) -> plastic avg 0.533 < 0.70 => reject!
    classifier = SimulatedClassifier(
        classes=cfg["classes"],
        scripted_outputs=[
            {"plastic": 0.80, "paper": 0.20},
            {"plastic": 0.80, "paper": 0.20},
            {"plastic": 0.00, "paper": 0.90},
        ],
    )
    actuator = SimulatedActuator(
        bin_angles=cfg["hardware"]["servos"]["bin_angles"],
        home_angle=float(cfg["hardware"]["servos"]["home_angle"]),
    )
    sensors = {
        bin_name: SimulatedUltrasonicSensor(bin_height_cm=40.0, sensor_offset_cm=5.0)
        for bin_name in cfg["bins"]
    }
    session = MagicMock()
    session.post.side_effect = requests.ConnectionError("API offline")
    uploader = OfflineUploader(
        queue_db_path=tmp_path / "queue.db",
        api_base_url="http://127.0.0.1:9999",
        session=session,
    )

    # Keep test fast.
    cfg["camera"]["frame_interval_seconds"] = 0.0

    decision = process_one_item(
        config=cfg,
        camera=camera,
        classifier=classifier,
        actuator=actuator,
        ultrasonic_sensors=sensors,
        uploader=uploader,
        simulate=True,
    )

    assert decision.predicted_class == "plastic"
    assert decision.assigned_bin == "reject"
    assert decision.rejected is True
    assert decision.frames_averaged == 3
    # Actuator returned home after sorting.
    assert actuator.history[-2:] == ["sort:reject", "home"]
    assert actuator.current_angle == cfg["hardware"]["servos"]["home_angle"]
    # Event + bin level remain safely queued while API is offline.
    assert uploader.pending_count() == 2


def test_offline_uploader_flushes_when_api_returns(tmp_path: Path) -> None:
    session = MagicMock()
    session.post.side_effect = requests.ConnectionError("offline")

    uploader = OfflineUploader(
        queue_db_path=tmp_path / "queue.db",
        api_base_url="http://127.0.0.1:8000",
        session=session,
    )
    uploader.enqueue_event({"predicted_class": "paper", "confidence": 0.9, "assigned_bin": "dry", "threshold_used": 0.7})
    uploader.enqueue_bin_level("dry", {"fill_level_pct": 25.0})

    sent, remaining = uploader.flush()
    assert sent == 0
    assert remaining == 2

    ok_response = MagicMock(status_code=201, text="created")
    session.post.side_effect = None
    session.post.return_value = ok_response

    sent, remaining = uploader.flush()
    assert sent == 2
    assert remaining == 0
