"""Integration tests for the FastAPI backend using an isolated temporary SQLite database."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "test_smart_waste.db"
    app = create_app(config_path=Path("config/settings.yaml"), database_url=f"sqlite:///{db_path}")
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_seeded_bins(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    bins_resp = client.get("/bins")
    assert bins_resp.status_code == 200
    bin_ids = [b["id"] for b in bins_resp.json()]
    assert bin_ids == ["wet", "dry", "special_care", "reject"]


def test_create_list_filter_and_correct_event(client: TestClient) -> None:
    ev1 = client.post(
        "/events",
        json={
            "predicted_class": "plastic",
            "confidence": 0.91,
            "assigned_bin": "dry",
            "threshold_used": 0.70,
            "frames_averaged": 3,
            "model_version": "test-v1",
            "device_id": "pi-test",
            "is_simulated": True,
        },
    )
    assert ev1.status_code == 201
    ev1_id = ev1.json()["id"]

    ev2 = client.post(
        "/events",
        json={
            "predicted_class": "organic",
            "confidence": 0.52,
            "assigned_bin": "reject",
            "threshold_used": 0.70,
            "frames_averaged": 3,
        },
    )
    assert ev2.status_code == 201
    ev2_id = ev2.json()["id"]

    # Reject unknown class
    bad = client.post(
        "/events",
        json={
            "predicted_class": "banana_peel_unknown",
            "confidence": 0.8,
            "assigned_bin": "wet",
            "threshold_used": 0.70,
        },
    )
    assert bad.status_code == 422

    # Filtering
    rejected = client.get("/events", params={"rejected_only": True})
    assert rejected.status_code == 200
    assert rejected.json()["total"] == 1
    assert rejected.json()["items"][0]["id"] == ev2_id

    # Correction derives bin from config/settings.yaml
    corr = client.post(
        f"/events/{ev2_id}/correction",
        json={"corrected_class": "organic", "note": "actually wet waste"},
    )
    assert corr.status_code == 200
    corr_data = corr.json()
    assert corr_data["corrected_class"] == "organic"
    assert corr_data["corrected_bin"] == "wet"
    assert corr_data["correction_note"] == "actually wet waste"

    # Missing event -> 404
    missing = client.post("/events/9999/correction", json={"corrected_class": "paper"})
    assert missing.status_code == 404

    # Stats check
    stats = client.get("/stats")
    assert stats.status_code == 200
    s = stats.json()
    assert s["total_events"] == 2
    assert s["rejected_events"] == 1
    assert s["reject_rate"] == 0.5
    assert s["correction_count"] == 1
    assert s["correction_match_rate"] == 1.0
    assert s["events_by_bin"]["dry"] == 1
    assert s["events_by_bin"]["reject"] == 1
    assert s["events_by_class"]["plastic"] == 1
    assert s["events_by_class"]["organic"] == 1
    assert client.get(f"/events/{ev1_id}").status_code == 200


def test_update_bin_level_from_distance_and_pct(client: TestClient) -> None:
    # Default geometry: bin_height_cm=40, sensor_offset_cm=5 -> distance 13 cm => 80% full (warning).
    upd = client.post("/bins/wet/level", json={"distance_cm": 13.0})
    assert upd.status_code == 200
    data = upd.json()
    assert data["fill_level_pct"] == 80.0
    assert data["alert_level"] == "warning"

    # Explicit full percentage.
    upd2 = client.post("/bins/dry/level", json={"fill_level_pct": 95.0})
    assert upd2.status_code == 200
    assert upd2.json()["alert_level"] == "full"

    # Missing both fields -> 422
    bad = client.post("/bins/dry/level", json={})
    assert bad.status_code == 422

    # Unknown bin -> 404
    missing = client.post("/bins/nonexistent/level", json={"fill_level_pct": 10.0})
    assert missing.status_code == 404
