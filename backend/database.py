"""Database engine, session factory, and initial bin seeding."""

from __future__ import annotations

import logging
import os
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.models import Base, BinLevelReading, BinStatus, SortingEvent
from edge.config import DEFAULT_CONFIG_PATH, load_settings
from edge.decision import compute_alert_level, compute_fill_level

logger = logging.getLogger(__name__)


def resolve_database_url(settings: dict[str, Any], override_url: str | None = None) -> str:
    """Resolve database URL from override, `DATABASE_URL` env var, Vercel `/tmp`, or settings.yaml."""
    if override_url:
        return override_url
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    if os.getenv("VERCEL"):
        return "sqlite:////tmp/smart_waste.db"
    return str(settings["database"]["url"])


def ensure_sqlite_parent_dir(database_url: str) -> None:
    """Ensure parent directory exists for file-backed SQLite URLs."""
    prefix = "sqlite:///"
    if database_url.startswith(prefix):
        raw_path = database_url[len(prefix) :]
        if raw_path and raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with SQLite thread-safety settings when needed."""
    ensure_sqlite_parent_dir(database_url)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


def init_db(engine: Engine, session_factory: sessionmaker[Session], settings: dict[str, Any]) -> None:
    """Create tables and ensure every configured bin has a `BinStatus` row."""
    Base.metadata.create_all(bind=engine)
    ultrasonic_bins: dict[str, dict[str, Any]] = settings["hardware"]["ultrasonic_bins"]

    with session_factory() as session:
        for bin_id in settings["bins"]:
            existing = session.get(BinStatus, bin_id)
            if existing is not None:
                continue
            bin_cfg = ultrasonic_bins.get(bin_id, {})
            session.add(
                BinStatus(
                    id=bin_id,
                    name=bin_id.replace("_", " ").title(),
                    bin_height_cm=float(bin_cfg.get("bin_height_cm", 40.0)),
                    sensor_offset_cm=float(bin_cfg.get("sensor_offset_cm", 5.0)),
                    warning_pct=float(bin_cfg.get("warning_pct", 75.0)),
                    full_pct=float(bin_cfg.get("full_pct", 90.0)),
                    fill_level_pct=0.0,
                    distance_cm=None,
                    alert_level="ok",
                )
            )
            logger.info("Seeded bin record: %s", bin_id)
        session.commit()

        if os.getenv("SEED_DEMO_DATA") == "1":
            seed_demo_data(session, settings)


def seed_demo_data(session: Session, settings: dict[str, Any]) -> None:
    """Seed realistic simulated sorting events into an empty demo database."""
    existing_count = int(session.execute(select(func.count(SortingEvent.id))).scalar_one())
    if existing_count > 0:
        return

    now = datetime.now(UTC)
    threshold = float(settings["decision"]["confidence_threshold"])
    class_to_bin: dict[str, str] = dict(settings["class_to_bin"])
    reject_bin = str(settings["decision"]["reject_bin"])
    model_version = str(settings["ml"]["model_version"])
    device_id = str(settings["project"]["device_id"])

    samples = [
        ("organic", 0.892, 48),
        ("plastic", 0.914, 42),
        ("paper", 0.845, 36),
        ("cardboard", 0.550, 31),
        ("metal", 0.930, 27),
        ("glass", 0.785, 22),
        ("special_care", 0.865, 19),
        ("other", 0.770, 15),
        ("organic", 0.862, 12),
        ("paper", 0.742, 9),
        ("plastic", 0.893, 7),
        ("glass", 0.567, 5),
        ("special_care", 0.674, 4),
        ("cardboard", 0.830, 3),
        ("metal", 0.881, 2),
        ("other", 0.728, 1),
    ]

    bin_drops: dict[str, int] = {b: 0 for b in settings["bins"]}
    for predicted_class, confidence, hours_ago in samples:
        target_bin = reject_bin if confidence < threshold else class_to_bin[predicted_class]
        bin_drops[target_bin] = bin_drops.get(target_bin, 0) + 1
        session.add(
            SortingEvent(
                timestamp=now - timedelta(hours=hours_ago),
                predicted_class=predicted_class,
                confidence=confidence,
                assigned_bin=target_bin,
                threshold_used=threshold,
                frames_averaged=int(settings["decision"]["frames_per_item"]),
                model_version=model_version,
                device_id=device_id,
                is_simulated=True,
            )
        )

    ultrasonic_bins: dict[str, dict[str, Any]] = settings["hardware"]["ultrasonic_bins"]
    for bin_id, count in bin_drops.items():
        bin_row = session.get(BinStatus, bin_id)
        if bin_row is None:
            continue
        cfg = ultrasonic_bins.get(bin_id, {})
        height = float(cfg.get("bin_height_cm", 40.0))
        offset = float(cfg.get("sensor_offset_cm", 5.0))
        base_distance = (height + offset) * 0.72
        distance_cm = round(max(offset, base_distance - count * 2.2), 2)
        fill_pct = compute_fill_level(distance_cm, height, offset)
        alert = compute_alert_level(fill_pct, bin_row.warning_pct, bin_row.full_pct)

        bin_row.distance_cm = distance_cm
        bin_row.fill_level_pct = fill_pct
        bin_row.alert_level = alert
        bin_row.updated_at = now
        session.add(
            BinLevelReading(
                bin_id=bin_id,
                fill_level_pct=fill_pct,
                distance_cm=distance_cm,
                recorded_at=now,
            )
        )

    session.commit()
    logger.info("Seeded %d demo sorting events", len(samples))


def load_backend_settings(config_path: Path | None = None) -> dict[str, Any]:
    """Load settings from explicit path, `CONFIG_PATH` env var, or default config file."""
    if config_path is not None:
        return load_settings(config_path)
    env_path = os.getenv("CONFIG_PATH")
    return load_settings(Path(env_path) if env_path else DEFAULT_CONFIG_PATH)


def build_session_dependency(
    session_factory: sessionmaker[Session],
):
    """Build a FastAPI dependency generator yielding a scoped SQLAlchemy session."""

    def get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    return get_db
