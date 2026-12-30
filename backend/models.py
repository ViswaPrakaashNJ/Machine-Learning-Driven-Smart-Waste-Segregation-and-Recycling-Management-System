"""SQLAlchemy ORM models for sorting events, bin status, and fill-level history."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Base declarative class for all backend models."""


class SortingEvent(Base):
    """Single waste item classification and sorting event."""

    __tablename__ = "sorting_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    predicted_class: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    assigned_bin: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    frames_averaged: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    device_id: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    image_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    corrected_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    corrected_bin: Mapped[str | None] = mapped_column(String(64), nullable=True)
    correction_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    corrected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BinStatus(Base):
    """Latest known fill level and geometry metadata for each physical bin."""

    __tablename__ = "bins"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    bin_height_cm: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_offset_cm: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    warning_pct: Mapped[float] = mapped_column(Float, nullable=False)
    full_pct: Mapped[float] = mapped_column(Float, nullable=False)
    fill_level_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    distance_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    alert_level: Mapped[str] = mapped_column(String(16), nullable=False, default="ok")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class BinLevelReading(Base):
    """Historical ultrasonic fill-level measurement for a bin."""

    __tablename__ = "bin_level_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bin_id: Mapped[str] = mapped_column(String(64), ForeignKey("bins.id"), nullable=False, index=True)
    fill_level_pct: Mapped[float] = mapped_column(Float, nullable=False)
    distance_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
