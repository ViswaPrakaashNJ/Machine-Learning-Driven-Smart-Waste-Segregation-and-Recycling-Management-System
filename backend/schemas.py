"""Pydantic schemas for Smart Waste Segregation REST API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EventCreate(BaseModel):
    """Payload for `POST /events`."""

    timestamp: datetime | None = None
    predicted_class: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    assigned_bin: str = Field(min_length=1, max_length=64)
    threshold_used: float = Field(ge=0.0, le=1.0)
    frames_averaged: int = Field(ge=1, default=3)
    model_version: str = Field(min_length=1, max_length=128, default="unknown")
    device_id: str = Field(min_length=1, max_length=64, default="unknown")
    image_path: str | None = Field(default=None, max_length=256)
    is_simulated: bool = False


class EventCorrectionCreate(BaseModel):
    """Payload for `POST /events/{id}/correction`."""

    corrected_class: str = Field(min_length=1, max_length=64)
    corrected_bin: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=500)


class EventResponse(BaseModel):
    """Serialized sorting event returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    timestamp: datetime
    predicted_class: str
    confidence: float
    assigned_bin: str
    threshold_used: float
    frames_averaged: int
    model_version: str
    device_id: str
    image_path: str | None
    is_simulated: bool
    corrected_class: str | None
    corrected_bin: str | None
    correction_note: str | None
    corrected_at: datetime | None


class EventListResponse(BaseModel):
    """Paginated response for `GET /events`."""

    total: int
    limit: int
    offset: int
    items: list[EventResponse]


class BinLevelUpdate(BaseModel):
    """Payload for `POST /bins/{id}/level`.

    Provide `distance_cm` (computed via bin geometry from config) and/or `fill_level_pct`.
    """

    distance_cm: float | None = Field(default=None, ge=0.0)
    fill_level_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def require_at_least_one_metric(self) -> BinLevelUpdate:
        if self.distance_cm is None and self.fill_level_pct is None:
            raise ValueError("Provide at least one of 'distance_cm' or 'fill_level_pct'.")
        return self


class BinStatusResponse(BaseModel):
    """Serialized bin status returned by `GET /bins` and `POST /bins/{id}/level`."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    bin_height_cm: float
    sensor_offset_cm: float
    warning_pct: float
    full_pct: float
    fill_level_pct: float
    distance_cm: float | None
    alert_level: str
    updated_at: datetime


class DailyCount(BaseModel):
    """Daily sorting event count."""

    date: str
    count: int


class StatsResponse(BaseModel):
    """Aggregate statistics returned by `GET /stats`."""

    total_events: int
    rejected_events: int
    reject_rate: float
    average_confidence: float
    correction_count: int
    correction_match_rate: float | None
    events_by_bin: dict[str, int]
    events_by_class: dict[str, int]
    daily_counts: list[DailyCount]
    bins: list[BinStatusResponse]
