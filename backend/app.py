"""FastAPI application for logging sorting events, bin fill levels, and stats."""

from __future__ import annotations

import logging
import os
import random
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.database import (
    build_session_dependency,
    create_db_engine,
    init_db,
    load_backend_settings,
    resolve_database_url,
)
from backend.models import BinLevelReading, BinStatus, SortingEvent
from backend.schemas import (
    BinLevelUpdate,
    BinStatusResponse,
    DailyCount,
    EventCorrectionCreate,
    EventCreate,
    EventListResponse,
    EventResponse,
    StatsResponse,
)
from edge.decision import (
    average_probabilities,
    compute_alert_level,
    compute_fill_level,
    decide_bin,
)

logger = logging.getLogger(__name__)
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def create_app(
    config_path: Path | None = None,
    database_url: str | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance backed by SQLite/SQLAlchemy."""
    settings = load_backend_settings(config_path=config_path)
    logging.basicConfig(
        level=settings.get("logging", {}).get("level", "INFO"),
        format=settings.get("logging", {}).get("format", "%(levelname)s | %(message)s"),
    )

    resolved_url = resolve_database_url(settings, override_url=database_url)
    engine = create_db_engine(resolved_url)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    get_db = build_session_dependency(session_factory)

    valid_classes = set(settings["classes"])
    valid_bins = set(settings["bins"])
    class_to_bin: dict[str, str] = dict(settings["class_to_bin"])
    reject_bin = str(settings["decision"]["reject_bin"])

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db(engine, session_factory, settings)
        logger.info("Backend initialized (db=%s)", resolved_url)
        yield
        engine.dispose()

    fastapi_app = FastAPI(
        title="Smart Waste Segregation API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.settings = settings
    fastapi_app.state.engine = engine
    fastapi_app.state.session_factory = session_factory

    @fastapi_app.get("/", include_in_schema=False)
    def root_dashboard():
        """Serve the lightweight web dashboard UI."""
        if STATIC_INDEX_PATH.exists():
            return FileResponse(STATIC_INDEX_PATH)
        return JSONResponse(
            {
                "name": settings["project"]["name"],
                "docs": "/docs",
                "health": "/health",
                "stats": "/stats",
            }
        )

    @fastapi_app.get("/health")
    def health_check() -> dict[str, object]:
        """Lightweight liveness check."""
        return {
            "status": "ok",
            "ephemeral_storage": bool(os.getenv("VERCEL") and not os.getenv("DATABASE_URL")),
            "sanitary_waste_note": str(settings["project"]["sanitary_waste_note"]),
        }

    @fastapi_app.post("/simulate", response_model=EventResponse, status_code=status.HTTP_201_CREATED)
    def simulate_single_item(db: Session = Depends(get_db)) -> SortingEvent:
        """Run one simulated 3-frame classification cycle and update the target bin level."""
        classes: list[str] = list(settings["classes"])
        frames_count = int(settings["decision"]["frames_per_item"])
        threshold = float(settings["decision"]["confidence_threshold"])
        chosen = random.choice(classes)
        low_conf = random.random() < 0.25

        frame_probs: list[dict[str, float]] = []
        for _ in range(frames_count):
            top = random.uniform(0.45, 0.66) if low_conf else random.uniform(0.76, 0.96)
            remaining = 1.0 - top
            others = [c for c in classes if c != chosen]
            weights = [random.uniform(0.1, 1.0) for _ in others]
            w_sum = sum(weights) or 1.0
            probs = {chosen: top}
            for cls_name, w in zip(others, weights, strict=True):
                probs[cls_name] = remaining * (w / w_sum)
            frame_probs.append(probs)

        averaged = average_probabilities(frame_probs, classes=classes)
        decision = decide_bin(
            probabilities=averaged,
            class_to_bin=class_to_bin,
            threshold=threshold,
            reject_bin=reject_bin,
            frames_averaged=frames_count,
        )

        now = datetime.now(UTC)
        event = SortingEvent(
            timestamp=now,
            predicted_class=decision.predicted_class,
            confidence=round(decision.confidence, 4),
            assigned_bin=decision.assigned_bin,
            threshold_used=threshold,
            frames_averaged=frames_count,
            model_version=str(settings["ml"]["model_version"]),
            device_id=f"{settings['project']['device_id']}-web-sim",
            is_simulated=True,
        )
        db.add(event)

        bin_row = db.get(BinStatus, decision.assigned_bin)
        if bin_row is not None:
            current_dist = (
                bin_row.distance_cm
                if bin_row.distance_cm is not None
                else (bin_row.bin_height_cm + bin_row.sensor_offset_cm) * 0.85
            )
            new_dist = round(max(bin_row.sensor_offset_cm, current_dist - 1.5), 2)
            new_pct = compute_fill_level(new_dist, bin_row.bin_height_cm, bin_row.sensor_offset_cm)
            bin_row.distance_cm = new_dist
            bin_row.fill_level_pct = new_pct
            bin_row.alert_level = compute_alert_level(
                new_pct, bin_row.warning_pct, bin_row.full_pct
            )
            bin_row.updated_at = now
            db.add(
                BinLevelReading(
                    bin_id=bin_row.id,
                    fill_level_pct=new_pct,
                    distance_cm=new_dist,
                    recorded_at=now,
                )
            )

        db.commit()
        db.refresh(event)
        return event

    @fastapi_app.post("/events", response_model=EventResponse, status_code=status.HTTP_201_CREATED)
    def create_event(payload: EventCreate, db: Session = Depends(get_db)) -> SortingEvent:
        """Record a waste sorting event emitted by the edge device."""
        if payload.predicted_class not in valid_classes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown predicted_class '{payload.predicted_class}'.",
            )
        if payload.assigned_bin not in valid_bins:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown assigned_bin '{payload.assigned_bin}'.",
            )

        event = SortingEvent(
            timestamp=payload.timestamp or datetime.now(UTC),
            predicted_class=payload.predicted_class,
            confidence=payload.confidence,
            assigned_bin=payload.assigned_bin,
            threshold_used=payload.threshold_used,
            frames_averaged=payload.frames_averaged,
            model_version=payload.model_version,
            device_id=payload.device_id,
            image_path=payload.image_path,
            is_simulated=payload.is_simulated,
        )
        db.add(event)
        db.commit()
        db.refresh(event)
        return event

    @fastapi_app.get("/events", response_model=EventListResponse)
    def list_events(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        assigned_bin: str | None = Query(default=None, alias="bin"),
        predicted_class: str | None = Query(default=None),
        rejected_only: bool = Query(default=False),
        corrected_only: bool = Query(default=False),
        db: Session = Depends(get_db),
    ) -> EventListResponse:
        """List sorting events in reverse chronological order with optional filters."""
        query = select(SortingEvent)
        count_query = select(func.count(SortingEvent.id))

        if assigned_bin is not None:
            query = query.where(SortingEvent.assigned_bin == assigned_bin)
            count_query = count_query.where(SortingEvent.assigned_bin == assigned_bin)
        if predicted_class is not None:
            query = query.where(SortingEvent.predicted_class == predicted_class)
            count_query = count_query.where(SortingEvent.predicted_class == predicted_class)
        if rejected_only:
            query = query.where(SortingEvent.assigned_bin == reject_bin)
            count_query = count_query.where(SortingEvent.assigned_bin == reject_bin)
        if corrected_only:
            query = query.where(SortingEvent.corrected_class.is_not(None))
            count_query = count_query.where(SortingEvent.corrected_class.is_not(None))

        total = int(db.execute(count_query).scalar_one())
        items = list(
            db.execute(
                query.order_by(SortingEvent.timestamp.desc(), SortingEvent.id.desc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        return EventListResponse(total=total, limit=limit, offset=offset, items=items)

    @fastapi_app.get("/events/{event_id}", response_model=EventResponse)
    def get_event(event_id: int, db: Session = Depends(get_db)) -> SortingEvent:
        """Retrieve a single sorting event by ID."""
        event = db.get(SortingEvent, event_id)
        if event is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Event {event_id} not found.",
            )
        return event

    @fastapi_app.post("/events/{event_id}/correction", response_model=EventResponse)
    def correct_event(
        event_id: int,
        payload: EventCorrectionCreate,
        db: Session = Depends(get_db),
    ) -> SortingEvent:
        """Apply a human label correction to a sorting event."""
        event = db.get(SortingEvent, event_id)
        if event is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Event {event_id} not found.",
            )
        if payload.corrected_class not in valid_classes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown corrected_class '{payload.corrected_class}'.",
            )

        derived_bin = payload.corrected_bin or class_to_bin[payload.corrected_class]
        if derived_bin not in valid_bins:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown corrected_bin '{derived_bin}'.",
            )

        event.corrected_class = payload.corrected_class
        event.corrected_bin = derived_bin
        event.correction_note = payload.note
        event.corrected_at = datetime.now(UTC)
        db.commit()
        db.refresh(event)
        return event

    @fastapi_app.get("/bins", response_model=list[BinStatusResponse])
    def list_bins(db: Session = Depends(get_db)) -> list[BinStatus]:
        """List all configured bins and their latest fill levels."""
        order = {name: idx for idx, name in enumerate(settings["bins"])}
        bins = list(db.execute(select(BinStatus)).scalars().all())
        bins.sort(key=lambda b: order.get(b.id, 999))
        return bins

    @fastapi_app.post("/bins/{bin_id}/level", response_model=BinStatusResponse)
    def update_bin_level(
        bin_id: str,
        payload: BinLevelUpdate,
        db: Session = Depends(get_db),
    ) -> BinStatus:
        """Update bin fill level from an ultrasonic distance reading or explicit percentage."""
        bin_row = db.get(BinStatus, bin_id)
        if bin_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Bin '{bin_id}' not found.",
            )

        if payload.fill_level_pct is not None:
            fill_pct = round(float(payload.fill_level_pct), 2)
        else:
            assert payload.distance_cm is not None
            fill_pct = compute_fill_level(
                distance_cm=payload.distance_cm,
                bin_height_cm=bin_row.bin_height_cm,
                sensor_offset_cm=bin_row.sensor_offset_cm,
            )

        alert = compute_alert_level(
            fill_level_pct=fill_pct,
            warning_pct=bin_row.warning_pct,
            full_pct=bin_row.full_pct,
        )
        now = datetime.now(UTC)

        bin_row.fill_level_pct = fill_pct
        bin_row.distance_cm = payload.distance_cm
        bin_row.alert_level = alert
        bin_row.updated_at = now

        db.add(
            BinLevelReading(
                bin_id=bin_id,
                fill_level_pct=fill_pct,
                distance_cm=payload.distance_cm,
                recorded_at=now,
            )
        )
        db.commit()
        db.refresh(bin_row)
        return bin_row

    @fastapi_app.get("/stats", response_model=StatsResponse)
    def get_stats(db: Session = Depends(get_db)) -> StatsResponse:
        """Return aggregate sorting counts, reject rate, confidence, corrections, and bin levels."""
        events = list(db.execute(select(SortingEvent)).scalars().all())
        bins = list_bins(db=db)

        total = len(events)
        if total == 0:
            return StatsResponse(
                total_events=0,
                rejected_events=0,
                reject_rate=0.0,
                average_confidence=0.0,
                correction_count=0,
                correction_match_rate=None,
                events_by_bin={name: 0 for name in settings["bins"]},
                events_by_class={name: 0 for name in settings["classes"]},
                daily_counts=[],
                bins=bins,
            )

        bin_counter: Counter[str] = Counter(e.assigned_bin for e in events)
        class_counter: Counter[str] = Counter(e.predicted_class for e in events)
        daily_counter: Counter[str] = Counter(e.timestamp.strftime("%Y-%m-%d") for e in events)

        rejected = sum(1 for e in events if e.assigned_bin == reject_bin)
        avg_conf = sum(e.confidence for e in events) / total

        corrected_events = [e for e in events if e.corrected_class is not None]
        correction_count = len(corrected_events)
        correction_match_rate: float | None = None
        if correction_count > 0:
            matches = sum(1 for e in corrected_events if e.predicted_class == e.corrected_class)
            correction_match_rate = round(matches / correction_count, 4)

        return StatsResponse(
            total_events=total,
            rejected_events=rejected,
            reject_rate=round(rejected / total, 4),
            average_confidence=round(avg_conf, 4),
            correction_count=correction_count,
            correction_match_rate=correction_match_rate,
            events_by_bin={name: bin_counter.get(name, 0) for name in settings["bins"]},
            events_by_class={name: class_counter.get(name, 0) for name in settings["classes"]},
            daily_counts=[
                DailyCount(date=day, count=daily_counter[day]) for day in sorted(daily_counter)
            ],
            bins=bins,
        )

    return fastapi_app


app = create_app()
