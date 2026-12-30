"""Offline-resilient SQLite queue and HTTP uploader for edge telemetry."""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


class OfflineUploader:
    """Persists sorting events and bin levels locally before sending to FastAPI.

    Sorting keeps running even when the API is unreachable; queued records are
    retried automatically on subsequent flushes in FIFO order.
    """

    def __init__(
        self,
        queue_db_path: Path,
        api_base_url: str,
        timeout_seconds: float = 5.0,
        max_retries_per_flush: int = 20,
        session: requests.Session | None = None,
    ) -> None:
        self._db_path = Path(queue_db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._base_url = api_base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries_per_flush = max_retries_per_flush
        self._session = session or requests.Session()
        self._init_queue_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_queue_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS upload_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    endpoint TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def enqueue(self, endpoint: str, payload: dict[str, Any]) -> int:
        """Persist a JSON payload to the local retry queue and return its row id."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO upload_queue (endpoint, payload, created_at) VALUES (?, ?, ?)",
                (endpoint, json.dumps(payload), now),
            )
            return int(cursor.lastrowid)

    def enqueue_event(self, payload: dict[str, Any]) -> int:
        """Queue a `POST /events` payload."""
        return self.enqueue("/events", payload)

    def enqueue_bin_level(self, bin_id: str, payload: dict[str, Any]) -> int:
        """Queue a `POST /bins/{bin_id}/level` payload."""
        return self.enqueue(f"/bins/{bin_id}/level", payload)

    def pending_count(self) -> int:
        """Return number of queued requests awaiting upload."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM upload_queue").fetchone()
            return int(row["cnt"]) if row else 0

    def flush(self) -> tuple[int, int]:
        """Attempt to deliver queued records in FIFO order.

        Returns `(sent_count, remaining_count)`. Stops early on connection errors
        so the sorting loop stays responsive when the API is offline.
        """
        sent = 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, endpoint, payload, attempts FROM upload_queue ORDER BY id ASC LIMIT ?",
                (self._max_retries_per_flush,),
            ).fetchall()

        for row in rows:
            row_id = int(row["id"])
            endpoint = str(row["endpoint"])
            payload = json.loads(row["payload"])
            attempts = int(row["attempts"]) + 1
            url = f"{self._base_url}{endpoint}"

            try:
                response = self._session.post(url, json=payload, timeout=self._timeout)
                if 200 <= response.status_code < 300:
                    with self._connect() as conn:
                        conn.execute("DELETE FROM upload_queue WHERE id = ?", (row_id,))
                    sent += 1
                    continue

                error_msg = f"HTTP {response.status_code}: {response.text[:200]}"
                logger.warning("Upload rejected for %s (attempt %d): %s", endpoint, attempts, error_msg)
                self._record_attempt(row_id, attempts, error_msg)
                # Drop permanently invalid 4xx payloads other than 408/429 to avoid blocking queue.
                if 400 <= response.status_code < 500 and response.status_code not in (408, 429):
                    logger.error("Dropping non-retryable payload id=%d (%s)", row_id, error_msg)
                    with self._connect() as conn:
                        conn.execute("DELETE FROM upload_queue WHERE id = ?", (row_id,))
            except requests.RequestException as exc:
                logger.warning("API unreachable while uploading to %s: %s", endpoint, exc)
                self._record_attempt(row_id, attempts, str(exc)[:200])
                break

        remaining = self.pending_count()
        if sent:
            logger.info("Uploaded %d queued record(s); %d remaining", sent, remaining)
        return sent, remaining

    def _record_attempt(self, row_id: int, attempts: int, error_msg: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE upload_queue SET attempts = ?, last_error = ? WHERE id = ?",
                (attempts, error_msg, row_id),
            )
