"""Persist the EventStreams resume cursor (last fully handled SSE event id)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from revert_core.logging import get_logger

log = get_logger(__name__)


class CursorStore:
    """Atomic JSON file: ``{"last_event_id": "...", "saved_at": "..."}``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> str | None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            log.warning("unreadable cursor file %s; starting from live", self.path)
            return None
        value = raw.get("last_event_id") if isinstance(raw, dict) else None
        return value if isinstance(value, str) and value else None

    def save(self, last_event_id: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = {"last_event_id": last_event_id, "saved_at": datetime.now(UTC).isoformat()}
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)  # atomic on POSIX: never a half-written cursor
