"""Prometheus metrics for the ingestor (served on REVERT_INGESTOR__METRICS_PORT)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge

EVENTS_IN = Counter("ingestor_events_in", "SSE events received from EventStreams (all wikis)")
EVENTS_OUT = Counter("ingestor_events_out", "Edits produced to edits.raw and acknowledged")
EVENTS_FILTERED = Counter("ingestor_events_filtered", "Events dropped by the wiki/ns/kind filter")
EVENTS_INVALID = Counter(
    "ingestor_events_invalid", "Events skipped as unparseable or malformed", ["reason"]
)
RECONNECTS = Counter("ingestor_reconnects", "Stream reconnects", ["reason"])
CONNECTED = Gauge("ingestor_stream_connected", "1 while the SSE stream is open")
LAST_EVENT_TS = Gauge(
    "ingestor_last_edit_timestamp_seconds", "Revision timestamp of the last produced edit"
)
