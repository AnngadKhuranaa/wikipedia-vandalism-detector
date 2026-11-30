"""Prometheus metrics for the API (served at /metrics on the API's own port)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge

WS_CLIENTS = Gauge("api_ws_clients", "Connected /ws/live clients")
WS_DROPPED = Counter("api_ws_dropped", "Messages dropped because a client's queue was full")
WS_DUPLICATES = Counter("api_ws_duplicates", "Redelivered feed messages not sent again")
FEED_MESSAGES = Counter("api_feed_messages", "Messages read from Kafka for /ws/live", ["channel"])
FEED_INVALID = Counter("api_feed_invalid", "Feed messages skipped as invalid JSON")
DIFF_ERRORS = Counter("api_diff_errors", "Diffs that could not be fetched from MediaWiki")
LOGINS = Counter("api_logins", "Login attempts", ["outcome"])  # ok | failed
