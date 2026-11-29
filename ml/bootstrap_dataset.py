"""Bootstrap training set from the MediaWiki recent changes API (SPEC §8).

Before live data piles up, the first model is trained on the last ~30 days of
enwiki article edits (recent changes keeps exactly 30 days). Two stages, both
safe to interrupt and run again::

    python ml/bootstrap_dataset.py            # fetch, then build
    python ml/bootstrap_dataset.py fetch      # only download (resumable)
    python ml/bootstrap_dataset.py build      # only recompute dataset + report

**fetch**: walks ``list=recentchanges`` oldest -> newest over a window fixed on
the first run (namespace 0, ``rctype=edit``: page creations are left out, as the
ingestor does live). Requests are serial and paced, and send the config
User-Agent and ``maxlag``. They back off on 429 / 5xx / maxlag. Each
``pages_per_part`` API pages are written to a numbered raw Parquet part, and
then the cursor (the API's ``rccontinue = "<timestamp>|<rcid>"``, a time cursor)
is saved atomically. A crash replays at most one part, which is rewritten to the
same file name, so there are no duplicates.

**build**: labels and features, in the same terms as live:

- *Revert ranges.* recent changes has tags but not the revert's target range.
  An edit tagged ``mw-reverted`` is assigned to the first revert (``mw-rollback``
  / ``mw-undo`` / ``mw-manual-revert``) after it on its page. MediaWiki tags every
  revision a revert undid, so the reverted edits are the consecutive run just
  before the revert. That gives each revert the ``[oldest, newest]`` range the
  ingestor stores live, which ``user_previously_reverted`` needs.
- *Labels* (as the labeler will assign them): VANDALISM if reverted within
  ``labeler.revert_horizon_hours``, OK if not, ``None`` (pending) if the horizon
  had not passed when the row was fetched. Reverted later than the horizon -> OK,
  as the live labeler would have seen it. Reverts include good-faith mistakes, so
  the labels are noisy (SPEC §8).
- *Features* come from ``revert_core.extract_stage1``. Rolling counts come from
  ``revert_core.rolling.HistoryIndex``, which has the same point-in-time
  semantics as the worker's SQL. Each UTC day is computed against a trimmed
  history (the last ``max(window)`` of edits, plus older edits that were reverted
  and their reverts), so memory stays bounded. Every edit the rolling definition
  can look at is in that history, so the result equals a full-history run.

Output in ``bootstrap.output_dir``: ``dataset.parquet``, ``report.json``, ``REPORT.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, cast

import httpx2
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from revert_core.backoff import Backoff
from revert_core.config import Settings, WikimediaSettings, get_settings
from revert_core.features import FEATURE_VERSION, Stage1Features, extract_stage1
from revert_core.logging import configure_logging, get_logger
from revert_core.rolling import HistoryIndex, RollingWindows

log = get_logger("ml.bootstrap")

# MediaWiki change tags (software-defined names, not tunables).
REVERTED_TAG = "mw-reverted"
REVERT_TAGS = {"mw-rollback": "rollback", "mw-undo": "undo", "mw-manual-revert": "manual"}

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
RETRYABLE_API_ERRORS = frozenset({"maxlag", "ratelimited", "internal_api_error_DBQueryError"})
RC_PROPS = "title|ids|sizes|flags|user|userid|timestamp|comment|tags"

TS = pa.timestamp("us", tz="UTC")
RAW_SCHEMA = pa.schema(
    [
        ("rev_id", pa.int64()),
        ("rc_id", pa.int64()),
        ("ts", TS),
        ("page_id", pa.int64()),
        ("page_title", pa.string()),
        ("user_name", pa.string()),
        ("user_id", pa.int64()),
        ("user_is_anon", pa.bool_()),
        ("user_is_bot", pa.bool_()),
        ("is_minor", pa.bool_()),
        ("comment", pa.string()),
        ("old_len", pa.int64()),
        ("new_len", pa.int64()),
        ("byte_delta", pa.int64()),
        ("parent_rev_id", pa.int64()),
        ("tags", pa.list_(pa.string())),
        ("fetched_at", TS),
    ]
)

_ARROW_BY_ANNOTATION = {"int": pa.int64(), "float": pa.float64(), "bool": pa.bool_()}
FEATURE_FIELDS = [(f.name, _ARROW_BY_ANNOTATION[str(f.type)]) for f in fields(Stage1Features)]

DATASET_SCHEMA = pa.schema(
    [
        ("rev_id", pa.int64()),
        ("ts", TS),
        ("page_id", pa.int64()),
        ("page_title", pa.string()),
        ("user_name", pa.string()),
        ("user_id", pa.int64()),
        ("comment", pa.string()),
        ("old_len", pa.int64()),
        ("new_len", pa.int64()),
        ("parent_rev_id", pa.int64()),
        ("tags", pa.list_(pa.string())),
        ("is_revert", pa.bool_()),
        ("revert_method", pa.string()),
        ("reverted_rev_ids", pa.list_(pa.int64())),
        *FEATURE_FIELDS,
        ("feature_version", pa.int32()),
        # Hours of fetched history before this edit. Rolling features of edits
        # early in the window are undercounted (see the report's warm-up section).
        ("history_hours", pa.float64()),
        ("is_reverted", pa.bool_()),  # carries the mw-reverted tag (any delay)
        ("reverted_by_rev_id", pa.int64()),  # inferred revert, if found
        ("revert_delay_seconds", pa.float64()),
        ("label", pa.string()),  # VANDALISM | OK | None = horizon not reached yet
        ("fetched_at", TS),
    ]
)


# ---- parsing ---------------------------------------------------------------------


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def iso(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_rc(rc: Mapping[str, Any], fetched_at: datetime) -> dict[str, Any] | None:
    """One ``list=recentchanges`` entry -> raw row, mapped like the ingestor maps events.

    Returns None for anything that is not a visible article edit.
    """
    if rc.get("type") != "edit" or rc.get("ns") != 0:
        return None
    rev_id, page_id, new_len = rc.get("revid"), rc.get("pageid"), rc.get("newlen")
    if not rev_id or not page_id or not isinstance(new_len, int):
        return None
    # Hidden (suppressed) user: no name, no id and not anon, as in the ingestor.
    hidden = bool(rc.get("userhidden")) or "user" not in rc
    user_id = None if hidden else (rc.get("userid") or None)
    old_len = rc.get("oldlen") if isinstance(rc.get("oldlen"), int) else None
    return {
        "rev_id": rev_id,
        "rc_id": rc.get("rcid"),
        "ts": parse_ts(rc["timestamp"]),
        "page_id": page_id,
        "page_title": rc.get("title", ""),
        "user_name": None if hidden else rc["user"],
        "user_id": user_id,
        # Temporary accounts (enwiki's replacement for IP editing) or a leftover IP edit.
        "user_is_anon": not hidden
        and (bool(rc.get("temp")) or bool(rc.get("anon")) or not user_id),
        # RC's "bot" = edit made with the bot right; live uses the bot flag / group.
        "user_is_bot": bool(rc.get("bot")),
        "is_minor": bool(rc.get("minor")),
        "comment": "" if rc.get("commenthidden") else (rc.get("comment") or ""),
        "old_len": old_len,
        "new_len": new_len,
        "byte_delta": new_len - (old_len or 0),
        "parent_rev_id": rc.get("old_revid") or None,
        "tags": list(rc.get("tags") or []),
        "fetched_at": fetched_at,
    }


def revert_method(tags: Sequence[str]) -> str | None:
    """Revert method from the edit's own tags (first match in REVERT_TAGS order)."""
    for tag, method in REVERT_TAGS.items():
        if tag in tags:
            return method
    return None


# ---- API client -------------------------------------------------------------------


class ApiError(Exception):
    """Non-retryable API failure, or retries exhausted."""


def _retry_after(response: httpx2.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError):
            return None


class MediaWikiClient:
    """Serial, paced Action API GETs with retries (CLAUDE.md etiquette rules)."""

    def __init__(
        self,
        http: httpx2.Client,
        wm: WikimediaSettings,
        interval_seconds: float,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.http = http
        self.wm = wm
        self.interval = interval_seconds
        self.sleep = sleep
        self.clock = clock
        self.requests = 0
        self.retries = 0
        self._last: float | None = None

    def _pace(self) -> None:
        if self._last is not None:
            wait = self.interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def query(self, params: Mapping[str, str]) -> dict[str, Any]:
        full = {"format": "json", "formatversion": "2", "maxlag": str(self.wm.maxlag_seconds)}
        full.update(params)
        backoff = Backoff(self.wm.backoff_initial_seconds, self.wm.backoff_max_seconds)
        failures = 0
        while True:
            self._pace()
            self.requests += 1
            retry_after: float | None = None
            try:
                response = self.http.get(self.wm.api_url, params=full)
            except httpx2.TransportError as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    data: dict[str, Any] = response.json()
                    error = data.get("error")
                    if not error:
                        return data
                    code = error.get("code", "")
                    if code not in RETRYABLE_API_ERRORS:
                        raise ApiError(f"API error {code}: {error.get('info', '')}")
                    reason, retry_after = f"api error {code}", _retry_after(response)
                elif response.status_code in RETRYABLE_STATUS:
                    reason, retry_after = f"HTTP {response.status_code}", _retry_after(response)
                else:
                    raise ApiError(f"HTTP {response.status_code}: {response.text[:200]}")
            failures += 1
            self.retries += 1
            if failures > self.wm.max_retries:
                raise ApiError(f"giving up after {failures} attempts: {reason}")
            delay = backoff.next_delay(retry_after)
            log.warning("retrying in %.1fs (%s)", delay, reason)
            self.sleep(delay)


# ---- fetch (resumable) -----------------------------------------------------------


@dataclass
class FetchState:
    window_start: str
    window_end: str
    # The API's continuation object; rccontinue = "<YYYYMMDDHHMMSS>|<rcid>".
    continue_params: dict[str, str] | None = None
    last_ts: str | None = None  # newest row saved so far (human-readable cursor)
    next_part: int = 0
    rows: int = 0
    requests: int = 0
    done: bool = False

    @classmethod
    def load(cls, path: Path) -> FetchState | None:
        if not path.exists():
            return None
        return cls(**json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        _atomic_write(path, json.dumps(asdict(self), indent=2).encode())


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_part(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=RAW_SCHEMA), tmp)
    os.replace(tmp, path)


def fetch(
    client: MediaWikiClient,
    settings: Settings,
    out_dir: Path,
    days: float,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> FetchState:
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "fetch_state.json"
    state = FetchState.load(state_path)
    if state is None:
        end = now().replace(microsecond=0)
        state = FetchState(window_start=iso(end - timedelta(days=days)), window_end=iso(end))
        state.save(state_path)
        log.info("new fetch window %s -> %s", state.window_start, state.window_end)
    elif state.done:
        log.info("fetch already complete (%d rows); delete %s to refetch", state.rows, out_dir)
        return state
    else:
        log.info("resuming fetch at %s (%d rows so far)", state.last_ts, state.rows)

    base = {
        "action": "query",
        "list": "recentchanges",
        "rcnamespace": str(settings.wikimedia.namespace),
        "rctype": "edit",
        "rcdir": "newer",
        "rcstart": state.window_start,
        "rcend": state.window_end,
        "rclimit": str(settings.bootstrap.rc_limit),
        "rcprop": RC_PROPS,
    }
    start, end = parse_ts(state.window_start), parse_ts(state.window_end)
    cursor = state.continue_params
    buffer: list[dict[str, Any]] = []
    pages = 0
    requests_before = client.requests
    while True:
        data = client.query({**base, **(cursor or {})})
        fetched_at = now()
        for rc in data.get("query", {}).get("recentchanges", []):
            row = parse_rc(rc, fetched_at)
            if row is not None:
                buffer.append(row)
        cursor = data.get("continue")
        pages += 1
        if cursor is not None and pages < settings.bootstrap.pages_per_part:
            continue
        # Part first, cursor second: a crash in between rewrites the same part.
        if buffer:
            _write_part(raw_dir / f"part-{state.next_part:05d}.parquet", buffer)
            state.next_part += 1
            state.rows += len(buffer)
            state.last_ts = iso(buffer[-1]["ts"])
        state.continue_params = cursor
        state.requests += client.requests - requests_before
        requests_before = client.requests
        state.done = cursor is None
        state.save(state_path)
        if state.last_ts:
            covered = (parse_ts(state.last_ts) - start) / (end - start)
            log.info("saved %d rows, up to %s (%.1f%%)", state.rows, state.last_ts, 100 * covered)
        buffer, pages = [], 0
        if state.done:
            log.info("fetch complete: %d rows in %d requests", state.rows, state.requests)
            return state


# ---- revert inference + labels -------------------------------------------------

IS_REVERT = 1
IS_REVERTED = 2


@dataclass(frozen=True)
class RevertLinks:
    # row index of a revert -> (oldest, newest) rev_id it reverted
    ranges: dict[int, tuple[int, int]]
    # row index of a reverted edit -> row index of the revert that reverted it
    reverted_by: dict[int, int]


def infer_reverts(
    page_ids: Sequence[int], rev_ids: Sequence[int], flags: Sequence[int]
) -> RevertLinks:
    """Link ``mw-reverted`` edits to the revert that undid them (see module docstring).

    Per page in rev_id order: a run of consecutive reverted edits ends at the next
    revert, which gets the run as its range. Any other edit breaks the run. A
    revert that was itself reverted starts the next run.
    """
    revert_pages = {page_ids[i] for i, f in enumerate(flags) if f & IS_REVERT}
    by_page: dict[int, list[int]] = defaultdict(list)
    for i, page in enumerate(page_ids):
        if page in revert_pages:
            by_page[page].append(i)
    ranges: dict[int, tuple[int, int]] = {}
    reverted_by: dict[int, int] = {}
    for rows in by_page.values():
        rows.sort(key=rev_ids.__getitem__)
        run: list[int] = []
        for i in rows:
            f = flags[i]
            if f & IS_REVERT:
                if run:
                    ranges[i] = (rev_ids[run[0]], rev_ids[run[-1]])
                    for u in run:
                        reverted_by[u] = i
                run = []
            if f & IS_REVERTED:
                run.append(i)
            elif not f & IS_REVERT:
                run = []
    return RevertLinks(ranges=ranges, reverted_by=reverted_by)


def auto_label(
    is_reverted: bool,
    revert_delay: timedelta | None,
    age_at_fetch: timedelta,
    horizon: timedelta,
) -> str | None:
    """Label the live labeler would give: reverted within the horizon -> VANDALISM."""
    if is_reverted and (revert_delay is None or revert_delay <= horizon):
        return "VANDALISM"
    if age_at_fetch < horizon:
        return None  # could still be reverted within the horizon
    return "OK"


# ---- build -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BootstrapEdit:
    """A fetched edit; satisfies ``EditLike`` and ``HistoryEdit``."""

    rev_id: int
    ts: datetime
    page_id: int
    user_name: str | None
    user_is_anon: bool
    user_is_bot: bool
    is_minor: bool
    comment: str
    old_len: int | None
    new_len: int
    byte_delta: int
    parent_rev_id: int | None
    is_revert: bool
    reverted_rev_ids: list[int] | None


@dataclass(frozen=True, slots=True)
class _HistoryOnly:
    """Older edit that only serves as history (``HistoryEdit``)."""

    rev_id: int
    ts: datetime
    page_id: int
    user_name: str | None
    is_revert: bool
    reverted_rev_ids: list[int] | None


def load_raw(raw_dir: Path) -> pa.Table:
    parts = sorted(raw_dir.glob("part-*.parquet"))
    if not parts:
        raise SystemExit(f"no raw parts in {raw_dir}; run the fetch stage first")
    table = pa.concat_tables(pq.read_table(p, schema=RAW_SCHEMA) for p in parts)
    if pc.count_distinct(table["rev_id"]).as_py() != table.num_rows:
        # Keep the latest fetch of each revision (its tags are the most recent).
        table = table.append_column("_i", pa.array(range(table.num_rows), pa.int64()))
        keep = table.group_by("rev_id", use_threads=False).aggregate([("_i", "max")])
        table = table.take(keep["_i_max"]).drop_columns(["_i"])
    return table.sort_by([("ts", "ascending"), ("rev_id", "ascending")])


def _column(table: pa.Table, name: str) -> list[Any]:
    return cast(list[Any], table[name].to_pylist())


def build(settings: Settings, out_dir: Path) -> dict[str, Any]:
    state = FetchState.load(out_dir / "fetch_state.json")
    if state is None:
        raise SystemExit(f"no fetch state in {out_dir}; run the fetch stage first")
    if not state.done:
        log.warning("fetch is incomplete (up to %s): building a partial dataset", state.last_ts)
    table = load_raw(out_dir / "raw")
    n = table.num_rows
    log.info("building features for %d edits", n)

    # Compact per-row skeleton; full rows are materialised one day at a time.
    rev_ids: list[int] = _column(table, "rev_id")
    page_ids: list[int] = _column(table, "page_id")
    ts_s = [t.timestamp() for t in _column(table, "ts")]
    fetched_s = [t.timestamp() for t in _column(table, "fetched_at")]
    flags = bytearray(n)
    methods: list[str | None] = [None] * n
    offset = 0
    for batch in table.select(["tags"]).to_batches(max_chunksize=200_000):
        for j, tags in enumerate(batch.column(0).to_pylist()):
            method = revert_method(tags)
            methods[offset + j] = method
            flags[offset + j] = (IS_REVERT if method else 0) | (
                IS_REVERTED if REVERTED_TAG in tags else 0
            )
        offset += batch.num_rows
    links = infer_reverts(page_ids, rev_ids, flags)

    windows = RollingWindows.from_settings(settings.scoring)
    count_window = max(windows.page_short, windows.page_long, windows.user_recent)
    lookback = max(windows.user_reverted_lookback, count_window)
    horizon = timedelta(hours=settings.labeler.revert_horizon_hours)
    # Rows that matter beyond the count windows: reverted edits and their reverts.
    revert_related = sorted(set(links.reverted_by) | set(links.ranges))
    data_start_s = parse_ts(state.window_start).timestamp()

    def ranges_of(i: int) -> list[int] | None:
        r = links.ranges.get(i)
        return sorted({r[0], r[1]}) if r else None

    out_path = out_dir / "dataset.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")
    report = _ReportBuilder(state, settings)
    first_day = datetime.fromtimestamp(ts_s[0], UTC).replace(hour=0, minute=0, second=0)
    with pq.ParquetWriter(tmp_path, DATASET_SCHEMA) as writer:
        day = first_day
        while (t0 := bisect_left(ts_s, day.timestamp())) < n:
            next_day = day + timedelta(days=1)
            t1 = bisect_left(ts_s, next_day.timestamp())
            day, d0 = next_day, day
            if t0 == t1:
                continue
            h0 = bisect_left(ts_s, (d0 - count_window).timestamp())
            lb0 = bisect_left(ts_s, (d0 - lookback).timestamp())
            old = revert_related[bisect_left(revert_related, lb0) : bisect_left(revert_related, h0)]
            hist_idx = [*old, *range(h0, t1)]
            sub = table.take(pa.array(hist_idx, pa.int64()))
            cols = {name: sub[name].to_pylist() for name in sub.column_names}
            k0 = len(hist_idx) - (t1 - t0)  # first target row within sub
            history: list[BootstrapEdit | _HistoryOnly] = [
                _HistoryOnly(
                    rev_id=rev_ids[i],
                    ts=cols["ts"][k],
                    page_id=page_ids[i],
                    user_name=cols["user_name"][k],
                    is_revert=bool(flags[i] & IS_REVERT),
                    reverted_rev_ids=ranges_of(i),
                )
                for k, i in enumerate(hist_idx[:k0])
            ]
            targets = [
                BootstrapEdit(
                    rev_id=rev_ids[i],
                    ts=cols["ts"][k],
                    page_id=page_ids[i],
                    user_name=cols["user_name"][k],
                    user_is_anon=cols["user_is_anon"][k],
                    user_is_bot=cols["user_is_bot"][k],
                    is_minor=cols["is_minor"][k],
                    comment=cols["comment"][k],
                    old_len=cols["old_len"][k],
                    new_len=cols["new_len"][k],
                    byte_delta=cols["byte_delta"][k],
                    parent_rev_id=cols["parent_rev_id"][k],
                    is_revert=bool(flags[i] & IS_REVERT),
                    reverted_rev_ids=ranges_of(i),
                )
                for k, i in enumerate(hist_idx[k0:], start=k0)
            ]
            index = HistoryIndex([*history, *targets], windows)

            out: dict[str, list[Any]] = {name: [] for name in DATASET_SCHEMA.names}
            for k, edit in enumerate(targets, start=k0):
                i = hist_idx[k]
                features = extract_stage1(edit, index.counts_for(edit)).as_dict()
                by = links.reverted_by.get(i)
                delay = timedelta(seconds=ts_s[by] - ts_s[i]) if by is not None else None
                is_reverted = bool(flags[i] & IS_REVERTED)
                label = auto_label(
                    is_reverted, delay, timedelta(seconds=fetched_s[i] - ts_s[i]), horizon
                )
                row: dict[str, Any] = {
                    **{c: cols[c][k] for c in DATASET_SCHEMA.names if c in cols},
                    **features,
                    "is_revert": edit.is_revert,
                    "revert_method": methods[i],
                    "reverted_rev_ids": edit.reverted_rev_ids,
                    "feature_version": FEATURE_VERSION,
                    "history_hours": (ts_s[i] - data_start_s) / 3600,
                    "is_reverted": is_reverted,
                    "reverted_by_rev_id": rev_ids[by] if by is not None else None,
                    "revert_delay_seconds": delay.total_seconds() if delay is not None else None,
                    "label": label,
                }
                for name in out:
                    out[name].append(row[name])
                report.add(row, late_revert=is_reverted and label == "OK")
            writer.write_table(pa.Table.from_pydict(out, schema=DATASET_SCHEMA))
            log.info("%s: %d edits", d0.date(), t1 - t0)
    os.replace(tmp_path, out_path)

    result = report.finish(windows, reverts_total=sum(1 for f in flags if f & IS_REVERT))
    result["reverts"]["with_inferred_range"] = len(links.ranges)
    _atomic_write(out_dir / "report.json", json.dumps(result, indent=2).encode())
    _atomic_write(out_dir / "REPORT.md", render_report(result).encode())
    log.info("wrote %s (%d rows)", out_path, n)
    return result


# ---- report ---------------------------------------------------------------------


class _ReportBuilder:
    def __init__(self, state: FetchState, settings: Settings) -> None:
        self.state = state
        self.settings = settings
        self.rows = 0
        self.min_ts: datetime | None = None
        self.max_ts: datetime | None = None
        self.labels: Counter[str] = Counter()
        self.by_editor: dict[str, Counter[str]] = defaultdict(Counter)
        self.by_day: dict[str, Counter[str]] = defaultdict(Counter)
        self.methods: Counter[str] = Counter()
        self.reverted_tag = 0
        self.late_reverts = 0

    def add(self, row: Mapping[str, Any], late_revert: bool) -> None:
        ts: datetime = row["ts"]
        self.rows += 1
        self.min_ts = ts if self.min_ts is None else min(self.min_ts, ts)
        self.max_ts = ts if self.max_ts is None else max(self.max_ts, ts)
        label = row["label"] or "pending"
        self.labels[label] += 1
        editor = "bot" if row["user_is_bot"] else "anon" if row["user_is_anon"] else "registered"
        self.by_editor[editor][label] += 1
        self.by_day[ts.date().isoformat()][label] += 1
        if row["revert_method"]:
            self.methods[row["revert_method"]] += 1
        self.reverted_tag += bool(row["is_reverted"])
        self.late_reverts += late_revert

    def finish(self, windows: RollingWindows, reverts_total: int) -> dict[str, Any]:
        def rate(c: Mapping[str, int]) -> float | None:
            labelled = c.get("VANDALISM", 0) + c.get("OK", 0)
            return round(c.get("VANDALISM", 0) / labelled, 4) if labelled else None

        start = parse_ts(self.state.window_start)
        return {
            "generated_at": iso(datetime.now(UTC)),
            "feature_version": FEATURE_VERSION,
            "fetch": {
                "window_start": self.state.window_start,
                "window_end": self.state.window_end,
                "complete": self.state.done,
                "requests": self.state.requests,
            },
            "rows": self.rows,
            "time_range": {
                "min_ts": iso(self.min_ts) if self.min_ts else None,
                "max_ts": iso(self.max_ts) if self.max_ts else None,
            },
            "labels": {
                "VANDALISM": self.labels["VANDALISM"],
                "OK": self.labels["OK"],
                "pending": self.labels["pending"],
                "positive_rate": rate(self.labels),
                "horizon_hours": self.settings.labeler.revert_horizon_hours,
                "reverted_after_horizon_labelled_ok": self.late_reverts,
            },
            "reverted_tag_rate": round(self.reverted_tag / self.rows, 4) if self.rows else None,
            "reverts": {"total": reverts_total, "by_method": dict(self.methods)},
            "positive_rate_by_editor": {
                k: {"rows": sum(c.values()), "positive_rate": rate(c)}
                for k, c in sorted(self.by_editor.items())
            },
            "per_day": [
                {
                    "date": d,
                    "rows": sum(c.values()),
                    **{k: c[k] for k in ("VANDALISM", "OK")},
                    "pending": c["pending"],
                    "positive_rate": rate(c),
                }
                for d, c in sorted(self.by_day.items())
            ],
            "warmup": {
                "page_and_user_counts_complete_from": iso(
                    start + max(windows.page_long, windows.user_recent)
                ),
                "user_previously_reverted_complete_from": iso(
                    start + windows.user_reverted_lookback
                ),
            },
        }


def render_report(r: Mapping[str, Any]) -> str:
    lab = r["labels"]
    lines = [
        "# Bootstrap dataset report",
        "",
        f"Generated {r['generated_at']}, feature version {r['feature_version']}.",
        "",
        f"- Rows: **{r['rows']:,}**",
        f"- Time range: {r['time_range']['min_ts']} -> {r['time_range']['max_ts']}",
        f"- Fetch window: {r['fetch']['window_start']} -> {r['fetch']['window_end']}"
        f" ({'complete' if r['fetch']['complete'] else 'INCOMPLETE'},"
        f" {r['fetch']['requests']:,} requests)",
        "",
        "## Labels",
        "",
        "| VANDALISM | OK | pending | positive rate |",
        "|---|---|---|---|",
        f"| {lab['VANDALISM']:,} | {lab['OK']:,} | {lab['pending']:,} | {lab['positive_rate']} |",
        "",
        f"Pending = younger than {lab['horizon_hours']} h when fetched. "
        f"{lab['reverted_after_horizon_labelled_ok']:,} edits reverted after the horizon "
        "are labelled OK, as the live labeler would. "
        f"`mw-reverted` tag rate: {r['reverted_tag_rate']}. "
        f"Reverts: {r['reverts']['total']:,} ({r['reverts']['with_inferred_range']:,} with an "
        f"inferred range), by method {r['reverts']['by_method']}.",
        "",
        "| editor | rows | positive rate |",
        "|---|---|---|",
        *(
            f"| {k} | {v['rows']:,} | {v['positive_rate']} |"
            for k, v in r["positive_rate_by_editor"].items()
        ),
        "",
        "## Per day (UTC)",
        "",
        "| date | rows | VANDALISM | OK | pending | positive rate |",
        "|---|---|---|---|---|---|",
        *(
            f"| {d['date']} | {d['rows']:,} | {d['VANDALISM']:,} | {d['OK']:,} | "
            f"{d['pending']:,} | {d['positive_rate']} |"
            for d in r["per_day"]
        ),
        "",
        "## Warm-up",
        "",
        "Rolling features only see fetched history, so early rows are undercounted",
        "(filter on `history_hours` if that matters):",
        "- page / user edit counts complete from "
        f"{r['warmup']['page_and_user_counts_complete_from']}",
        "- user_previously_reverted complete from "
        f"{r['warmup']['user_previously_reverted_complete_from']}",
        "",
    ]
    return "\n".join(lines)


# ---- CLI ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("stage", nargs="?", choices=["all", "fetch", "build"], default="all")
    # Fractions allowed for smoke runs, e.g. --days 0.02 (~30 min).
    parser.add_argument("--days", type=float, default=settings.labeler.bootstrap_days)
    parser.add_argument("--out", type=Path, default=Path(settings.bootstrap.output_dir))
    args = parser.parse_args(argv)
    configure_logging(settings.log_level, settings.log_json)
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # one line per request otherwise

    if args.stage in ("all", "fetch"):
        wm = settings.wikimedia
        headers = {"User-Agent": wm.user_agent}
        with httpx2.Client(headers=headers, timeout=wm.request_timeout_seconds) as http:
            client = MediaWikiClient(http, wm, settings.bootstrap.request_interval_seconds)
            fetch(client, settings, args.out, args.days)
    if args.stage in ("all", "build"):
        result = build(settings, args.out)
        print(render_report(result))


if __name__ == "__main__":
    main()
