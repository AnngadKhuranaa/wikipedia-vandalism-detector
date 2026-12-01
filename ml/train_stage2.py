"""Train, evaluate and (maybe) promote Stage 2 + the final combiner (SPEC §8).

    python ml/train_stage2.py                  # base = active Stage 1 model; promote if better
    python ml/train_stage2.py --no-promote     # train + record, never activate
    python ml/train_stage2.py --base VERSION   # build on another Stage 1 version
    python ml/train_stage2.py --fetch-only     # only fill the diff cache (resumable)

**Rows.** The Stage 1 dataset (same loaders as ml/train.py). Stage 2 only
sees edits whose Stage 1 probability (base model) is >= the trigger
(``scoring.stage2_trigger_threshold``), exactly as in serving.

**Split.** The base model's own split boundaries (``metrics.split``), so Stage 2
is trained on Stage 1's train slice and judged on its holdout. Re-splitting
the (possibly grown) dataset could put Stage 1's training rows into the holdout.

**Diffs.** Fetched once, 50 revisions per request (``revert_core.revisions``),
and cached on disk (``stage2.cache_dir/diffs.jsonl.gz``, append-only, resumable).
Edits whose revision text is gone (deleted / hidden since) have no diff; they
keep their Stage 1 score, as in serving.

**Models.**
- Stage 2: logistic regression on TF-IDF char n-grams of the added text +
  standardised hand-crafted features, fitted on the train slice (it never sees
  Stage 1 scores, so Stage 1's in-sample optimism cannot leak in). L2 strength
  picked on validation PR-AUC.
- Combiner: ``a1 * stage1_logit + a2 * stage2_logit + b`` fitted on the
  validation slice, where both inputs are out-of-sample. Three parameters, so
  validation is large enough; the flag threshold is chosen there too.
- Holdout: final vs Stage 1 alone on the same rows (PR-AUC, precision at
  matched recall / at matched flag volume, precision@k per day), plus the
  triggered subset alone and a trigger sweep.

**Cost.** API requests the fetch needed, and a replay of the last
``stage2.cost_lookback_hours`` of live edits through the worker's batching and
content cache: Stage 2 API calls per hour at each trigger.

**Gate + record.** As ml/train.py: the incumbent is re-scored on this holdout
(a two-stage incumbent with its own Stage 2), promoted if PR-AUC is not worse.
The row copies the base Stage 1 artifact and adds ``stage2_model``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sqlalchemy import Engine, select, text

import train as tr
from revert_core.config import Settings, Stage2Settings, get_settings
from revert_core.db import get_engine
from revert_core.features import FEATURE_NAMES, FEATURE_VERSION, Stage1Features
from revert_core.logging import configure_logging, get_logger
from revert_core.mediawiki import MediaWikiClient, make_http_client
from revert_core.model import FloatArray, Stage1Model, feature_matrix
from revert_core.revisions import DiffSource, RevisionFetcher
from revert_core.stage2 import (
    NGRAM_FEATURE,
    Combiner,
    Stage2Model,
    TextParams,
    TwoStageModel,
    hand_inputs,
    load_scorer,
)
from revert_core.tables import ModelVersionRow
from revert_core.text_features import (
    STAGE2_FEATURE_NAMES,
    TEXT_FEATURE_VERSION,
    Stage2Features,
    char_ngrams,
    extract_stage2,
    idf_weight,
    tfidf_terms,
)
from revert_core.textdiff import TextDiff

log = get_logger("ml.train_stage2")

MODEL_KIND = "lgbm-s2"
FEATURES = list(FEATURE_NAMES)
RECALL_POINTS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
# Edits per fetch chunk (diffs are appended to the cache after each chunk).
FETCH_CHUNK_EDITS = 250


# ---- base model + metadata ------------------------------------------------------


@dataclass(frozen=True)
class Base:
    row: Any  # model_versions row (Stage 1 columns + metrics)
    stage1: Stage1Model
    stage1_version: str  # the version that trained the Stage 1 model

    @property
    def version(self) -> str:
        return str(self.row.version)


_BASE_COLUMNS = (
    ModelVersionRow.version,
    ModelVersionRow.model_text,
    ModelVersionRow.threshold,
    ModelVersionRow.logit_scale,
    ModelVersionRow.logit_offset,
    ModelVersionRow.feature_version,
    ModelVersionRow.metrics,
    ModelVersionRow.stage2_model,
)


def load_base(engine: Engine, version: str | None, top_k: int) -> Base:
    """The Stage 1 model to build on: ``version`` or the active one."""
    query = select(*_BASE_COLUMNS)
    query = query.where(
        ModelVersionRow.version == version if version else ModelVersionRow.is_active.is_(True)
    )
    with engine.connect() as conn:
        row = conn.execute(query).one_or_none()
    if row is None:
        raise SystemExit(
            f"model {version} not found" if version else "no active model; run ml/train.py first"
        )
    stage1 = Stage1Model.from_row(row, top_k=top_k)
    origin = row.version
    if row.stage2_model is not None:  # a two-stage row: reuse its Stage 1 part
        origin = json.loads(row.stage2_model).get("base_version") or row.version
    return Base(row, stage1, origin)


def load_edit_meta(bootstrap_path: Path, engine: Engine) -> pd.DataFrame:
    """rev_id -> parent_rev_id (None = page creation), page_id. Live rows win."""
    frames = []
    if bootstrap_path.exists():
        b = pd.read_parquet(bootstrap_path, columns=["rev_id", "parent_rev_id", "page_id"])
        frames.append(b)
    with engine.connect() as conn:
        live = pd.DataFrame(
            conn.execute(
                text("SELECT rev_id, parent_rev_id, page_id FROM training_examples")
            ).all(),
            columns=["rev_id", "parent_rev_id", "page_id"],
        )
    if len(live):
        frames.insert(0, live)
    if not frames:
        return pd.DataFrame(columns=["rev_id", "parent_rev_id", "page_id"])
    meta = pd.concat(frames, ignore_index=True).drop_duplicates("rev_id", keep="first")
    meta["parent_rev_id"] = meta["parent_rev_id"].astype("float64")  # NaN-able
    return meta.set_index("rev_id")


def split_like_base(
    df: pd.DataFrame, base_split: Mapping[str, Any] | None, s: Settings
) -> tr.Split:
    """Stage 1's split boundaries applied to this dataset (rows newer than its holdout
    start fall into the holdout: Stage 1 never saw them)."""
    if not base_split:
        log.warning("base model has no stored split; re-splitting by fraction")
        return tr.time_split(df, s.training.validation_fraction, s.training.holdout_fraction)
    v_from = pd.Timestamp(base_split["valid"]["from"])
    h_from = pd.Timestamp(base_split["holdout"]["from"])
    ts = df["ts"]
    return tr.Split(df[ts < v_from], df[(ts >= v_from) & (ts < h_from)], df[ts >= h_from])


# ---- diff cache + fetch ------------------------------------------------------------


class DiffCache:
    """Append-only gzip JSONL of diffs by rev_id (None = revision text unavailable)."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.path = directory / "diffs.jsonl.gz"
        self.stats_path = directory / "fetch_stats.json"
        self.diffs: dict[int, TextDiff | None] = {}
        self.stats: dict[str, float] = {}

    def load(self) -> DiffCache:
        if self.path.exists():
            with gzip.open(self.path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:  # torn last line after a crash
                        continue
                    self.diffs[int(d["rev_id"])] = (
                        TextDiff(d["added"], d["removed"], d["old_chars"], d["new_chars"])
                        if d["ok"]
                        else None
                    )
        if self.stats_path.exists():
            self.stats = json.loads(self.stats_path.read_text())
        return self

    def append(self, diffs: Mapping[int, TextDiff | None], stats: Mapping[str, float]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        # Each call adds one gzip member; readers see the concatenation.
        with gzip.open(self.path, "at", encoding="utf-8") as fh:
            for rev_id, diff in diffs.items():
                rec: dict[str, Any] = {"rev_id": rev_id, "ok": diff is not None}
                if diff is not None:
                    rec.update(diff.as_dict())
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.diffs.update(diffs)
        self.stats = dict(stats)
        self.stats_path.write_text(json.dumps(self.stats, indent=2))


def fetch_missing(
    cache: DiffCache, edits: pd.DataFrame, fetcher: DiffSource | None
) -> dict[str, float]:
    """Fetch diffs for ``edits`` (rev_id index; parent_rev_id, page_id) not cached yet.

    Ordered by page then time, so consecutive edits share revisions (the next
    edit's parent is the previous edit) and hit the content cache.
    """
    todo = edits[~edits.index.isin(list(cache.diffs))].sort_values(["page_id", "ts"])
    totals = {k: float(v) for k, v in cache.stats.items()}
    if not len(todo):
        return totals
    if fetcher is None:
        raise SystemExit(f"{len(todo)} diffs missing from the cache and fetching is disabled")
    log.info("fetching %d diffs (%d cached)", len(todo), len(cache.diffs))
    pairs = [
        (int(rev), None if pd.isna(par) or par == 0 else int(par))
        for rev, par in zip(todo.index, todo["parent_rev_id"], strict=True)
    ]
    started = time.monotonic()
    before = asdict(fetcher.stats)
    for i in range(0, len(pairs), FETCH_CHUNK_EDITS):
        chunk = pairs[i : i + FETCH_CHUNK_EDITS]
        diffs = fetcher.diffs(chunk)
        now = asdict(fetcher.stats)
        run = {k: float(now[k] - before[k]) for k in now}
        stats = {k: totals.get(k, 0.0) + v for k, v in run.items()}
        stats["edits"] = totals.get("edits", 0.0) + i + len(chunk)
        stats["seconds"] = totals.get("seconds", 0.0) + time.monotonic() - started
        cache.append(diffs, stats)
        if (i // FETCH_CHUNK_EDITS) % 10 == 0:
            log.info(
                "%d/%d edits, %d requests, %.0f MB of revision text",
                i + len(chunk),
                len(pairs),
                stats["requests"],
                stats["content_chars"] / 1e6,
            )
    return cache.stats


def make_fetcher(s: Settings) -> RevisionFetcher:
    wm, cfg = s.wikimedia, s.stage2
    client = MediaWikiClient(make_http_client(wm), wm, cfg.request_interval_seconds)
    return RevisionFetcher(
        client,
        batch_size=wm.api_batch_size,
        content_cache_chars=cfg.content_cache_chars,
        diff_cache_size=0,  # the disk cache does this job here
        word_diff_max_chars=cfg.word_diff_max_chars,
        line_diff_max_cells=cfg.line_diff_max_cells,
    )


# ---- Stage 2 design matrices ------------------------------------------------------------


def text_params(cfg: Stage2Settings) -> TextParams:
    return TextParams(
        ngram_min=cfg.ngram_min,
        ngram_max=cfg.ngram_max,
        tfidf_max_chars=cfg.tfidf_max_chars,
        max_text_chars=cfg.max_text_chars,
        blanking_fraction=cfg.blanking_fraction,
        repeat_run_min=cfg.repeat_run_min,
    )


def diff_features(diff: TextDiff, p: TextParams) -> Stage2Features:
    return extract_stage2(diff, p.max_text_chars, p.blanking_fraction, p.repeat_run_min)


def fit_vocabulary(
    docs: Sequence[Counter[str]], min_df: int, max_features: int
) -> tuple[list[str], list[float]]:
    """N-grams in >= min_df training docs, the max_features most frequent; smoothed idf."""
    df: Counter[str] = Counter()
    for counts in docs:
        df.update(counts.keys())
    kept = sorted(((n, ng) for ng, n in df.items() if n >= min_df), key=lambda t: (-t[0], t[1]))
    kept = kept[:max_features]
    ngrams = sorted(ng for _, ng in kept)
    idf = [idf_weight(len(docs), df[ng]) for ng in ngrams]
    return ngrams, idf


def tfidf_matrix(
    docs: Sequence[Counter[str]], vocab: Mapping[str, int], idf: Sequence[float]
) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for i, counts in enumerate(docs):
        for j, v in tfidf_terms(counts, vocab, idf):
            rows.append(i)
            cols.append(j)
            vals.append(v)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float64)


@dataclass(frozen=True)
class Stage2Fit:
    model: Stage2Model
    c: float
    valid_pr_auc: float
    search: list[dict[str, float]]
    vocabulary_size: int


def fit_stage2(
    train_docs: Sequence[Counter[str]],
    train_hand: FloatArray,
    y_train: tr.IntArray,
    valid_diffs: Sequence[TextDiff],
    y_valid: tr.IntArray,
    params: TextParams,
    cfg: Stage2Settings,
) -> Stage2Fit:
    ngrams, idf = fit_vocabulary(train_docs, cfg.tfidf_min_df, cfg.tfidf_max_features)
    vocab = {ng: j for j, ng in enumerate(ngrams)}
    mean = train_hand.mean(axis=0)
    scale = train_hand.std(axis=0)
    scale[scale == 0] = 1.0
    x = sp.hstack(
        [tfidf_matrix(train_docs, vocab, idf), sp.csr_matrix((train_hand - mean) / scale)]
    ).tocsr()
    best: Stage2Fit | None = None
    search: list[dict[str, float]] = []
    for c in cfg.c_grid:
        lr = LogisticRegression(C=c, max_iter=5_000, solver="liblinear").fit(x, y_train)
        coef = lr.coef_[0]
        model = Stage2Model(
            params,
            ngrams,
            idf,
            coef[: len(ngrams)],
            mean,
            scale,
            coef[len(ngrams) :],
            float(lr.intercept_[0]),
        )
        # Validation scored through the serving code path.
        l2 = np.array([model.logit(d) for d in valid_diffs])
        score = float(average_precision_score(y_valid, l2))
        search.append({"c": c, "valid_pr_auc": score})
        log.info("stage 2 C=%g: validation PR-AUC (triggered rows) %.4f", c, score)
        if best is None or score > best.valid_pr_auc:
            best = Stage2Fit(model, c, score, [], len(ngrams))
    if best is None:
        raise SystemExit("stage2.c_grid is empty")
    return Stage2Fit(best.model, best.c, best.valid_pr_auc, search, best.vocabulary_size)


def fit_combiner(l1: FloatArray, l2: FloatArray, y: tr.IntArray) -> Combiner:
    lr = LogisticRegression(C=1e6, max_iter=1_000).fit(np.column_stack([l1, l2]), y)
    return Combiner(float(lr.coef_[0, 0]), float(lr.coef_[0, 1]), float(lr.intercept_[0]))


# ---- evaluation helpers -------------------------------------------------------------


def precision_at_recall(y: tr.IntArray, p: FloatArray, recall: float) -> float | None:
    """Best precision among thresholds reaching at least this recall."""
    if not y.sum():
        return None
    precision, rec, _ = precision_recall_curve(y, p)
    ok = rec >= recall
    return float(precision[ok].max()) if ok.any() else None


def precision_top_n(y: tr.IntArray, p: FloatArray, n: int) -> float | None:
    if n <= 0:
        return None
    top = np.argsort(-p, kind="stable")[:n]
    return float(y[top].mean())


def compare(
    y: tr.IntArray, final: FloatArray, stage1: FloatArray, stage1_threshold: float
) -> dict[str, Any]:
    """Two-stage vs Stage 1 alone at matched operating points (holdout)."""
    s1_flags = int((stage1 >= stage1_threshold).sum())
    s1_tp = int(((stage1 >= stage1_threshold) & (y == 1)).sum())
    s1_recall = s1_tp / max(int(y.sum()), 1)
    return {
        "stage1_operating_point": {
            "threshold": stage1_threshold,
            "flags": s1_flags,
            "precision": tr._ratio(s1_tp, s1_flags),
            "recall": round(s1_recall, 6),
            # Same number of flags / same recall, two-stage ranking:
            "two_stage_precision_same_flags": precision_top_n(y, final, s1_flags),
            "two_stage_precision_same_recall": precision_at_recall(y, final, s1_recall),
        },
        "precision_at_recall": [
            {
                "recall": r,
                "stage1": precision_at_recall(y, stage1, r),
                "two_stage": precision_at_recall(y, final, r),
            }
            for r in RECALL_POINTS
        ],
    }


# ---- live API cost -----------------------------------------------------------------------

_LIVE_SQL = text(
    """
    SELECT DISTINCT ON (e.rev_id) e.rev_id, e.parent_rev_id, e.ts, s.features
    FROM edits e JOIN scores s ON s.rev_id = e.rev_id AND s.ts = e.ts
    WHERE e.ts >= :since AND s.features IS NOT NULL
    ORDER BY e.rev_id, s.scored_at
    """
)


def load_live_edits(engine: Engine, lookback_hours: int) -> pd.DataFrame:
    with engine.connect() as conn:
        newest = conn.execute(text("SELECT max(ts) FROM edits")).scalar()
        if newest is None:
            return pd.DataFrame()
        rows = conn.execute(_LIVE_SQL, {"since": newest - timedelta(hours=lookback_hours)}).all()
    records = [
        {"rev_id": r.rev_id, "parent_rev_id": r.parent_rev_id, "ts": r.ts, **r.features}
        for r in rows
        if all(n in r.features for n in FEATURES)
    ]
    return pd.DataFrame.from_records(records).sort_values("ts").reset_index(drop=True)


def simulate_requests(
    live: pd.DataFrame,
    triggered: np.ndarray[Any, np.dtype[np.bool_]],
    window_seconds: float,
    batch_size: int,
    cache_revisions: int,
) -> dict[str, float]:
    """Replay the worker: per poll window, Stage 2 fetches the uncached revisions
    (edit + parent) of its triggered edits, ``batch_size`` per request; an LRU of
    ``cache_revisions`` revisions stands in for the content cache."""
    cache: OrderedDict[int, None] = OrderedDict()
    requests = revisions = edits = 0
    t0 = live["ts"].iloc[0]
    window = ((live["ts"] - t0).dt.total_seconds() // window_seconds).to_numpy()
    sub = live.assign(window=window)[triggered]
    for _, g in sub.groupby("window", sort=True):
        need: list[int] = []
        for rev, par in zip(g["rev_id"], g["parent_rev_id"], strict=True):
            edits += 1
            for r in (rev, par):
                if r is None or pd.isna(r):
                    continue
                r = int(r)
                if r in cache:
                    cache.move_to_end(r)
                elif r not in need:
                    need.append(r)
        if need:
            requests += math.ceil(len(need) / batch_size)
            revisions += len(need)
            for r in need:
                cache[r] = None
                if len(cache) > cache_revisions:
                    cache.popitem(last=False)
    hours = max((live["ts"].iloc[-1] - t0).total_seconds() / 3600, 1e-9)
    return {
        "window_seconds": window_seconds,
        "edits_per_hour": round(edits / hours, 1),
        "requests_per_hour": round(requests / hours, 1),
        "revisions_per_hour": round(revisions / hours, 1),
    }


def live_cost(
    engine: Engine,
    stage1: Stage1Model,
    triggers: Sequence[float],
    s: Settings,
    mean_revision_chars: float,
) -> dict[str, Any] | None:
    live = load_live_edits(engine, s.stage2.cost_lookback_hours)
    if len(live) < 2:
        return None
    feats = [Stage1Features(**{n: rec[n] for n in FEATURES}) for rec in live.to_dict("records")]
    p1 = stage1.predict_proba(feature_matrix(feats))
    hours = (live["ts"].iloc[-1] - live["ts"].iloc[0]).total_seconds() / 3600
    cache_revs = max(1, int(s.stage2.content_cache_chars / max(mean_revision_chars, 1.0)))
    poll = s.worker.poll_timeout_ms / 1000
    out: dict[str, Any] = {
        "edits": len(live),
        "hours": round(hours, 2),
        "edits_per_hour": round(len(live) / hours, 1),
        "mean_revision_chars": round(mean_revision_chars),
        "cache_revisions": cache_revs,
        "poll_window_seconds": poll,
        "by_trigger": [],
    }
    for t in triggers:
        trig = p1 >= t
        worker = simulate_requests(live, trig, poll, s.wikimedia.api_batch_size, cache_revs)
        # Upper bound on batching: one big window per hour.
        hourly = simulate_requests(live, trig, 3600, s.wikimedia.api_batch_size, cache_revs)
        out["by_trigger"].append(
            {
                "trigger": t,
                "triggered_fraction": round(float(trig.mean()), 5),
                **worker,
                "mb_per_hour": round(worker["revisions_per_hour"] * mean_revision_chars / 1e6, 1),
                "requests_per_hour_if_batched_hourly": hourly["requests_per_hour"],
            }
        )
    return out


# ---- run ------------------------------------------------------------------------------


@dataclass
class Rows:
    """Stage 2-eligible rows of one slice (Stage 1 >= trigger and a diff exists)."""

    x: FloatArray  # Stage 1 features, all rows of the slice
    y: tr.IntArray
    ts: pd.Series
    p1: FloatArray
    l1: FloatArray
    has: np.ndarray[Any, np.dtype[np.bool_]]  # triggered and diff available
    triggered: np.ndarray[Any, np.dtype[np.bool_]]
    diffs: list[TextDiff | None]


def slice_rows(
    part: pd.DataFrame, stage1: Stage1Model, trigger: float, diffs: Mapping[int, TextDiff | None]
) -> Rows:
    x, y = tr.xy(part)
    l1 = stage1.raw_scores(x)
    p1 = stage1.predict_proba(x)
    triggered = p1 >= trigger
    d = [
        diffs.get(int(rev)) if trig else None
        for rev, trig in zip(part["rev_id"], triggered, strict=True)
    ]
    has = np.array([v is not None for v in d], dtype=bool)
    return Rows(x, y, part["ts"], p1, l1, has, triggered, d)


def stage2_logits(model: Stage2Model, rows: Rows) -> FloatArray:
    out = np.zeros(len(rows.y))
    for i in np.flatnonzero(rows.has):
        diff = rows.diffs[i]
        assert diff is not None  # noqa: S101 - has[] guarantees it
        out[i] = model.logit(diff)
    return out


def importance(model: TwoStageModel, rows: Rows) -> dict[str, float]:
    """Mean |contribution| (final log-odds) over the holdout's Stage 2 rows."""
    idx = np.flatnonzero(rows.has)
    if not len(idx):
        return {}
    a1, a2 = model.combiner.stage1, model.combiner.stage2
    shap1 = np.abs(a1 * model.stage1.shap_values(rows.x[idx])).mean(axis=0)
    out = dict(zip(FEATURES, shap1, strict=True))
    hand = np.zeros(len(STAGE2_FEATURE_NAMES))
    ngram = 0.0
    for i in idx:
        diff = rows.diffs[i]
        assert diff is not None  # noqa: S101
        terms = model.stage2.terms(diff)
        hand += np.abs(a2 * terms.hand)
        ngram += abs(a2 * terms.ngram_total)
    out.update(zip(STAGE2_FEATURE_NAMES, hand / len(idx), strict=True))
    out[NGRAM_FEATURE] = ngram / len(idx)
    return {k: round(float(v), 6) for k, v in sorted(out.items(), key=lambda t: -t[1])}


def incumbent_scores(
    engine: Engine, s: Settings, holdout: pd.DataFrame, diffs: Mapping[int, TextDiff | None]
) -> tuple[str, FloatArray | None, float | None, str | None]:
    """(version, holdout probabilities, threshold, load error) of the active model."""
    with engine.connect() as conn:
        row = conn.execute(
            select(*_BASE_COLUMNS).where(ModelVersionRow.is_active.is_(True))
        ).one_or_none()
    if row is None:
        return s.rules.model_version, tr.rule_scores(holdout, s), s.rules.flag_threshold, None
    try:
        scorer = load_scorer(row, s.scoring.shap_top_k)
    except ValueError as exc:  # IncompatibleModelError
        return row.version, None, None, str(exc)
    if isinstance(scorer, Stage1Model):
        x, _ = tr.xy(holdout)
        return row.version, scorer.predict_proba(x), scorer.threshold, None
    rows = slice_rows(holdout, scorer.stage1, scorer.trigger, diffs)
    final, _ = scorer.final_proba(rows.x, stage2_logits(scorer.stage2, rows), rows.has)
    return row.version, final, scorer.threshold, None


def model_version_name(now: datetime) -> str:
    return f"{MODEL_KIND}-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"


def train_stage2(
    s: Settings,
    engine: Engine,
    bootstrap_path: Path,
    base_version: str | None = None,
    allow_promotion: bool = True,
    fetcher: DiffSource | None = None,
    fetch_only: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    cfg, top_k = s.stage2, s.scoring.shap_top_k
    trigger = s.scoring.stage2_trigger_threshold
    started = now()
    version = model_version_name(started)

    base = load_base(engine, base_version, top_k)
    log.info("base Stage 1 model %s (trained as %s)", base.version, base.stage1_version)
    boot, boot_stats = tr.load_bootstrap(bootstrap_path, s.training.bootstrap_min_history_hours)
    live, live_stats = tr.load_training_examples(engine)
    df, data_stats = tr.assemble(boot, live, tr.load_reviewer_labels(engine))
    data_stats.update(bootstrap=boot_stats, live=live_stats)
    meta = load_edit_meta(bootstrap_path, engine)
    df = df[df["rev_id"].isin(meta.index)].reset_index(drop=True)
    split = split_like_base(df, (base.row.metrics or {}).get("split"), s)

    # Diffs for every triggered edit in every slice.
    x_all, _ = tr.xy(df)
    trig_all = base.stage1.predict_proba(x_all) >= trigger
    wanted = meta.loc[df.loc[trig_all, "rev_id"]].assign(ts=df.loc[trig_all, "ts"].to_numpy())
    cache = DiffCache(Path(cfg.cache_dir)).load()
    fetch_stats = fetch_missing(cache, wanted, fetcher)
    if fetch_only:
        return {"fetch": fetch_stats, "triggered": int(trig_all.sum())}

    tr_rows = slice_rows(split.train, base.stage1, trigger, cache.diffs)
    va_rows = slice_rows(split.valid, base.stage1, trigger, cache.diffs)
    ho_rows = slice_rows(split.holdout, base.stage1, trigger, cache.diffs)
    for name, rows in (("train", tr_rows), ("valid", va_rows), ("holdout", ho_rows)):
        if not rows.y[rows.has].sum() or rows.y[rows.has].all():
            raise SystemExit(f"{name}: Stage 2 rows need both classes")

    # ---- Stage 2 (train slice) -----------------------------------------------------
    params = text_params(cfg)
    train_diffs = [d for d, h in zip(tr_rows.diffs, tr_rows.has, strict=True) if h and d]
    train_docs = [
        char_ngrams(d.added, params.ngram_min, params.ngram_max, params.tfidf_max_chars)
        for d in train_diffs
    ]
    train_hand = np.asarray([hand_inputs(diff_features(d, params)) for d in train_diffs])
    valid_diffs = [d for d, h in zip(va_rows.diffs, va_rows.has, strict=True) if h and d]
    fit = fit_stage2(
        train_docs,
        train_hand,
        tr_rows.y[tr_rows.has],
        valid_diffs,
        va_rows.y[va_rows.has],
        params,
        cfg,
    )

    # ---- combiner + threshold (validation slice) ---------------------------------------
    l2_va = stage2_logits(fit.model, va_rows)
    combiner = fit_combiner(va_rows.l1[va_rows.has], l2_va[va_rows.has], va_rows.y[va_rows.has])
    model = TwoStageModel(
        version, base.stage1, fit.model, combiner, 1.0, trigger, base.stage1_version, top_k
    )
    final_va, _ = model.final_proba(va_rows.x, l2_va, va_rows.has)
    choice = tr.choose_threshold(
        va_rows.y, final_va, s.scoring.target_precision, s.training.threshold_min_flags
    )
    model.threshold = choice.threshold
    log.info("combiner %s; threshold %.4f", combiner, choice.threshold)

    # ---- holdout ------------------------------------------------------------------------
    l2_ho = stage2_logits(fit.model, ho_rows)
    final_ho, p1_ho = model.final_proba(ho_rows.x, l2_ho, ho_rows.has)
    k, bins, pts = (
        s.training.precision_at_k,
        s.training.calibration_bins,
        s.training.pr_curve_points,
    )
    y, ts = ho_rows.y, ho_rows.ts
    base_threshold = float(base.row.threshold)
    two_stage = tr.evaluate(y, final_ho, ts, choice.threshold, k, bins, pts)
    stage1_eval = tr.evaluate(y, p1_ho, ts, base_threshold, k, bins, pts)
    m = ho_rows.has
    sub = {
        "rows": int(m.sum()),
        "positives": int(y[m].sum()),
        "stage1_pr_auc": float(average_precision_score(y[m], p1_ho[m])),
        "stage2_alone_pr_auc": float(average_precision_score(y[m], l2_ho[m])),
        "two_stage_pr_auc": float(average_precision_score(y[m], final_ho[m])),
    }
    comparison = compare(y, final_ho, p1_ho, base_threshold)

    sweep = []
    for t in [trigger, *sorted(v for v in cfg.report_triggers if v > trigger)]:
        has_t = ho_rows.has & (p1_ho >= t)
        f_t = np.where(has_t, final_ho, p1_ho)
        va_has_t = va_rows.has & (va_rows.p1 >= t)
        c_t = tr.choose_threshold(
            va_rows.y,
            np.where(va_has_t, final_va, va_rows.p1),
            s.scoring.target_precision,
            s.training.threshold_min_flags,
        )
        e = tr.evaluate(y, f_t, ts, c_t.threshold, k, bins, 2)
        sweep.append(
            {
                "trigger": t,
                "holdout_triggered_fraction": round(float((p1_ho >= t).mean()), 5),
                "pr_auc": e["pr_auc"],
                "threshold": c_t.threshold,
                "precision_at_threshold": e["precision_at_threshold"],
                "recall_at_threshold": e["recall_at_threshold"],
                "precision_same_recall_as_stage1": precision_at_recall(
                    y, f_t, comparison["stage1_operating_point"]["recall"]
                ),
            }
        )

    # ---- cost -----------------------------------------------------------------------
    rev_chars = fetch_stats.get("content_chars", 0.0) / max(fetch_stats.get("revisions", 0.0), 1)
    triggered_edits = int(trig_all.sum())
    unavailable = sum(1 for r in wanted.index if cache.diffs.get(int(r)) is None)
    cost = {
        "training_fetch": {
            **fetch_stats,
            "triggered_edits": triggered_edits,
            "requests_per_edit": round(
                fetch_stats.get("requests", 0.0) / max(triggered_edits, 1), 4
            ),
            "unavailable_edits": unavailable,
        },
        "live": live_cost(
            engine, base.stage1, [t["trigger"] for t in sweep], s, rev_chars or 50_000.0
        ),
    }

    # ---- gate ---------------------------------------------------------------------------
    inc_version, inc_p, inc_threshold, inc_error = incumbent_scores(
        engine, s, split.holdout, cache.diffs
    )
    inc_eval = (
        tr.evaluate(y, inc_p, ts, inc_threshold or 0.5, k, bins, pts) if inc_p is not None else None
    )
    promotion = tr.decide_promotion(
        two_stage["pr_auc"],
        inc_version,
        inc_eval["pr_auc"] if inc_eval else None,
        s.training.promotion_min_pr_auc_delta,
        allowed=allow_promotion,
    )
    if inc_error:
        log.warning("incumbent %s could not be loaded: %s", inc_version, inc_error)
    expected_active = None if inc_version == s.rules.model_version else inc_version

    metrics: dict[str, Any] = {
        "holdout": two_stage,
        "valid": {
            "stage2_pr_auc_triggered": fit.valid_pr_auc,
            "threshold": asdict(choice),
        },
        "baselines": {
            "rules_v0": tr.evaluate(
                y, tr.rule_scores(split.holdout, s), ts, s.rules.flag_threshold, k, bins, pts
            ),
            "stage1": stage1_eval,
            "incumbent": inc_eval if inc_version != s.rules.model_version else None,
        },
        "stage2": {
            "base_version": base.version,
            "stage1_version": base.stage1_version,
            "trigger": trigger,
            "triggered_subset": sub,
            "comparison": comparison,
            "trigger_sweep": sweep,
            "rows": {
                n: {
                    "triggered": int(r.triggered.sum()),
                    "with_diff": int(r.has.sum()),
                    "positives": int(r.y[r.has].sum()),
                }
                for n, r in (("train", tr_rows), ("valid", va_rows), ("holdout", ho_rows))
            },
            "c": fit.c,
            "c_search": fit.search,
            "vocabulary_size": fit.vocabulary_size,
            "combiner": asdict(combiner),
            "text_feature_version": TEXT_FEATURE_VERSION,
        },
        "cost": cost,
        "feature_importance": importance(model, ho_rows),
        "split": split.describe(),
        "data": data_stats,
    }
    return record(s, engine, model, base, metrics, promotion, expected_active, started, cfg)


def record(
    s: Settings,
    engine: Engine,
    model: TwoStageModel,
    base: Base,
    metrics: dict[str, Any],
    promotion: tr.Promotion,
    expected_active: str | None,
    started: datetime,
    cfg: Stage2Settings,
) -> dict[str, Any]:
    """MLflow run + model_versions row (+ promotion) + REPORT.md."""
    import mlflow

    tr.setup_mlflow(s.training.model_copy(update={"mlflow_experiment": cfg.mlflow_experiment}))
    artifact = json.dumps(model.artifact(), separators=(",", ":"))
    with mlflow.start_run(run_name=model.version) as run:
        mlflow.set_tags({"revert.version": model.version, "revert.model_kind": MODEL_KIND})
        mlflow.log_params(
            {
                "base_version": base.version,
                "trigger": model.trigger,
                "c": metrics["stage2"]["c"],
                "ngram_range": f"{cfg.ngram_min}-{cfg.ngram_max}",
                "tfidf_min_df": cfg.tfidf_min_df,
                "tfidf_max_features": cfg.tfidf_max_features,
                "vocabulary_size": metrics["stage2"]["vocabulary_size"],
                "target_precision": s.scoring.target_precision,
                "text_feature_version": TEXT_FEATURE_VERSION,
                "feature_version": FEATURE_VERSION,
            }
        )
        mlflow.log_metrics(
            tr.flat_metrics(
                {
                    "holdout": metrics["holdout"],
                    "stage1": metrics["baselines"]["stage1"],
                    "triggered": metrics["stage2"]["triggered_subset"],
                    "valid": metrics["valid"],
                }
            )
        )
        mlflow.log_text(artifact, "stage2_model.json")
        row = {
            "version": model.version,
            "train_rows": metrics["stage2"]["rows"]["train"]["with_diff"],
            "metrics": json.loads(json.dumps(metrics, default=str)),
            "threshold": model.threshold,
            "logit_scale": base.row.logit_scale,
            "logit_offset": base.row.logit_offset,
            "feature_version": base.row.feature_version,
            "feature_names": FEATURES,
            "model_text": base.row.model_text,
            "stage2_model": artifact,
            "mlflow_run_id": run.info.run_id,
        }
        promotion = tr.save_model_version(engine, row, promotion, expected_active)
        result = {
            "version": model.version,
            "created_at": started.isoformat(),
            "mlflow_run_id": run.info.run_id,
            "promotion": asdict(promotion),
            **metrics,
        }
        out_dir = Path(s.training.output_dir) / model.version
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "REPORT.md").write_text(render_report(result))
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
        mlflow.log_artifact(str(out_dir / "REPORT.md"))
        mlflow.log_artifact(str(out_dir / "metrics.json"))
        mlflow.set_tags({"revert.promoted": str(promotion.promoted)})
    result["report_path"] = str(out_dir / "REPORT.md")
    return result


# ---- report ---------------------------------------------------------------------------

_pct, _num = tr._pct, tr._num


def render_report(r: Mapping[str, Any]) -> str:
    ho, s1 = r["holdout"], r["baselines"]["stage1"]
    st, promo, cost = r["stage2"], r["promotion"], r["cost"]
    op, sub = st["comparison"]["stage1_operating_point"], st["triggered_subset"]
    k = ho["k"]
    pk = f"precision_at_{k}_daily_mean"
    lines = [
        f"# Two-stage model `{r['version']}`: evaluation report",
        "",
        f"**{'PROMOTED' if promo['promoted'] else 'NOT PROMOTED'}**: {promo['reason']}.",
        "",
        f"Stage 1 = `{st['stage1_version']}` (unchanged). Stage 2 runs when Stage 1 "
        f"P(vandalism) >= **{st['trigger']}**; final = sigmoid("
        f"{st['combiner']['stage1']:.3f} x stage1 logit + {st['combiner']['stage2']:.3f} x "
        f"stage2 logit {st['combiner']['intercept']:+.3f}).",
        "",
        "## Rows (Stage 1's own time split)",
        "",
        "| slice | rows | triggered | with diff | positives (with diff) |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {n} | {r['split'][n]['rows']:,} | {st['rows'][n]['triggered']:,} | "
            f"{st['rows'][n]['with_diff']:,} | {st['rows'][n]['positives']:,} |"
            for n in ("train", "valid", "holdout")
        ),
        "",
        "Triggered edits without a diff (revision deleted or hidden since) keep their "
        "Stage 1 score, as in serving.",
        "",
        f"Stage 2: logistic regression on {st['vocabulary_size']:,} char n-grams "
        f"+ {len(STAGE2_FEATURE_NAMES)} hand-crafted features, C = {st['c']:g} "
        "(validation PR-AUC on triggered rows: "
        + ", ".join(f"C={c['c']:g}: {c['valid_pr_auc']:.4f}" for c in st["c_search"])
        + ").",
        "",
        f"## Holdout: two-stage vs Stage 1 alone ({ho['rows']:,} edits, base rate "
        f"{_pct(ho['base_rate'], 2)})",
        "",
        "| metric | Stage 1 alone | two-stage |",
        "|---|---:|---:|",
        f"| PR-AUC (all edits) | {_num(s1['pr_auc'])} | {_num(ho['pr_auc'])} |",
        f"| PR-AUC (triggered edits with a diff, n={sub['rows']:,}) | "
        f"{_num(sub['stage1_pr_auc'])} | {_num(sub['two_stage_pr_auc'])} |",
        f"| ROC-AUC | {_num(s1['roc_auc'])} | {_num(ho['roc_auc'])} |",
        f"| precision@{k} per day (mean) | {_pct(s1.get(pk))} | {_pct(ho.get(pk))} |",
        f"| threshold (chosen on validation) | {_num(s1['threshold'])} | {_num(ho['threshold'])} |",
        f"| precision at threshold | {_pct(s1['precision_at_threshold'])} | "
        f"{_pct(ho['precision_at_threshold'])} |",
        f"| recall at threshold | {_pct(s1['recall_at_threshold'])} | "
        f"{_pct(ho['recall_at_threshold'])} |",
        f"| flags | {s1['flags']:,} | {ho['flags']:,} |",
        f"| Brier score | {_num(s1['calibration']['brier'])} | "
        f"{_num(ho['calibration']['brier'])} |",
        f"| ECE | {_num(s1['calibration']['ece'])} | {_num(ho['calibration']['ece'])} |",
        "",
        f"Stage 2 alone on the triggered edits: PR-AUC {_num(sub['stage2_alone_pr_auc'])}.",
        "",
        "### Precision at matched operating points",
        "",
        f"At Stage 1's threshold it flags {op['flags']:,} holdout edits: precision "
        f"{_pct(op['precision'])}, recall {_pct(op['recall'])}. With the same number of "
        f"flags the two-stage ranking has precision "
        f"**{_pct(op['two_stage_precision_same_flags'])}**; at the same recall "
        f"**{_pct(op['two_stage_precision_same_recall'])}**.",
        "",
        "| recall | Stage 1 precision | two-stage precision |",
        "|---:|---:|---:|",
        *(
            f"| {_pct(p['recall'], 0)} | {_pct(p['stage1'])} | {_pct(p['two_stage'])} |"
            for p in st["comparison"]["precision_at_recall"]
        ),
        "",
        "## API cost",
        "",
    ]
    f = cost["training_fetch"]
    if f.get("requests"):
        lines += [
            f"Training fetch: {f.get('triggered_edits', 0):,} triggered edits, "
            f"{f.get('requests', 0):,.0f} requests ({f['requests_per_edit']:.3f} per edit), "
            f"{f.get('revisions', 0):,.0f} revisions, "
            f"{f.get('content_chars', 0) / 1e6:,.0f} M characters of text, "
            f"{f.get('content_cache_hits', 0):,.0f} content-cache hits, "
            f"{f.get('unavailable_edits', 0):,} edits without a diff, "
            f"{f.get('seconds', 0) / 60:.0f} min.",
            "",
        ]
    lv = cost["live"]
    if lv:
        lines += [
            f"Live estimate: replay of {lv['edits']:,} stored edits over {lv['hours']} h "
            f"({lv['edits_per_hour']:,.0f} edits/h) through the worker's "
            f"{lv['poll_window_seconds']:g} s poll batches and a content cache of "
            f"~{lv['cache_revisions']:,} revisions (mean revision "
            f"{lv['mean_revision_chars'] / 1000:.0f} k chars).",
            "",
            "| trigger | edits to Stage 2 | Stage 2 edits/h | API requests/h | text MB/h | "
            "requests/h if batched hourly |",
            "|---:|---:|---:|---:|---:|---:|",
            *(
                f"| {c['trigger']} | {_pct(c['triggered_fraction'])} | "
                f"{c['edits_per_hour']:,.0f} | **{c['requests_per_hour']:,.0f}** | "
                f"{c['mb_per_hour']:,.0f} | {c['requests_per_hour_if_batched_hourly']:,.0f} |"
                for c in lv["by_trigger"]
            ),
            "",
        ]
    lines += [
        "## Trigger sweep (holdout; same models, threshold re-chosen on validation)",
        "",
        "| trigger | holdout edits to Stage 2 | PR-AUC | precision at thr. | recall at thr. | "
        "precision at Stage 1's recall |",
        "|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {t['trigger']} | {_pct(t['holdout_triggered_fraction'])} | "
            f"{_num(t['pr_auc'])} | {_pct(t['precision_at_threshold'])} | "
            f"{_pct(t['recall_at_threshold'])} | "
            f"{_pct(t['precision_same_recall_as_stage1'])} |"
            for t in st["trigger_sweep"]
        ),
        "",
        "## Feature importance (mean |contribution| on Stage 2 holdout rows, final log-odds)",
        "",
        "| feature | mean abs contribution |",
        "|---|---:|",
        *(f"| {n} | {v:.4f} |" for n, v in list(r["feature_importance"].items())[:20] if v > 0),
        "",
        f"MLflow run `{r['mlflow_run_id']}`.",
        "",
    ]
    return "\n".join(lines)


# ---- CLI --------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    s = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--bootstrap",
        type=Path,
        default=Path(s.bootstrap.output_dir) / "dataset.parquet",
    )
    parser.add_argument("--base", help="Stage 1 model version (default: the active one)")
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--fetch-only", action="store_true", help="only fill the diff cache")
    parser.add_argument(
        "--no-fetch", action="store_true", help="use cached diffs only (fail if any is missing)"
    )
    args = parser.parse_args(argv)
    configure_logging(s.log_level, s.log_json)
    result = train_stage2(
        s,
        get_engine(),
        args.bootstrap,
        base_version=args.base,
        allow_promotion=not args.no_promote,
        fetcher=None if args.no_fetch else make_fetcher(s),
        fetch_only=args.fetch_only,
    )
    if args.fetch_only:
        print(json.dumps(result, indent=2))
        return
    print(render_report(result))
    print(f"report: {result['report_path']}")


if __name__ == "__main__":
    main()
