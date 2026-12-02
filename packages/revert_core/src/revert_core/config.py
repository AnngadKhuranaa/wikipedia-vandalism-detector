"""Central configuration for every Revert service.

All tunables (thresholds, windows, intervals) live here so nothing is hardcoded
elsewhere. Values are read from environment variables (and a local `.env` file)
with the prefix ``REVERT_`` and ``__`` as the nested delimiter, e.g.::

    REVERT_DB__URL=postgresql+psycopg://revert:revert@localhost:5435/revert
    REVERT_SPIKE__MIN_Z_SCORE=4.0
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

APP_NAME = "Revert"
APP_VERSION = "0.1"


class DatabaseSettings(BaseModel):
    url: str = "postgresql+psycopg://revert:revert@localhost:5435/revert"
    pool_size: int = Field(default=5, ge=1)
    max_overflow: int = Field(default=10, ge=0)
    echo: bool = False


class KafkaSettings(BaseModel):
    bootstrap_servers: str = "localhost:19092"
    topic_raw: str = "edits.raw"
    topic_flagged: str = "edits.flagged"
    # Detector output for the API's WebSocket channels (SPEC §10).
    topic_edit_wars: str = "detections.edit_wars"
    topic_spikes: str = "detections.spikes"
    consumer_group: str = "scorers"
    # Partitions for topics the services create themselves (keyed by page id).
    topic_partitions: int = Field(default=6, ge=1)
    topic_replication_factor: int = Field(default=1, ge=1)
    producer_linger_ms: int = Field(default=20, ge=0)
    producer_request_timeout_ms: int = Field(default=30_000, ge=1)


class WikimediaSettings(BaseModel):
    """Wikimedia endpoints and API etiquette (SPEC §13)."""

    contact_email: str = ""
    project_url: str = "https://github.com/AnngadKhuranaa/wikipedia-vandalism-detector"
    # page_change.v1 carries page_id and structured revert info; see docs/STREAMS.md.
    eventstreams_url: str = "https://stream.wikimedia.org/v2/stream/mediawiki.page_change.v1"
    api_url: str = "https://en.wikipedia.org/w/api.php"
    wiki: str = "enwiki"
    namespace: int = 0
    api_batch_size: int = Field(default=50, ge=1, le=50)
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    backoff_initial_seconds: float = Field(default=1.0, gt=0)
    backoff_max_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=5, ge=0)
    # Action API requests ask to be refused when replica lag exceeds this
    # (https://www.mediawiki.org/wiki/Manual:Maxlag_parameter); we then back off.
    maxlag_seconds: int = Field(default=5, ge=1)

    @property
    def user_agent(self) -> str:
        """User-Agent required on every Wikimedia request.

        ``Revert/0.1 (<project url>; <contact email>)``
        """
        email = self.contact_email.strip()
        if "@" not in email or email.endswith("@example.com"):
            raise ValueError(
                "REVERT_WIKIMEDIA__CONTACT_EMAIL must be set to a real address in .env "
                "before calling Wikimedia APIs"
            )
        return f"{APP_NAME}/{APP_VERSION} ({self.project_url}; {email})"


class IngestorSettings(BaseModel):
    """EventStreams -> edits.raw ingestor (SPEC §6.1)."""

    # Only these page_change_kind values are forwarded (SPEC §3: edits only).
    change_kinds: list[str] = ["edit"]
    # File holding the last fully handled SSE event id (resume cursor).
    cursor_path: str = ".state/ingestor_cursor.json"
    cursor_flush_interval_seconds: float = Field(default=5.0, gt=0)
    # No bytes for this long (EventStreams sends ~18 ev/s globally) -> reconnect.
    stream_read_timeout_seconds: float = Field(default=60.0, gt=0)
    # A connection that lived this long resets the reconnect backoff.
    backoff_reset_after_seconds: float = Field(default=60.0, gt=0)
    metrics_port: int = Field(default=9101, ge=0, le=65535)


class WorkerSettings(BaseModel):
    """edits.raw consumer (SPEC §6.2)."""

    # Upper bound on records per poll; one poll = one DB transaction = one commit.
    # Capped so one multi-row INSERT stays under Postgres' 65535 bind parameters.
    batch_max_records: int = Field(default=500, ge=1, le=3000)
    # How long a poll waits for records; also how quickly shutdown is noticed.
    poll_timeout_ms: int = Field(default=1_000, ge=1)
    # Only used when the group has no committed offset yet.
    auto_offset_reset: Literal["earliest", "latest"] = "earliest"
    session_timeout_ms: int = Field(default=30_000, ge=1)
    max_poll_interval_ms: int = Field(default=300_000, ge=1)
    # Retry backoff while the database or the broker is unavailable.
    retry_initial_seconds: float = Field(default=0.5, gt=0)
    retry_max_seconds: float = Field(default=30.0, gt=0)
    # Window for the consumed/sec and p95 latency gauges.
    metrics_window_seconds: float = Field(default=60.0, gt=0)
    metrics_port: int = Field(default=9102, ge=0, le=65535)
    # How often the active model version is looked up (hot reload after a
    # promotion). The check runs before a batch is scored, so it is free when idle.
    model_poll_seconds: float = Field(default=30.0, gt=0)


class ScoringSettings(BaseModel):
    """Two-stage scoring and Stage 1 rolling-window features (SPEC §8)."""

    # Stage 1 probability at or above which the diff is fetched and Stage 2 runs.
    # Read by ml/train_stage2.py and stored with the model (the worker serves the
    # trigger the model was trained with). 0.1 sends ~11 % of edits to Stage 2,
    # which hold ~65 % of the reverted ones; 0.5 would only re-check edits
    # Stage 1 already flags (see the Stage 2 report for cost vs. trigger).
    stage2_trigger_threshold: float = Field(default=0.1, ge=0, le=1)
    # Flag threshold of a trained model: ml/train.py picks the lowest validation
    # threshold with at least this precision and stores it per model
    # (model_versions.threshold); the rule score has its own (rules.flag_threshold).
    target_precision: float = Field(default=0.9, gt=0, le=1)
    shap_top_k: int = Field(default=5, ge=1)
    page_edits_short_window_minutes: int = Field(default=15, ge=1)
    page_edits_long_window_hours: int = Field(default=24, ge=1)
    user_edits_window_hours: int = Field(default=1, ge=1)
    # How far back "user previously reverted" looks at the user's own edits.
    # Raw edits only live for retention.edits_days, so more than that adds nothing.
    user_reverted_lookback_days: int = Field(default=14, ge=1)


class RuleScoreSettings(BaseModel):
    """Transparent rule-based score v0, used until a trained model is active.

    score = clip(sum of the weights of the rules that fire, 0, 1). Every fired
    rule is stored in ``scores.top_features``, so each flag explains itself.
    """

    model_version: str = "rules-v0"
    # Rule scores are not calibrated probabilities, so they get their own
    # threshold instead of a trained one.
    flag_threshold: float = Field(default=0.6, ge=0, le=1)

    anon_weight: float = 0.30
    previously_reverted_weight: float = 0.35
    empty_comment_weight: float = 0.15
    # Removed at least this many bytes.
    large_removal_bytes: int = Field(default=500, ge=1)
    large_removal_weight: float = 0.20
    # Page shrank by at least this fraction (0.9 = 90 %), i.e. near-blanking.
    blanking_fraction: float = Field(default=0.9, gt=0, le=1)
    blanking_weight: float = 0.30
    # User made at least this many edits in the user window (rapid-fire editing).
    user_burst_edits: int = Field(default=10, ge=1)
    user_burst_weight: float = 0.10
    # Page had at least this many edits in the short window (contested / in the news).
    hot_page_edits: int = Field(default=5, ge=1)
    hot_page_weight: float = 0.10
    # Bot accounts are approved by the community; strongly trusted.
    bot_weight: float = -1.0


class LabelerSettings(BaseModel):
    """Automatic revert labels (SPEC §6, §8)."""

    interval_minutes: int = Field(default=30, ge=1)
    # An edit not reverted after this long is labelled OK.
    revert_horizon_hours: int = Field(default=48, ge=1)
    bootstrap_days: int = Field(default=30, ge=1)
    # Pause between API requests (one request = wikimedia.api_batch_size revisions).
    request_interval_seconds: float = Field(default=0.2, ge=0)
    # Upper bound on API batches per run, so a long backlog (labeler was down)
    # is worked off over several runs instead of one very long one.
    max_batches_per_run: int = Field(default=1_000, ge=1)
    metrics_port: int = Field(default=9103, ge=0, le=65535)


class BootstrapSettings(BaseModel):
    """ml/bootstrap_dataset.py: first training set from the recent changes API (SPEC §8).

    The window length is ``labeler.bootstrap_days``; labels use
    ``labeler.revert_horizon_hours`` so they mean the same as live labels.
    """

    output_dir: str = "data/bootstrap"
    # Rows per API request; 500 is the maximum for a non-bot account.
    rc_limit: int = Field(default=500, ge=1, le=500)
    # Pause between consecutive API requests (requests are strictly serial).
    request_interval_seconds: float = Field(default=0.2, ge=0)
    # API pages per raw Parquet part; the resume cursor advances once per part,
    # so at most this many pages are fetched again after an interruption.
    pages_per_part: int = Field(default=20, ge=1)


class TrainingSettings(BaseModel):
    """ml/train.py: Stage 1 training, evaluation, promotion gate, benchmark (SPEC §8).

    Time-based split of the time-ordered dataset (never random):
    ``[ train | validation | holdout ]``, oldest to newest. Validation drives
    early stopping and the flag threshold; the holdout is only used to report
    metrics and for the promotion gate, so its numbers are out-of-sample.
    """

    # Newest fraction of the time-ordered data used as the holdout.
    holdout_fraction: float = Field(default=0.2, gt=0, lt=1)
    # Fraction just before the holdout: early stopping + threshold choice.
    validation_fraction: float = Field(default=0.1, gt=0, lt=1)
    precision_at_k: int = Field(default=100, ge=1)
    # New model is promoted only if PR-AUC >= active PR-AUC + this delta.
    promotion_min_pr_auc_delta: float = 0.0

    # MLflow 3 refuses the plain file store, so tracking + registry use SQLite;
    # artifacts (the model, the report) stay plain files.
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_artifact_location: str = "mlartifacts"
    mlflow_experiment: str = "revert-stage1"
    mlflow_registered_model: str = "revert-stage1"
    # Local copy of each run's report + metrics: <output_dir>/<version>/.
    output_dir: str = "data/models"

    # Bootstrap rows with less fetched history than this have undercounted
    # rolling counts (warm-up, see the bootstrap report) and are left out.
    bootstrap_min_history_hours: float = Field(default=24.0, ge=0)
    # Refuse to train on fewer positives than this in the training slice.
    min_train_positives: int = Field(default=50, ge=1)

    # Flag threshold: lowest validation threshold with precision >=
    # scoring.target_precision that flags at least this many validation edits
    # (precision over a handful of edits is noise). If no threshold reaches the
    # target, the most precise one with that many flags is used instead.
    threshold_min_flags: int = Field(default=50, ge=1)
    calibration_bins: int = Field(default=10, ge=2)
    # Precision/recall curve points stored per model (the Model page plots them).
    pr_curve_points: int = Field(default=100, ge=2)

    # LightGBM. Class imbalance: positive-class weight. None = try 1,
    # sqrt(n_neg / n_pos) and n_neg / n_pos and keep the best validation PR-AUC;
    # a number fixes it. Weighting distorts the scores, so they are mapped back
    # to probabilities by Platt scaling (sigmoid(a * raw + b)) fitted on validation.
    scale_pos_weight: float | None = Field(default=None, gt=0)
    num_leaves: int = Field(default=31, ge=2)
    learning_rate: float = Field(default=0.05, gt=0)
    max_rounds: int = Field(default=2_000, ge=1)
    early_stopping_rounds: int = Field(default=100, ge=1)
    min_child_samples: int = Field(default=100, ge=1)
    feature_fraction: float = Field(default=0.9, gt=0, le=1)
    bagging_fraction: float = Field(default=0.8, gt=0, le=1)
    lambda_l2: float = Field(default=1.0, ge=0)
    seed: int = 42


class Stage2Settings(BaseModel):
    """Stage 2: diff text features for edits Stage 1 finds suspicious (SPEC §8).

    The trigger is ``scoring.stage2_trigger_threshold``. Diffs are computed
    locally from revision contents fetched ``wikimedia.api_batch_size`` (50)
    revisions per request (the compare API takes one pair per request).
    """

    # --- fetching (worker + training) ---
    # Pause between API requests.
    request_interval_seconds: float = Field(default=0.2, ge=0)
    # The worker retries less than batch jobs: an edit waits on this. After the
    # retries the edit keeps its Stage 1 score.
    worker_max_retries: int = Field(default=2, ge=0)
    worker_timeout_seconds: float = Field(default=15.0, gt=0)
    # Revision texts kept in memory (characters). The next edit to a page has
    # the previous revision as its parent, so hot pages hit this cache.
    content_cache_chars: int = Field(default=16_000_000, ge=0)
    # Computed diffs kept per revision (replays and re-scores do not refetch).
    diff_cache_size: int = Field(default=5_000, ge=0)

    # --- diff + text features ---
    # Replaced blocks up to this size are diffed word by word; bigger ones count
    # as removed + added whole (bounds CPU on huge rewrites).
    word_diff_max_chars: int = Field(default=20_000, ge=0)
    # Line-diff work bound (lines x lines) before falling back to "all changed".
    line_diff_max_cells: int = Field(default=4_000_000, ge=1)
    # Added text beyond this is ignored by the features (and not cached).
    max_text_chars: int = Field(default=20_000, ge=100)
    # New text at most (1 - this) of the old text = blanking.
    blanking_fraction: float = Field(default=0.9, gt=0, le=1)
    # Repeated-character run counted from this length ("!!!!", "aaaa").
    repeat_run_min: int = Field(default=4, ge=2)

    # --- TF-IDF char n-grams of added text (linear model) ---
    ngram_min: int = Field(default=2, ge=1)
    ngram_max: int = Field(default=5, ge=1)
    tfidf_max_chars: int = Field(default=5_000, ge=100)
    tfidf_min_df: int = Field(default=5, ge=1)
    tfidf_max_features: int = Field(default=50_000, ge=100)
    # L2 strengths tried for the Stage 2 logistic regression; best validation PR-AUC wins.
    c_grid: list[float] = [0.1, 0.3, 1.0, 3.0]

    # --- training (ml/train_stage2.py) ---
    cache_dir: str = "data/stage2"
    mlflow_experiment: str = "revert-stage2"
    # Live cost estimate: replay the last N hours of scored edits through the
    # worker's batching and cache (poll window = the worker's poll timeout).
    cost_lookback_hours: int = Field(default=24, ge=1)
    # Extra triggers reported in the cost / quality trade-off (>= the trigger).
    report_triggers: list[float] = [0.15, 0.2, 0.3, 0.5]


class RetrainSettings(BaseModel):
    """ml/retrain.py: the pipeline behind POST /models/train and the weekly schedule.

    Stage 1 is trained and recorded; with ``stage2`` the promotion gate is
    applied to the two-stage model built on it (so a retrain never drops
    Stage 2), otherwise to Stage 1 itself. Then the active model is benchmarked.
    """

    stage2: bool = True
    benchmark: bool = True


class BenchmarkSettings(BaseModel):
    """ml/benchmark.py: our model vs Wikimedia's Lift Wing revert-risk (SPEC §8).

    Lift Wing (2026-12): POST ``{"rev_id": N, "lang": "en"}`` to
    ``.../models/<model>:predict``; anonymous limit 50,000 req/h and 15 req/s
    per IP / User-Agent (wikitech Machine_Learning/LiftWing/API/External_usage).
    One revision per request (no batching), so requests are serial and paced.
    """

    liftwing_url: str = "https://api.wikimedia.org/service/lw/inference/v1/models"
    liftwing_model: str = "revertrisk-language-agnostic"
    lang: str = "en"
    # 0.1 s between requests = at most 10 req/s, below the 15 req/s anonymous cap.
    request_interval_seconds: float = Field(default=0.1, ge=0)
    max_retries: int = Field(default=4, ge=0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    # Random sample of labelled edits the model never saw (on or after its
    # holdout start), from the newest ``lookback_days`` of labelled data.
    sample_size: int = Field(default=500, ge=10)
    lookback_days: int = Field(default=7, ge=1)
    precision_at_k: int = Field(default=50, ge=1)
    # Paired bootstrap resamples for the PR-AUC difference's confidence interval.
    bootstrap_resamples: int = Field(default=1_000, ge=0)
    seed: int = 7
    # Lift Wing answers cached per (model, rev_id): reruns do not ask again.
    cache_dir: str = "data/benchmark"


class EditWarSettings(BaseModel):
    """Edit-war detector (SPEC §9).

    A war = at least ``min_reverts`` reverts on one page within
    ``window_minutes`` among at least ``min_users`` users who revert *each
    other*; it cools after ``cooldown_minutes`` without such a revert.
    """

    min_reverts: int = Field(default=3, ge=1)
    min_users: int = Field(default=2, ge=2)
    window_minutes: int = Field(default=60, ge=1)
    cooldown_minutes: int = Field(default=120, ge=1)
    check_interval_seconds: int = Field(default=60, ge=1)


class SpikeSettings(BaseModel):
    """Per-page spike detector (SPEC §9)."""

    window_minutes: int = Field(default=15, ge=1)
    baseline_days: int = Field(default=7, ge=1)
    min_edit_count: int = Field(default=5, ge=1)
    min_z_score: float = Field(default=4.0, gt=0)
    # Floor on the baseline standard deviation. A page that is never edited has
    # std 0 (z would be infinite); with the floor, z ~ edits above the mean.
    min_std: float = Field(default=1.0, gt=0)
    check_interval_seconds: int = Field(default=60, ge=1)


class ApiSettings(BaseModel):
    """FastAPI REST + WebSocket service (SPEC §10)."""

    # HS256 signing key for reviewer JWTs. Required when env=prod; in dev an
    # empty value means a random per-process key (tokens die on restart).
    jwt_secret: SecretStr = SecretStr("")
    jwt_ttl_minutes: int = Field(default=720, ge=1)
    # Browser origins allowed by CORS (the Vercel dashboard in prod).
    cors_origins: list[str] = ["http://localhost:3000"]

    # Live feed / flags paging.
    live_default_limit: int = Field(default=50, ge=1)
    max_limit: int = Field(default=500, ge=1)
    # How far back the live feed and the flag list look (chunk exclusion).
    live_lookback_hours: int = Field(default=24, ge=1)
    flags_lookback_days: int = Field(default=14, ge=1)

    # Trending (screen 4): spikes from the last N hours, top pages over the
    # last N minutes, sparklines of N 15-minute buckets.
    trending_spike_hours: int = Field(default=6, ge=1)
    trending_limit: int = Field(default=20, ge=1)
    top_pages_minutes: int = Field(default=60, ge=15)
    sparkline_buckets: int = Field(default=24, ge=2)
    analytics_max_days: int = Field(default=30, ge=1)

    # Diffs from the MediaWiki compare API: cached (a revision pair never
    # changes), few concurrent requests, short retries (a person is waiting).
    diff_cache_size: int = Field(default=512, ge=0)
    diff_max_concurrency: int = Field(default=2, ge=1)
    diff_timeout_seconds: float = Field(default=10.0, gt=0)
    diff_max_retries: int = Field(default=2, ge=0)

    # /health/system scrapes these Prometheus endpoints.
    metrics_targets: dict[str, str] = {
        "ingestor": "http://localhost:9101/metrics",
        "worker": "http://localhost:9102/metrics",
        "labeler": "http://localhost:9103/metrics",
    }
    metrics_timeout_seconds: float = Field(default=2.0, gt=0)

    # WebSocket /ws/live. The feed consumer has its own group so it never
    # takes partitions from the worker's "scorers". Every API replica needs a
    # distinct group (each one must see every message).
    ws_consumer_group: str = "api-live"
    ws_client_queue_size: int = Field(default=256, ge=1)
    ws_health_interval_seconds: float = Field(default=5.0, gt=0)
    ws_dedupe_size: int = Field(default=10_000, ge=0)

    # POST /models/train (and the schedule) run this script with the API's Python:
    # Stage 1 -> Stage 2 -> one promotion gate -> benchmark (ml/retrain.py).
    train_script: str = "ml/retrain.py"
    # Weekly retraining: a run starts when the newest model version is this old
    # (a manual run resets the clock). Checked every retrain_check_minutes; after
    # a scheduled run fails, the next attempt waits retrain_retry_hours.
    retrain_schedule_enabled: bool = True
    retrain_interval_days: float = Field(default=7.0, gt=0)
    retrain_check_minutes: float = Field(default=60.0, gt=0)
    retrain_retry_hours: float = Field(default=24.0, gt=0)


class RetentionSettings(BaseModel):
    """Data retention (SPEC §7).

    Read by the schema migration when it installs the Timescale retention
    policies; changing it later needs a new migration (or
    ``remove_retention_policy`` + ``add_retention_policy``).
    """

    # Raw edits and their scores. Aggregates and labelled rows are kept longer.
    edits_days: int = Field(default=14, ge=1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REVERT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: LogLevel = "INFO"
    log_json: bool = False

    db: DatabaseSettings = DatabaseSettings()
    kafka: KafkaSettings = KafkaSettings()
    wikimedia: WikimediaSettings = WikimediaSettings()
    ingestor: IngestorSettings = IngestorSettings()
    worker: WorkerSettings = WorkerSettings()
    scoring: ScoringSettings = ScoringSettings()
    rules: RuleScoreSettings = RuleScoreSettings()
    labeler: LabelerSettings = LabelerSettings()
    bootstrap: BootstrapSettings = BootstrapSettings()
    training: TrainingSettings = TrainingSettings()
    stage2: Stage2Settings = Stage2Settings()
    retrain: RetrainSettings = RetrainSettings()
    benchmark: BenchmarkSettings = BenchmarkSettings()
    edit_war: EditWarSettings = EditWarSettings()
    spike: SpikeSettings = SpikeSettings()
    retention: RetentionSettings = RetentionSettings()
    api: ApiSettings = ApiSettings()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton. Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
