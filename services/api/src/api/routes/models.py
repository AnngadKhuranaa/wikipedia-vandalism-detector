"""GET /models, GET /models/active, POST /models/train, GET /models/train."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text

from api.deps import CurrentReviewer, State
from api.schemas import ModelOut, TrainingOut
from api.training import TrainingAlreadyRunningError

router = APIRouter(prefix="/models", tags=["models"])

# Never model_text: it is the whole serialized model.
MODEL_COLS = """version, created_at, train_rows, metrics, is_active, benchmark, threshold,
                feature_version, feature_names, mlflow_run_id, promotion"""


@router.get("", response_model=list[ModelOut])
def list_models(state: State) -> list[ModelOut]:
    """Every trained version, newest first, with metrics and the promotion decision."""
    with state.engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT {MODEL_COLS} FROM model_versions ORDER BY created_at DESC")  # noqa: S608
        ).all()
    return [ModelOut.model_validate(r) for r in rows]


@router.get("/active", response_model=ModelOut)
def active_model(state: State) -> ModelOut:
    with state.engine.connect() as conn:
        row = conn.execute(
            text(f"SELECT {MODEL_COLS} FROM model_versions WHERE is_active")  # noqa: S608
        ).one_or_none()
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "no active model; the worker scores with rules-v0"
        )
    return ModelOut.model_validate(row)


@router.post("/train", response_model=TrainingOut, status_code=status.HTTP_202_ACCEPTED)
async def train(state: State, reviewer: CurrentReviewer) -> TrainingOut:
    """Start the retraining pipeline (ml/retrain.py) in the background, one run at a
    time (the weekly schedule shares it). Poll GET /models/train."""
    try:
        started = await state.trainer.start(reviewer.email)
        return TrainingOut.model_validate({**started, "schedule": state.scheduler.describe()})
    except TrainingAlreadyRunningError:
        raise HTTPException(status.HTTP_409_CONFLICT, "a training run is in progress") from None


@router.get("/train", response_model=TrainingOut)
def training_status(state: State) -> TrainingOut:
    """The last run (manual or scheduled) and when the next scheduled run is due."""
    return TrainingOut.model_validate(
        {**state.trainer.state(), "schedule": state.scheduler.describe()}
    )
