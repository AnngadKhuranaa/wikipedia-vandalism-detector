"""POST /models/train: run ml/train.py as a subprocess, one run at a time.

Training is minutes of CPU and needs the ML stack, so it never runs in the
API's event loop or threads. The API only starts the script and reports its
status. The promotion gate and its advisory lock live in train.py itself, so
even two concurrent runs (e.g. a second API instance) cannot both promote.
Status is in memory: after an API restart the last run's outcome is in
model_versions / MLflow, not here.
"""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from revert_core.logging import get_logger

log = get_logger(__name__)

TrainStatus = Literal["idle", "running", "succeeded", "failed"]


class TrainingAlreadyRunningError(Exception):
    pass


@dataclass
class TrainingRunner:
    command: Sequence[str]
    cwd: Path
    status: TrainStatus = "idle"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    started_by: str | None = None
    exit_code: int | None = None
    output_tail: deque[str] = field(default_factory=lambda: deque(maxlen=40))
    _task: asyncio.Task[None] | None = None

    @classmethod
    def for_script(cls, script: str, repo_root: Path) -> TrainingRunner:
        return cls(command=[sys.executable, script], cwd=repo_root)

    def state(self) -> dict[str, object]:
        return {
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "started_by": self.started_by,
            "exit_code": self.exit_code,
            "output_tail": list(self.output_tail),
        }

    async def start(self, started_by: str) -> dict[str, object]:
        if self.status == "running":
            raise TrainingAlreadyRunningError
        self.status = "running"
        self.started_at = datetime.now(UTC)
        self.finished_at = None
        self.exit_code = None
        self.started_by = started_by
        self.output_tail.clear()
        self._task = asyncio.create_task(self._run())
        return self.state()

    async def _run(self) -> None:
        log.info("training started: %s", " ".join(self.command))
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.command,
                cwd=self.cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            assert proc.stdout is not None  # noqa: S101 - set by PIPE above
            async for line in proc.stdout:
                self.output_tail.append(line.decode(errors="replace").rstrip())
            self.exit_code = await proc.wait()
            self.status = "succeeded" if self.exit_code == 0 else "failed"
        except OSError as exc:
            self.output_tail.append(f"could not start training: {exc}")
            self.status = "failed"
        finally:
            self.finished_at = datetime.now(UTC)
            log.info("training %s (exit %s)", self.status, self.exit_code)

    async def wait(self) -> None:
        """Until the current run (if any) has finished."""
        if self._task is not None:
            await asyncio.shield(self._task)

    async def stop(self) -> None:
        """Stop following the run (API shutdown). The training process itself
        keeps going and still records its result in model_versions / MLflow."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
