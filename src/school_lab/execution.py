"""Ограниченный запуск синхронных анализаторов с управляемым временем жизни."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import multiprocessing
import os
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from .analysis import AnalysisService, PreparedAnalysis
from .contracts import AnalysisProvenance, AnalysisReport
from .errors import (
    AnalyzerError, ConfigError, IdempotencyConflictError, IncompatibleSchemaError, InvalidReportError,
    ModelUnavailableError, QueueFullError, StateError,
)
from .job import AnalysisJob, JobErrorCode, JobStatus
from .models import Submission
from .state import SQLiteState

_LOG = logging.getLogger(__name__)
_PROCESS_CONTEXT = multiprocessing.get_context("spawn")
_POLL_SECONDS = 0.01


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    concurrency_limit: int = 3
    queue_limit: int = 32
    timeout_seconds: float = 10

    def __post_init__(self) -> None:
        if type(self.concurrency_limit) is not int or self.concurrency_limit < 1:
            raise ConfigError("concurrency_limit должен быть положительным целым")
        if type(self.queue_limit) is not int or self.queue_limit < 0:
            raise ConfigError("queue_limit должен быть неотрицательным целым")
        if (type(self.timeout_seconds) not in (int, float)
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ConfigError("timeout_seconds должен быть конечным положительным числом")


def _stop_when_supervisor_exits() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _error_code(error: Exception) -> JobErrorCode:
    cause = error.__cause__ if isinstance(error, AnalyzerError) else error
    if isinstance(cause, (InvalidReportError, IncompatibleSchemaError)):
        return JobErrorCode.INVALID_MODEL_RESPONSE
    if isinstance(cause, TimeoutError):
        return JobErrorCode.TIMEOUT
    if isinstance(cause, (ModelUnavailableError, ConnectionError)):
        return JobErrorCode.MODEL_UNAVAILABLE
    return JobErrorCode.ANALYZER_ERROR


def _run_child(analysis: PreparedAnalysis, result_path: Path) -> None:
    Thread(target=_stop_when_supervisor_exits, daemon=True).start()
    try:
        report = analysis.run()
        result = {"report": report.to_dict()}
    except Exception as exc:
        result = {"error": _error_code(exc)}
    # Родитель читает файл только после успешного выхода дочернего процесса.
    result_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


async def _run_process(
    analysis: PreparedAnalysis, cancelled: asyncio.Event, timeout: float,
) -> AnalysisReport | JobErrorCode | None:
    loop = asyncio.get_running_loop()
    with TemporaryDirectory(prefix="school-lab-") as directory:
        result_path = Path(directory) / "result.json"
        process = _PROCESS_CONTEXT.Process(target=_run_child, args=(analysis, result_path), daemon=True)
        deadline = loop.time() + timeout
        try:
            process.start()
            while True:
                if cancelled.is_set():
                    return None
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return JobErrorCode.TIMEOUT
                if not process.is_alive():
                    break
                await asyncio.sleep(min(remaining, _POLL_SECONDS))
            if process.exitcode != 0:
                return JobErrorCode.WORKER_ERROR
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if "error" in result:
                return JobErrorCode(result["error"])
            return AnalysisReport.from_dict(result["report"])
        finally:
            if process.pid is not None:
                if process.is_alive():
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                process.join()
            process.close()


class JobExecutor:
    """Очередь FIFO и активные процессы. Методы принадлежат одному event loop."""

    def __init__(
        self, state: SQLiteState, analysis: AnalysisService, limits: ExecutionLimits,
        provenance: Mapping[str, AnalysisProvenance] | None = None,
    ) -> None:
        self._state = state
        self._analysis = analysis
        self._limits = limits
        self._provenance = dict(provenance or {})
        self._pending: dict[str, PreparedAnalysis] = {}
        self._active: dict[str, tuple[asyncio.Event, asyncio.Task[None]]] = {}
        self._closing = False

    def enqueue(self, submission: Submission, analyzer_id: str, requester: str, key: str) -> AnalysisJob:
        existing = self._state.find_request(requester, key)
        if existing is not None and (existing.submission_hash, existing.analyzer_id) != (
            submission.content_hash, analyzer_id,
        ):
            raise IdempotencyConflictError("Idempotency-Key уже связан с другим запросом")
        provenance = self._provenance.get(analyzer_id, AnalysisProvenance())
        analysis = self._analysis.prepare(analyzer_id, submission, provenance)
        if existing is not None:
            if existing.config_hash != analysis.context.config_hash:
                raise IdempotencyConflictError("Idempotency-Key уже связан с другим запросом")
            return existing
        if self._closing:
            raise StateError("исполнитель остановлен")
        if len(self._active) >= self._limits.concurrency_limit and len(self._pending) >= self._limits.queue_limit:
            raise QueueFullError("очередь анализа заполнена")
        job = self._state.enqueue(analysis, requester, key)
        self._pending[job.job_id] = analysis
        self._dispatch()
        return job

    def _dispatch(self) -> None:
        while not self._closing and self._pending and len(self._active) < self._limits.concurrency_limit:
            job_id = next(iter(self._pending))
            analysis = self._pending.pop(job_id)
            cancelled = asyncio.Event()
            self._active[job_id] = (cancelled, asyncio.create_task(self._run(job_id, analysis, cancelled)))

    async def _run(self, job_id: str, analysis: PreparedAnalysis, cancelled: asyncio.Event) -> None:
        try:
            if cancelled.is_set():
                self._state.cancel(job_id)
                return
            self._state.start(job_id)
            try:
                outcome = await _run_process(analysis, cancelled, self._limits.timeout_seconds)
            except Exception:
                outcome = JobErrorCode.WORKER_ERROR
            if outcome is None:
                self._state.cancel(job_id)
            elif isinstance(outcome, JobErrorCode):
                self._state.fail(job_id, outcome)
            else:
                try:
                    self._state.succeed(job_id, outcome)
                except (sqlite3.Error, StateError, ValueError):
                    self._state.fail(job_id, JobErrorCode.STORAGE_ERROR)
        except asyncio.CancelledError:
            try:
                self._state.cancel(job_id)
            except (sqlite3.Error, StateError):
                _LOG.error("cannot persist cancellation job_id=%s", job_id)
            raise
        except (sqlite3.Error, StateError):
            _LOG.error("cannot persist job state job_id=%s", job_id)
        finally:
            self._active.pop(job_id)
            self._dispatch()

    async def cancel(self, job: AnalysisJob) -> AnalysisJob:
        if job.job_id in self._pending:
            result = self._state.cancel(job.job_id)
            del self._pending[job.job_id]
            return result
        active = self._active.get(job.job_id)
        if active is not None:
            active[0].set()
            # Отмена HTTP-запроса не отменяет уборку процесса.
            await asyncio.shield(active[1])
        current = self._state.get_job(job.job_id)
        if current is None or current.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            raise StateError("не удалось сохранить отмену задания")
        return current

    async def close(self) -> None:
        self._closing = True
        active = tuple(self._active.values())
        for cancelled, _ in active:
            cancelled.set()
        try:
            for job_id in self._pending:
                self._state.cancel(job_id)
        finally:
            self._pending.clear()
            if active:
                await asyncio.gather(*(task for _, task in active))
