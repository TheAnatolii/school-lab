"""HTTP-интерфейс общих моделей приёма и фонового анализа."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, StringConstraints

from .ai.analyzers import MODEL_STUB_ID
from .analysis import AnalysisService
from .assignments import AssignmentProvider
from .auth import Principal
from . import __version__
from .contracts import AnalysisProvenance, Outcome
from .errors import (
    AssignmentNotFoundError, IdempotencyConflictError, QueueFullError, StateError, SubmissionError,
    UnknownAnalyzerError,
)
from .execution import ExecutionLimits, JobExecutor
from .intake import IntakeService, IntakeStatus
from .job import AnalysisJob
from .models import Submission
from .parsing import decode_json, parse_submission
from .registry import AnalyzerRegistry, default_registry
from .state import SQLiteState, worker_lease


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    analyzer_id: Annotated[str, StringConstraints(min_length=1, strict=True)]


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Outcome
    rationale: Annotated[str, StringConstraints(strict=True, max_length=4000)] = ""


def create_app(
    database: str | Path,
    assignments: AssignmentProvider,
    principals: Mapping[str, Principal],
    *,
    limits: ExecutionLimits = ExecutionLimits(),
    registry: AnalyzerRegistry | None = None,
    configs: Mapping[str, Mapping[str, object]] | None = None,
    provenance: Mapping[str, AnalysisProvenance] | None = None,
) -> FastAPI:
    metadata = dict(provenance or {})
    if registry is None:
        registry = default_registry()
        metadata.setdefault(MODEL_STUB_ID, AnalysisProvenance(model_version="local-stub-v1"))
    analysis = AnalysisService(registry, assignments, registry.ids(), configs)
    auth = dict(principals)
    bearer = HTTPBearer(auto_error=False)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with worker_lease(database):
            store = SQLiteState(database)
            try:
                store.recover_interrupted()
                executor = JobExecutor(store, analysis, limits, metadata)
                app.state.store = store
                app.state.executor = executor
                app.state.intake = IntakeService(store)
                try:
                    yield
                finally:
                    await executor.close()
            finally:
                store.close()

    app = FastAPI(title="school-lab", version=__version__, lifespan=lifespan)

    async def authenticate(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Principal:
        principal = auth.get(credentials.credentials) if credentials is not None else None
        if principal is None:
            raise HTTPException(401, detail="требуется действующий Bearer-токен", headers={"WWW-Authenticate": "Bearer"})
        return principal

    def visible_submission(store: SQLiteState, submission_id: str, principal: Principal) -> Submission:
        submission = store.get(submission_id)
        if submission is None or not principal.can_read(submission):
            raise HTTPException(404, detail="сдача не найдена")
        return submission

    def visible_job(store: SQLiteState, job_id: str, principal: Principal) -> AnalysisJob:
        job = store.get_job(job_id)
        if job is not None:
            submission = store.get(job.submission_id)
            if submission is not None and principal.can_read(submission):
                return job
        raise HTTPException(404, detail="задание анализа не найдено")

    @app.exception_handler(sqlite3.Error)
    @app.exception_handler(StateError)
    async def storage_unavailable(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "состояние анализа временно недоступно"})

    @app.post("/submissions", status_code=201)
    async def submit(request: Request, principal: Principal = Depends(authenticate)) -> JSONResponse:
        if principal.role != "student":
            raise HTTPException(403, detail="сдавать работы может студент")
        try:
            source = (await request.body()).decode("utf-8")
            submission = parse_submission(decode_json(source))
        except SubmissionError as exc:
            raise HTTPException(422, detail=[issue.to_dict() for issue in exc.issues]) from exc
        except UnicodeDecodeError as exc:
            raise HTTPException(422, detail="ожидается JSON в UTF-8") from exc
        if not principal.can_read(submission):
            raise HTTPException(404, detail="сдача не найдена")
        if assignments.get(submission.assignment_id) is None:
            raise HTTPException(422, detail="учебное задание не найдено")
        result = request.app.state.intake.submit(submission)
        if result.status is IntakeStatus.CONFLICT:
            if not principal.can_read(result.submission):
                raise HTTPException(404, detail="сдача не найдена")
            raise HTTPException(409, detail="submission_id уже занят")
        return JSONResponse(
            status_code=201 if result.status is IntakeStatus.ACCEPTED else 200,
            content={"submission_id": result.submission.submission_id,
                     "submission_hash": result.submission.content_hash, "status": result.status},
        )

    @app.post("/submissions/{submission_id:path}/analysis", status_code=202)
    async def enqueue(
        submission_id: str, payload: AnalysisRequest, request: Request,
        key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=200)],
        principal: Principal = Depends(authenticate),
    ) -> dict:
        submission = visible_submission(request.app.state.store, submission_id, principal)
        if not key.strip():
            raise HTTPException(422, detail="Idempotency-Key должен быть непустым")
        try:
            job = request.app.state.executor.enqueue(submission, payload.analyzer_id, principal.scope, key)
        except IdempotencyConflictError as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(429, detail=str(exc)) from exc
        except (UnknownAnalyzerError, AssignmentNotFoundError) as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        return job.to_dict()

    @app.get("/jobs/{job_id}")
    async def status(job_id: str, request: Request, principal: Principal = Depends(authenticate)) -> dict:
        store = request.app.state.store
        job = visible_job(store, job_id, principal)
        return {**job.to_dict(), "attempts": store.attempts(job_id)}

    @app.get("/submissions/{submission_id:path}/source")
    async def source(submission_id: str, request: Request, principal: Principal = Depends(authenticate)) -> dict:
        return asdict(visible_submission(request.app.state.store, submission_id, principal))

    @app.get("/submissions/{submission_id:path}/reports")
    async def reports(submission_id: str, request: Request, principal: Principal = Depends(authenticate)) -> list[dict]:
        store = request.app.state.store
        visible_submission(store, submission_id, principal)
        return [{"job_id": job_id, **report.to_dict()} for job_id, report in store.reports(submission_id)]

    async def report_reader(report_id: str, request: Request,
                            principal: Principal = Depends(authenticate)) -> Principal:
        submission = request.app.state.store.report_submission(report_id)
        if submission is None or not principal.can_read(submission):
            raise HTTPException(404, detail="отчёт не найден")
        return principal

    @app.post("/reports/{report_id}/decisions", status_code=201)
    async def decide(report_id: str, payload: DecisionRequest, request: Request,
                     principal: Principal = Depends(report_reader)) -> dict:
        if principal.role != "teacher":
            raise HTTPException(403, detail="решение принимает преподаватель")
        try:
            return asdict(request.app.state.store.decide(
                report_id, principal.id, payload.outcome, payload.rationale,
            ))
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc

    @app.get("/reports/{report_id}/decisions")
    async def decisions(report_id: str, request: Request,
                        principal: Principal = Depends(report_reader)) -> list[dict]:
        history = request.app.state.store.decisions(report_id)
        if principal.role == "teacher":
            return [asdict(item) for item in history]
        return [{"outcome": item.outcome, "rationale": item.rationale, "created_at": item.created_at}
                for item in history]

    @app.post("/jobs/{job_id}/cancel")
    async def cancel(job_id: str, request: Request, principal: Principal = Depends(authenticate)) -> dict:
        job = visible_job(request.app.state.store, job_id, principal)
        return (await request.app.state.executor.cancel(job)).to_dict()

    return app
