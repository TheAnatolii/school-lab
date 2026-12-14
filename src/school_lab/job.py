"""Сохранённая попытка анализа и её состояния."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from .contracts import AnalysisProvenance


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class JobErrorCode(StrEnum):
    TIMEOUT = "timeout"
    MODEL_UNAVAILABLE = "model_unavailable"
    INVALID_MODEL_RESPONSE = "invalid_model_response"
    INPUT_TOO_LONG = "input_too_long"
    INCOMPATIBLE_SCHEMA = "incompatible_schema"
    ANALYZER_ERROR = "analyzer_error"
    WORKER_ERROR = "worker_error"
    STORAGE_ERROR = "storage_error"
    INTERRUPTED = "interrupted"

    @property
    def transient(self) -> bool:
        # При тайм-ауте неизвестно, завершилась ли операция у провайдера.
        return self is JobErrorCode.MODEL_UNAVAILABLE


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class AnalysisJob:
    job_id: str
    submission_id: str
    submission_hash: str
    analyzer_id: str
    config_hash: str
    status: JobStatus
    attempt_no: int
    created_at: str
    started_at: str | None
    finished_at: str | None
    error_code: JobErrorCode | None
    mode: str
    config_version: str
    feature_schema_version: str
    prompt_template_version: str | None
    provenance: AnalysisProvenance

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
