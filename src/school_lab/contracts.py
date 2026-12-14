"""Синхронный plugin API и неизменяемый контракт отчёта из лекции."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

from .errors import ConfigError
from .hashing import hash_config
from .models import Assignment, Submission


class Outcome(StrEnum):
    NO_ISSUE = "no_issue"
    NEEDS_CLARIFICATION = "needs_clarification"
    POLICY_VIOLATION = "policy_violation"


@dataclass(frozen=True, slots=True)
class TeacherDecision:
    decision_id: str
    report_id: str
    teacher_id: str
    outcome: Outcome
    rationale: str
    created_at: str

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, Outcome):
            raise ValueError("неизвестное решение")
        if self.outcome == Outcome.POLICY_VIOLATION and not self.rationale.strip():
            raise ValueError("для policy_violation требуется обоснование")


@dataclass(frozen=True, slots=True)
class Evidence:
    submission_id: str
    field: Literal["text", "code"]
    start_line: int
    end_line: int


@dataclass(frozen=True, slots=True)
class Finding:
    kind: Literal["similarity", "rubric_feedback", "processing_error"]
    score: float | None
    evidence: tuple[Evidence, ...]
    explanation: str
    criteria: tuple[Criterion, ...] = ()


@dataclass(frozen=True, slots=True)
class Criterion:
    requirement_id: str
    status: Literal["keyword_found", "citation_found", "insufficient_evidence"]
    evidence_index: int | None = None


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    report_id: str
    submission_id: str
    submission_hash: str
    analyzer_id: str
    analyzer_version: str
    config_hash: str
    findings: tuple[Finding, ...]
    created_at: str
    review_required: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnalysisReport:
        """Восстановить типы вложенных полей из сохранённого JSON отчёта."""
        findings = tuple(
            Finding(item["kind"], item["score"], tuple(Evidence(**ev) for ev in item["evidence"]),
                    item["explanation"], tuple(Criterion(**c) for c in item.get("criteria", ())))
            for item in data["findings"]
        )
        return cls(**{**data, "findings": findings})


@dataclass(frozen=True, slots=True)
class AnalysisProvenance:
    analyzer_version: str = ""
    model_version: str | None = None
    index_version: str | None = None
    mlflow_run_uri: str | None = None
    batch_size: Literal[1] = 1

    def __post_init__(self) -> None:
        if self.mlflow_run_uri is not None and (
            not isinstance(self.mlflow_run_uri, str) or not re.fullmatch(r"runs:/[A-Za-z0-9_.\-/]+", self.mlflow_run_uri)
        ):
            raise ConfigError("для MLflow нужна ссылка вида runs:/<run_id>[/artifact]")
        if type(self.batch_size) is not int or self.batch_size != 1:
            raise ConfigError("исполнитель использует batch_size=1")


@dataclass(frozen=True, slots=True)
class AnalysisContext:
    assignment: Assignment
    mode: str = "ml"
    config_version: str = "1"
    feature_schema_version: str = "features-v1"
    prompt_template_version: str = "prompt-v1"
    execution: AnalysisProvenance | None = None

    def config_payload(self) -> dict[str, object]:
        version = (
            {"prompt_template_version": self.prompt_template_version}
            if self.mode == "llm" else {"feature_schema_version": self.feature_schema_version}
        )
        payload = {"assignment": asdict(self.assignment), "mode": self.mode,
                   "config_version": self.config_version, **version}
        if self.execution is not None:
            payload.update(execution=asdict(self.execution), feature_schema_version=self.feature_schema_version)
        return payload

    @property
    def config_hash(self) -> str:
        return hash_config(self.config_payload())


@runtime_checkable
class Analyzer(Protocol):
    analyzer_id: str
    analyzer_version: str

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport: ...


def make_report(submission: Submission, context: AnalysisContext, analyzer_id: str,
                analyzer_version: str, findings: tuple[Finding, ...], *,
                review_required: bool = False) -> AnalysisReport:
    return AnalysisReport(
        report_id=str(uuid4()), submission_id=submission.submission_id,
        submission_hash=submission.content_hash, analyzer_id=analyzer_id,
        analyzer_version=analyzer_version, config_hash=context.config_hash,
        findings=findings, created_at=datetime.now(timezone.utc).isoformat(),
        review_required=review_required,
    )
