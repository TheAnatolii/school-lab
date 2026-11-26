"""Синхронный plugin API и неизменяемый контракт отчёта из лекции."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

from .hashing import hash_config
from .models import Assignment, Submission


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


@dataclass(frozen=True, slots=True)
class AnalysisContext:
    assignment: Assignment
    mode: str = "ml"
    config_version: str = "1"
    feature_schema_version: str = "features-v1"
    prompt_template_version: str = "prompt-v1"

    def config_payload(self) -> dict[str, object]:
        version = (
            {"prompt_template_version": self.prompt_template_version}
            if self.mode == "llm" else {"feature_schema_version": self.feature_schema_version}
        )
        return {"assignment": asdict(self.assignment), "mode": self.mode,
                "config_version": self.config_version, **version}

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
