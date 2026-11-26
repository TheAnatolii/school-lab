"""Импорт потока строк: одна плохая строка не останавливает остальные."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .errors import Issue, SubmissionError
from .intake import IntakeService, IntakeStatus
from .sources import SourceRecord, SubmissionSource
from .parsing import parse_submission


@dataclass(frozen=True)
class ImportIssue:
    line_no: int
    issue: Issue

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line_no, **self.issue.to_dict()}


@dataclass
class ImportReport:
    accepted: list[str] = field(default_factory=list)
    duplicate: list[str] = field(default_factory=list)
    errors: list[ImportIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": list(self.accepted),
            "duplicate": list(self.duplicate),
            "errors": [e.to_dict() for e in self.errors],
            "counts": {
                "accepted": len(self.accepted),
                "duplicate": len(self.duplicate),
                "errors": len(self.errors),
            },
        }


def import_records(records: Iterable[SourceRecord], service: IntakeService) -> ImportReport:
    """Один и тот же код вызывается и из CLI, и напрямую из Python."""
    report = ImportReport()
    for record in records:
        try:
            if record.error is not None:
                raise record.error
            result = service.submit(parse_submission(record.raw))
        except SubmissionError as exc:
            report.errors.extend(ImportIssue(record.line_no, issue) for issue in exc.issues)
            continue
        if result.status is IntakeStatus.ACCEPTED:
            report.accepted.append(result.submission.submission_id)
        elif result.status is IntakeStatus.DUPLICATE:
            report.duplicate.append(result.submission.submission_id)
        elif result.issue is not None:  # CONFLICT
            report.errors.append(ImportIssue(record.line_no, result.issue))
    return report


def import_source(source: SubmissionSource, service: IntakeService) -> ImportReport:
    with source.open() as records:
        return import_records(records, service)
