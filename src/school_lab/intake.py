"""Сервис приёма: не знает ни про stdin, ни про HTTP, ни про формат хранения."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .errors import ErrorCode, Issue
from .models import Submission
from .parsing import parse_submission_line
from .repository import DuplicateSubmissionError, SubmissionRepository


class IntakeStatus(str, Enum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class IntakeResult:
    status: IntakeStatus
    submission: Submission  # для accepted — новая; для duplicate/conflict — УЖЕ ХРАНИМАЯ
    issue: Issue | None = None  # заполнено только для conflict


class IntakeService:
    """Дубликат и конфликт — штатные исходы приёма, а не исключения: возвращаются статусом."""

    def __init__(self, repository: SubmissionRepository) -> None:
        self._repository = repository

    def submit(self, submission: Submission) -> IntakeResult:
        existing = self._repository.get(submission.submission_id)
        if existing is None:
            try:
                self._repository.add(submission)
            except DuplicateSubmissionError:
                # Сдача могла появиться между чтением и вставкой. Удаления исходных версий нет.
                existing = self._repository.get(submission.submission_id)
                if existing is None:
                    raise
            else:
                return IntakeResult(IntakeStatus.ACCEPTED, submission)
        if existing.content_hash == submission.content_hash:
            return IntakeResult(IntakeStatus.DUPLICATE, existing)
        issue = Issue(
            ErrorCode.ID_CONFLICT,
            "submission_id",
            f"submission_id «{submission.submission_id}» уже принят с другим содержимым "
            f"(хеш {existing.content_hash[:12]} ≠ {submission.content_hash[:12]}); "
            "новая версия работы должна иметь новый submission_id",
        )
        return IntakeResult(IntakeStatus.CONFLICT, existing, issue)

    def submit_line(self, line: str) -> IntakeResult:
        """Разбор + приём. Бросает FormatError / SchemaError."""
        return self.submit(parse_submission_line(line))
