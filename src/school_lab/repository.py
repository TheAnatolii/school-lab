"""Интерфейс репозитория сдач и реализация в памяти."""

from __future__ import annotations

from typing import Protocol

from .models import Submission


class SubmissionRepository(Protocol):
    def get(self, submission_id: str) -> Submission | None: ...

    def add(self, submission: Submission) -> None: ...

    def all(self) -> list[Submission]: ...

    def __len__(self) -> int: ...


class DuplicateSubmissionError(ValueError):
    """Попытка вставить уже занятый submission_id."""


class InMemorySubmissionRepository:
    def __init__(self) -> None:
        self._items: dict[str, Submission] = {}

    def get(self, submission_id: str) -> Submission | None:
        return self._items.get(submission_id)

    def add(self, submission: Submission) -> None:
        if submission.submission_id in self._items:
            raise DuplicateSubmissionError(f"submission_id {submission.submission_id!r} уже существует")
        self._items[submission.submission_id] = submission

    def all(self) -> list[Submission]:
        return list(self._items.values())

    def __len__(self) -> int:
        return len(self._items)
