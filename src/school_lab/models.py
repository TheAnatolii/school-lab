"""Доменные модели. Все dataclass неизменяемы (frozen) — анализаторы не могут испортить сдачу."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .hashing import canonical_json, sha256_hex


@dataclass(frozen=True, slots=True)
class AIDeclaration:
    used: bool
    tool: str | None
    purpose: str | None
    verified_by_student: bool


@dataclass(frozen=True, slots=True)
class Submission:
    """Одна версия сдачи. Новая версия работы = новый submission_id."""

    schema_version: int
    submission_id: str
    student_id: str
    assignment_id: str
    submitted_at: str  # исходное ISO 8601 представление с часовым поясом
    text: str
    code: str
    template_id: str | None
    ai_declaration: AIDeclaration

    @property
    def content_hash(self) -> str:
        """SHA-256 всей валидированной версии, включая ID и декларацию."""
        return sha256_hex(canonical_json(asdict(self)))


@dataclass(frozen=True, slots=True)
class Requirement:
    id: str
    description: str
    keywords: tuple[str, ...] = ()  # пусто -> автоматически не проверяется


@dataclass(frozen=True, slots=True)
class Assignment:
    assignment_id: str
    title: str = ""
    requirements: tuple[Requirement, ...] = ()
    allowed_template: tuple[str, ...] = ()
