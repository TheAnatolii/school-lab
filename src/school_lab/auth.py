"""Учебный адаптер непрозрачных токенов для студента и преподавателя."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .errors import ConfigError, FormatError
from .hashing import canonical_json
from .models import Submission
from .parsing import decode_json


@dataclass(frozen=True, slots=True)
class Principal:
    role: Literal["student", "teacher"]
    id: str
    assignments: frozenset[str] = frozenset()

    @property
    def scope(self) -> str:
        return canonical_json([self.role, self.id])

    def can_read(self, submission: Submission) -> bool:
        if self.role == "student":
            return self.id == submission.student_id
        return submission.assignment_id in self.assignments


def load_principals(path: str | Path) -> dict[str, Principal]:
    try:
        data = decode_json(Path(path).read_text(encoding="utf-8"))
    except FormatError as exc:
        raise ConfigError("ожидается JSON-объект с настройками доступа") from exc
    if not isinstance(data, dict) or not data:
        raise ConfigError("настройки доступа должны содержать хотя бы один профиль")
    principals = {}
    for token, profile in data.items():
        if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", token):
            raise ConfigError("недопустимый формат Bearer-токена")
        if not isinstance(profile, dict) or set(profile) - {"role", "id", "assignments"}:
            raise ConfigError("ожидается профиль с полями role, id и assignments для преподавателя")
        role = profile.get("role")
        principal_id = profile.get("id")
        assignments = profile.get("assignments", [])
        if (
            role not in ("student", "teacher") or not isinstance(principal_id, str) or not principal_id.strip()
            or not isinstance(assignments, list)
            or any(not isinstance(item, str) or not item.strip() for item in assignments)
            or (role == "teacher" and "assignments" not in profile)
            or (role == "student" and "assignments" in profile)
        ):
            raise ConfigError("некорректная роль, идентификатор или список заданий в профиле")
        principals[token] = Principal(role, principal_id, frozenset(assignments))
    return principals
