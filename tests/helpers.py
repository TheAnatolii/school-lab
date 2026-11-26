from __future__ import annotations

import json
from typing import Any

from school_lab.assignments import InMemoryAssignmentProvider
from school_lab.contracts import AnalysisContext
from school_lab.models import AIDeclaration, Assignment, Requirement, Submission
from school_lab.parsing import parse_submission

TEMPLATE = ("def solve(data):", "    raise NotImplementedError")

ASSIGNMENT = Assignment(
    assignment_id="lab-1",
    title="demo",
    requirements=(
        Requirement("R1", "функция", ("def ",)),
        Requirement("R2", "класс", ("class ",)),
        Requirement("R3", "объяснение", ()),
    ),
    allowed_template=TEMPLATE,
)


def payload(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "template_id": None,
        "submission_id": "s-1",
        "student_id": "st-1",
        "assignment_id": "lab-1",
        "submitted_at": "2026-09-10T10:00:00+03:00",
        "text": "Объяснение\n\nвторая строка",
        "code": "def solve(data):\n    raise NotImplementedError\n\nx = 1\n",
        "ai_declaration": {"used": False, "tool": None, "purpose": None, "verified_by_student": True},
    }
    data.update(overrides)
    return data


def line(**overrides: Any) -> str:
    return json.dumps(payload(**overrides), ensure_ascii=False)


def submission(**overrides: Any) -> Submission:
    return parse_submission(payload(**overrides))


def context(assignment: Assignment = ASSIGNMENT) -> AnalysisContext:
    return AnalysisContext(assignment)


def provider() -> InMemoryAssignmentProvider:
    return InMemoryAssignmentProvider([ASSIGNMENT])


__all__ = ["AIDeclaration", "ASSIGNMENT", "context", "line", "payload", "provider", "submission"]
