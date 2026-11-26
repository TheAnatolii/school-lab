"""Подготовка входа, оценивание, model-adapter и оформление независимы."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from ..contracts import AnalysisContext, Evidence
from ..models import Requirement, Submission


@dataclass(frozen=True, slots=True)
class PreparedInput:
    submission_id: str
    assignment_id: str
    text_lines: tuple[str, ...]
    code_lines: tuple[str, ...]
    requirements: tuple[Requirement, ...]
    schema_version: str
    # v1: исходные строки. v2: те же строки плюс счётчики (text, code).
    nonempty_counts: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class AnalysisOutcome:
    score: float | None
    satisfied: tuple[str, ...]
    unmet: tuple[str, ...]
    manual: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    schema_version: str
    model_explanation: str = ""
    review_required: bool = True


class InputPreparer(Protocol):
    def prepare(self, submission: Submission, context: AnalysisContext) -> PreparedInput: ...


class Evaluator(Protocol):
    def evaluate(self, prepared: PreparedInput) -> AnalysisOutcome: ...


class FeedbackBuilder(Protocol):
    def build(self, prepared: PreparedInput, outcome: AnalysisOutcome) -> str: ...


class ModelAdapter(Protocol):
    def generate(self, payload: Mapping[str, object]) -> object: ...
