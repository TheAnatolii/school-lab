"""Локальные stubs и строгая граница ответа модели v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..errors import IncompatibleSchemaError, InvalidReportError


@dataclass(frozen=True, slots=True)
class ModelFeedback:
    schema_version: int
    explanation: str
    review_required: bool


def parse_feedback(raw: object) -> ModelFeedback:
    if not isinstance(raw, dict) or set(raw) != {"schema_version", "explanation", "review_required"}:
        raise InvalidReportError("model-stub", ["ответ модели: обязательные/неизвестные поля"])
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise IncompatibleSchemaError("поддерживается только версия ответа модели 1")
    if not isinstance(raw["explanation"], str) or not raw["explanation"].strip():
        raise InvalidReportError("model-stub", ["объяснение модели должно быть непустой строкой"])
    if type(raw["review_required"]) is not bool:
        raise InvalidReportError("model-stub", ["review_required модели должен быть bool"])
    return ModelFeedback(**raw)


class LocalModelStub:
    def generate(self, payload: Mapping[str, object]) -> object:
        return {"schema_version": 1, "explanation": "Локальный stub: семантическая корректность не проверена.",
                "review_required": True}


class IncompleteModelStub:
    """Углубление AI: отказ до создания отчёта при неполном внешнем ответе."""

    def generate(self, payload: Mapping[str, object]) -> object:
        return {"schema_version": 1, "explanation": "Неполный ответ"}
