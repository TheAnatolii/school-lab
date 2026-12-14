"""Ошибки доменного слоя.

Здесь нет ни HTTP-статусов, ни привязки к CLI: это чистые доменные исключения.
Ошибка валидации всегда состоит из ``Issue`` с полями ``code``, ``field``, ``message``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class ErrorKind(str, Enum):
    """Три различимых класса проблем входных данных."""

    FORMAT = "format"  # строка вообще не разобрана как JSON-объект
    SCHEMA = "schema"  # JSON корректен, но нарушает схему
    CONFLICT = "conflict"  # submission_id уже занят другим содержимым


class ErrorCode(str, Enum):
    INVALID_JSON = "invalid_json"
    NOT_AN_OBJECT = "not_an_object"
    MISSING_FIELD = "missing_field"
    UNKNOWN_FIELD = "unknown_field"
    INVALID_TYPE = "invalid_type"
    EMPTY_VALUE = "empty_value"
    INVALID_TIMESTAMP = "invalid_timestamp"
    MISSING_TIMEZONE = "missing_timezone"
    UNSUPPORTED_VERSION = "unsupported_version"
    ID_CONFLICT = "id_conflict"


_KIND_BY_CODE: dict[ErrorCode, ErrorKind] = {
    ErrorCode.INVALID_JSON: ErrorKind.FORMAT,
    ErrorCode.NOT_AN_OBJECT: ErrorKind.FORMAT,
    ErrorCode.MISSING_FIELD: ErrorKind.SCHEMA,
    ErrorCode.UNKNOWN_FIELD: ErrorKind.SCHEMA,
    ErrorCode.INVALID_TYPE: ErrorKind.SCHEMA,
    ErrorCode.EMPTY_VALUE: ErrorKind.SCHEMA,
    ErrorCode.INVALID_TIMESTAMP: ErrorKind.SCHEMA,
    ErrorCode.MISSING_TIMEZONE: ErrorKind.SCHEMA,
    ErrorCode.UNSUPPORTED_VERSION: ErrorKind.SCHEMA,
    ErrorCode.ID_CONFLICT: ErrorKind.CONFLICT,
}


@dataclass(frozen=True)
class Issue:
    """Одна объяснимая проблема: что (code), где (field), почему (message)."""

    code: ErrorCode
    field: str
    message: str

    @property
    def kind(self) -> ErrorKind:
        return _KIND_BY_CODE[self.code]

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind.value,
            "code": self.code.value,
            "field": self.field,
            "message": self.message,
        }


class SchoolLabError(Exception):
    """Базовое исключение пакета: CLI ловит только его, а не голый Exception."""


class SubmissionError(SchoolLabError):
    """Входные данные отвергнуты; ``issues`` содержит все найденные проблемы."""

    def __init__(self, issues: Sequence[Issue]) -> None:
        self.issues: tuple[Issue, ...] = tuple(issues)
        super().__init__("; ".join(f"{i.field}: {i.message}" for i in self.issues))


class FormatError(SubmissionError):
    """Ошибка формата: строка не является JSON-объектом."""


class SchemaError(SubmissionError):
    """Нарушение схемы: JSON-объект есть, но поля неверны."""


class ConfigError(SchoolLabError):
    """Некорректная конфигурация (проверяется до первого запроса)."""


class IncompatibleSchemaError(ConfigError):
    """Версия схемы признаков не поддерживается или не совпадает."""


class ModelUnavailableError(SchoolLabError):
    """Адаптер не смог обратиться к модели."""


class InputTooLongError(SchoolLabError):
    """Вход превышает бюджет модели."""


class QueueFullError(SchoolLabError):
    """Все места исполнения и ожидания заняты."""


class IdempotencyConflictError(SchoolLabError):
    """Ключ запуска уже использован для другого запроса."""


class StateError(SchoolLabError):
    """Сохранённое состояние не допускает переход или запуск исполнителя."""


class UnknownAnalyzerError(SchoolLabError):
    def __init__(self, analyzer_id: str) -> None:
        self.analyzer_id = analyzer_id
        super().__init__(f"анализатор «{analyzer_id}» не зарегистрирован")


class AssignmentNotFoundError(SchoolLabError):
    def __init__(self, assignment_id: str) -> None:
        self.assignment_id = assignment_id
        super().__init__(f"задание «{assignment_id}» не найдено")


class AnalyzerError(SchoolLabError):
    """Анализатор упал; исходная причина доступна через ``__cause__``."""

    def __init__(self, analyzer_id: str, submission_id: str, cause: BaseException) -> None:
        self.analyzer_id = analyzer_id
        self.submission_id = submission_id
        super().__init__(
            f"анализатор «{analyzer_id}» завершился ошибкой на «{submission_id}»: "
            f"{type(cause).__name__}: {cause}"
        )


class InvalidReportError(SchoolLabError):
    """Анализатор вернул отчёт, нарушающий контракт AnalysisReport."""

    def __init__(self, analyzer_id: str, problems: Sequence[str]) -> None:
        self.analyzer_id = analyzer_id
        self.problems: tuple[str, ...] = tuple(problems)
        super().__init__(f"отчёт анализатора «{analyzer_id}» нарушает контракт: " + "; ".join(self.problems))
