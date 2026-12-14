"""Строгий контракт Submission v1 из лекции; вход и исходники не меняются."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from .errors import ErrorCode, FormatError, Issue, SchemaError
from .models import AIDeclaration, Submission

REQUIRED_FIELDS = frozenset({
    "schema_version", "submission_id", "student_id", "assignment_id", "submitted_at",
    "text", "code", "template_id", "ai_declaration",
})
AI_FIELDS = frozenset({"used", "tool", "purpose", "verified_by_student"})
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_OFFSET = re.compile(r"[+-]\d{2}:?(\d{2})(?::?(\d{2}))?(?:[.,]\d+)?$")


def decode_json(line: str) -> object:
    if not line.isascii() and _SURROGATE.search(line):
        raise FormatError([Issue(ErrorCode.INVALID_JSON, "$", "строка JSON должна кодироваться в UTF-8")])

    def pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if _SURROGATE.search(key):
                raise FormatError([Issue(ErrorCode.INVALID_JSON, "$", "ключ JSON должен кодироваться в UTF-8")])
            if key in result:
                raise FormatError([Issue(ErrorCode.INVALID_JSON, key, "повтор ключа JSON")])
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise FormatError([Issue(ErrorCode.INVALID_JSON, "$", f"недопустимое значение JSON: {value}")])

    try:
        return json.loads(line, object_pairs_hook=pairs_hook, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise FormatError([Issue(ErrorCode.INVALID_JSON, "$", f"ошибка JSON: {exc.msg}, столбец {exc.colno}")]) from exc
    except (RecursionError, ValueError) as exc:
        raise FormatError([Issue(ErrorCode.INVALID_JSON, "$", "слишком глубокая вложенность или длинное число")]) from exc


def parse_submission_line(line: str) -> Submission:
    return parse_submission(decode_json(line))


def _fields(data: Mapping[str, Any], expected: frozenset[str], issues: list[Issue], prefix: str = "") -> None:
    for name in sorted(expected - data.keys()):
        issues.append(Issue(ErrorCode.MISSING_FIELD, prefix + name, "обязательное поле отсутствует"))
    for name in sorted(data.keys() - expected, key=str):
        issues.append(Issue(ErrorCode.UNKNOWN_FIELD, prefix + str(name), "неизвестное поле"))


def _string(value: object, name: str, issues: list[Issue], *, empty: bool = False, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str):
        issues.append(Issue(ErrorCode.INVALID_TYPE, name, "ожидается строка"))
        return None
    if not value.isascii() and _SURROGATE.search(value):
        issues.append(Issue(ErrorCode.INVALID_TYPE, name, "строка должна кодироваться в UTF-8"))
        return None
    if not empty and not value.strip():
        issues.append(Issue(ErrorCode.EMPTY_VALUE, name, "ожидается непустая строка"))
    return value


def parse_submission(data: object) -> Submission:
    if not isinstance(data, Mapping):
        raise FormatError([Issue(ErrorCode.NOT_AN_OBJECT, "$", "ожидается JSON-объект")])
    issues: list[Issue] = []
    _fields(data, REQUIRED_FIELDS, issues)
    version = data.get("schema_version")
    if "schema_version" in data:
        if type(version) is not int:
            issues.append(Issue(ErrorCode.INVALID_TYPE, "schema_version", "ожидается int, bool не допускается"))
        elif version != 1:
            issues.append(Issue(ErrorCode.UNSUPPORTED_VERSION, "schema_version", "поддерживается версия 1"))
    values: dict[str, Any] = {"schema_version": version}
    for name in ("submission_id", "student_id", "assignment_id", "submitted_at", "text", "code", "template_id"):
        if name in data:
            values[name] = _string(data[name], name, issues, empty=name in {"text", "code"}, nullable=name == "template_id")
    text, code = values.get("text"), values.get("code")
    if isinstance(text, str) and isinstance(code, str) and not text.strip() and not code.strip():
        issues.append(Issue(ErrorCode.EMPTY_VALUE, "text/code", "текст или код должны быть непустыми"))
    timestamp = values.get("submitted_at")
    if isinstance(timestamp, str) and timestamp.strip():
        try:
            parsed = datetime.fromisoformat(timestamp)
        except ValueError:
            issues.append(Issue(ErrorCode.INVALID_TIMESTAMP, "submitted_at", "ожидается дата и время ISO 8601"))
        else:
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                issues.append(Issue(ErrorCode.MISSING_TIMEZONE, "submitted_at", "часовой пояс обязателен"))
            elif (offset := _OFFSET.search(timestamp)) and any(int(part) >= 60 for part in offset.groups("0")):
                # fromisoformat автоматически переносит 60 минут в следующий час.
                issues.append(Issue(ErrorCode.INVALID_TIMESTAMP, "submitted_at", "неверное смещение часового пояса"))
    if "ai_declaration" in data:
        raw = data["ai_declaration"]
        if not isinstance(raw, Mapping):
            issues.append(Issue(ErrorCode.INVALID_TYPE, "ai_declaration", "ожидается объект"))
        else:
            before = len(issues)
            _fields(raw, AI_FIELDS, issues, "ai_declaration.")
            for name in ("used", "verified_by_student"):
                if name in raw and type(raw[name]) is not bool:
                    issues.append(Issue(ErrorCode.INVALID_TYPE, f"ai_declaration.{name}", "ожидается bool"))
            for name in ("tool", "purpose"):
                if name in raw:
                    _string(raw[name], f"ai_declaration.{name}", issues, nullable=True)
                    if raw.get("used") is True and raw[name] is None:
                        issues.append(Issue(ErrorCode.EMPTY_VALUE, f"ai_declaration.{name}", "обязательно при used=true"))
            if len(issues) == before:
                values["ai_declaration"] = AIDeclaration(**raw)
    if issues:
        raise SchemaError(issues)
    return Submission(**values)
