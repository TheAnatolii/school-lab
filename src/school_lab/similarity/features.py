"""Ленивый read → validate → tokenize. Сохраняются координаты исходника, не код."""

from __future__ import annotations

import ast
import io
import token
import tokenize
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ..assignments import AssignmentProvider
from ..contracts import Evidence
from ..errors import AssignmentNotFoundError, ConfigError, SubmissionError
from ..hashing import hash_config
from ..models import Assignment, Submission
from ..parsing import parse_submission
from ..sources import SubmissionSource

LEGACY_FEATURE_VERSION = "code-tokens-v1"
FEATURE_VERSION = "code-tokens-v2"


@dataclass(frozen=True)
class FeatureConfig:
    ngram_size: int = 3
    exclude_template: bool = True
    version: str = FEATURE_VERSION

    def __post_init__(self) -> None:
        if type(self.ngram_size) is not int or self.ngram_size != 3:
            raise ConfigError("поддерживаются токеновые 3-граммы")
        if type(self.exclude_template) is not bool:
            raise ConfigError("exclude_template должен быть bool")
        if self.version not in (FEATURE_VERSION, LEGACY_FEATURE_VERSION):
            raise ConfigError(f"неподдерживаемая версия признаков: {self.version!r}")

    def fingerprint(self, assignment: Assignment) -> str:
        return hash_config({"feature_version": self.version, "ngram_size": self.ngram_size,
                            "exclude_template": self.exclude_template,
                            "assignment_id": assignment.assignment_id,
                            "allowed_template": assignment.allowed_template})


@dataclass(frozen=True)
class CodeFeatures:
    submission_id: str
    student_id: str
    assignment_id: str
    submission_hash: str
    config_hash: str
    tokens: tuple[str, ...]
    # Одна исходная позиция на уникальную 3-грамму, достаточно для основания совпадения.
    shingles: dict[tuple[str, ...], tuple[int, int]]
    token_lines: tuple[tuple[int, int], ...]
    template_evidence: tuple[Evidence, ...]
    warnings: tuple[str, ...]


def _template_lines(submission_id: str, lines: list[str], template: tuple[str, ...]) -> tuple[Evidence, ...]:
    if not template or not any(line.strip() for line in template):
        return ()
    return tuple(Evidence(submission_id, "code", i + 1, i + len(template))
                 for i in range(len(lines) - len(template) + 1)
                 if tuple(lines[i:i + len(template)]) == template)


def extract_features(sub: Submission, assignment: Assignment,
                     config: FeatureConfig = FeatureConfig()) -> CodeFeatures:
    if sub.assignment_id != assignment.assignment_id:
        raise ConfigError("признаки: контекст другого задания")
    # Старые эксперименты воспроизводятся с той же токенизацией, что и при обучении.
    code = sub.code
    if config.version == LEGACY_FEATURE_VERSION:
        lines = code.splitlines()
    else:
        code = code.replace("\r\n", "\n").replace("\r", "\n")
        lines = code.removesuffix("\n").split("\n")
    template_evidence = _template_lines(sub.submission_id, lines, assignment.allowed_template)
    excluded = {i for ev in template_evidence for i in range(ev.start_line, ev.end_line + 1)}
    values: list[str] = []
    positions: list[tuple[int, int]] = []
    warnings: list[str] = []
    # ast.parse только диагностирует SyntaxError, ничего не исполняет.
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        warnings.append(f"SyntaxError: {exc}; используется token baseline при успешной токенизации")
    ignored = {tokenize.COMMENT, tokenize.NL, token.NEWLINE, token.INDENT,
               token.DEDENT, token.ENDMARKER, tokenize.ENCODING}
    try:
        for item in tokenize.generate_tokens(io.StringIO(code).readline):
            if item.type == token.ERRORTOKEN and not item.string.isspace():
                raise tokenize.TokenError(f"некорректный токен {item.string!r}", item.start)
            if item.type in ignored or item.type == token.ERRORTOKEN:
                continue
            if config.exclude_template and any(i in excluded for i in range(item.start[0], item.end[0] + 1)):
                continue
            values.append(f"{token.tok_name[item.type]}:{item.string}")
            positions.append((item.start[0], item.end[0]))
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        warnings.append(f"tokenize: {exc}; недостаточно данных")
        values.clear()
        positions.clear()
    shingles: dict[tuple[str, ...], tuple[int, int]] = {}
    for i in range(len(values) - config.ngram_size + 1):
        # Не склеиваем через удалённый блок шаблона.
        start, end = positions[i][0], positions[i + config.ngram_size - 1][1]
        if config.exclude_template and any(line in excluded for line in range(start, end + 1)):
            continue
        shingles.setdefault(tuple(values[i:i + config.ngram_size]), (start, end))
    return CodeFeatures(sub.submission_id, sub.student_id, sub.assignment_id, sub.content_hash,
                        config.fingerprint(assignment), tuple(values), shingles, tuple(positions),
                        template_evidence, tuple(warnings))


def stream_features(source: SubmissionSource, assignments: AssignmentProvider,
                    config: FeatureConfig = FeatureConfig(), *,
                    on_error: Callable[[int, str], None] | None = None) -> Iterator[CodeFeatures]:
    """Одна запись за раз; ошибки записей можно собрать, ошибки источника не скрываются."""
    with source.open() as records:
        for record in records:
            try:
                if record.error is not None:
                    raise record.error
                sub = parse_submission(record.raw)
                assignment = assignments.get(sub.assignment_id)
                if assignment is None:
                    raise AssignmentNotFoundError(sub.assignment_id)
                features = extract_features(sub, assignment, config)
            except (SubmissionError, AssignmentNotFoundError) as exc:
                if on_error is None:
                    raise
                on_error(record.line_no, str(exc))
                continue
            yield features
