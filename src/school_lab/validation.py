"""Проверка недоверенного результата плагина на границе сервиса."""

from __future__ import annotations

import math
import re
from datetime import datetime

from .contracts import AnalysisContext, AnalysisReport, Evidence, Finding
from .errors import InvalidReportError
from .models import Submission
from .textutil import split_lines


def report_problems(report: object, submission: Submission, context: AnalysisContext,
                    expected_analyzer_id: str | None = None,
                    expected_analyzer_version: str | None = None) -> list[str]:
    if not isinstance(report, AnalysisReport):
        return ["ожидается AnalysisReport"]
    problems: list[str] = []
    for name in ("report_id", "analyzer_id", "analyzer_version"):
        value = getattr(report, name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name}: нужна непустая строка")
    if report.submission_id != submission.submission_id or report.submission_hash != submission.content_hash:
        problems.append("отчёт ссылается на другую версию сдачи")
    if report.config_hash != context.config_hash:
        problems.append("config_hash не соответствует конфигурации")
    for name in ("submission_hash", "config_hash"):
        value = getattr(report, name)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            problems.append(f"{name}: ожидается SHA-256")
    if expected_analyzer_id is not None and report.analyzer_id != expected_analyzer_id:
        problems.append("analyzer_id не соответствует вызванному анализатору")
    if expected_analyzer_version is not None and report.analyzer_version != expected_analyzer_version:
        problems.append("analyzer_version не соответствует вызванному анализатору")
    if type(report.review_required) is not bool:
        problems.append("review_required должен быть bool")
    try:
        created = datetime.fromisoformat(report.created_at)
        if created.tzinfo is None or created.utcoffset() is None:
            problems.append("часовой пояс created_at обязателен")
    except (ValueError, TypeError):
        problems.append("created_at: ожидается дата и время ISO 8601")
    if not isinstance(report.findings, tuple) or not report.findings:
        return problems + ["findings: ожидается непустой tuple"]
    lengths = {name: len(split_lines(getattr(submission, name))) for name in ("text", "code")}
    for finding in report.findings:
        if not isinstance(finding, Finding):
            problems.append("ожидается Finding")
            continue
        if finding.kind not in ("similarity", "rubric_feedback", "processing_error"):
            problems.append("неизвестный kind")
        score = finding.score
        if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1 or not math.isfinite(score)):
            problems.append("score: ожидается конечное число 0–1 или None, bool не допускается")
        if not isinstance(finding.explanation, str) or not finding.explanation.strip():
            problems.append("объяснение наблюдения обязательно")
        if not isinstance(finding.evidence, tuple):
            problems.append("evidence: ожидается tuple")
            continue
        for ev in finding.evidence:
            if not isinstance(ev, Evidence):
                problems.append("ожидается Evidence")
            elif ev.submission_id != submission.submission_id or ev.field not in ("text", "code"):
                problems.append("evidence: неизвестная сдача или поле")
            elif type(ev.start_line) is not int or type(ev.end_line) is not int:
                problems.append("evidence: номер строки должен быть int")
            elif not 1 <= ev.start_line <= ev.end_line <= lengths[ev.field]:
                problems.append("evidence: строки вне диапазона исходника")
    return problems


def validate_report(report: object, submission: Submission, context: AnalysisContext,
                    expected_analyzer_id: str | None = None,
                    expected_analyzer_version: str | None = None) -> None:
    problems = report_problems(report, submission, context, expected_analyzer_id, expected_analyzer_version)
    if problems:
        raise InvalidReportError(expected_analyzer_id or "?", problems)
