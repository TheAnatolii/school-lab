from __future__ import annotations

from collections.abc import Mapping

from ..contracts import AnalysisContext, AnalysisReport, Analyzer, Evidence, Finding, make_report
from ..models import Submission
from ..textutil import split_lines
from .common import ensure_empty_config


def nonempty_line_numbers(content: str) -> tuple[int, ...]:
    return tuple(i for i, line in enumerate(split_lines(content), 1) if line.strip())


class LengthAnalyzer:
    analyzer_id = "length"
    analyzer_version = "1.0.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        text = nonempty_line_numbers(submission.text)
        code = nonempty_line_numbers(submission.code)
        evidence = tuple(Evidence(submission.submission_id, name, i, i)
                         for name, numbers in (("text", text), ("code", code)) for i in numbers)
        finding = Finding("rubric_feedback", None, evidence,
                          f"Непустые строки: text={len(text)}, code={len(code)}. "
                          "Длина не оценивает корректность решения и не определяет авторство.")
        return make_report(submission, context, self.analyzer_id, self.analyzer_version, (finding,))


def create_length_analyzer(config: Mapping[str, object] | None = None) -> Analyzer:
    ensure_empty_config(LengthAnalyzer.analyzer_id, config)
    return LengthAnalyzer()
