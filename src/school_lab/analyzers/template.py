from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..contracts import AnalysisContext, AnalysisReport, Analyzer, Evidence, Finding, make_report
from ..errors import ConfigError
from ..models import Submission
from ..textutil import split_lines
from .common import ensure_empty_config


def template_ranges(source_code: str, template: str | Sequence[str]) -> tuple[tuple[int, int], ...]:
    lines = split_lines(template) if isinstance(template, str) else list(template)
    if not any(line.strip() for line in lines):
        return ()
    source = split_lines(source_code)
    width = len(lines)
    return tuple((i + 1, i + width) for i in range(len(source) - width + 1)
                 if source[i:i + width] == lines)


class TemplateAnalyzer:
    analyzer_id = "template"
    analyzer_version = "1.0.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        if submission.assignment_id != context.assignment.assignment_id:
            raise ConfigError("контекст относится к другому заданию")
        ranges = template_ranges(submission.code, context.assignment.allowed_template)
        evidence = tuple(Evidence(submission.submission_id, "code", a, b) for a, b in ranges)
        matched = {i for a, b in ranges for i in range(a, b + 1)}
        lines = split_lines(submission.code)
        total = sum(bool(line.strip()) for line in lines)
        count = sum(bool(lines[i - 1].strip()) for i in matched)
        # PDF просит численное similarity; лекция задаёт блочный поиск и Finding.
        finding = Finding("similarity", count / total if total else 0.0, evidence,
                          f"Разрешённых блоков шаблона: {len(ranges)}; непустых строк: {count}/{total}. "
                          "Это допустимое совпадение с разрешённым шаблоном. "
                          "Нечёткое сходство и плагиат не определялись.")
        return make_report(submission, context, self.analyzer_id, self.analyzer_version, (finding,))


def create_template_analyzer(config: Mapping[str, object] | None = None) -> Analyzer:
    ensure_empty_config(TemplateAnalyzer.analyzer_id, config)
    return TemplateAnalyzer()
