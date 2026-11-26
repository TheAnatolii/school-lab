from __future__ import annotations

from collections.abc import Mapping

from ..contracts import AnalysisContext, AnalysisReport, Analyzer, Evidence, Finding, make_report
from ..models import Submission
from ..textutil import split_lines
from .common import ensure_empty_config


class MissingExplanationAnalyzer:
    analyzer_id = "missing-explanation"
    analyzer_version = "1.0.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        missing = not submission.text.strip() and bool(submission.code.strip())
        evidence = (Evidence(submission.submission_id, "code", 1, len(split_lines(submission.code))),) if missing else ()
        explanation = "Код сдан без текстового объяснения." if missing else "Текстовое объяснение не отсутствует при наличии кода."
        return make_report(submission, context, self.analyzer_id, self.analyzer_version,
                           (Finding("rubric_feedback", None, evidence, explanation),), review_required=missing)


def create_missing_explanation_analyzer(config: Mapping[str, object] | None = None) -> Analyzer:
    ensure_empty_config(MissingExplanationAnalyzer.analyzer_id, config)
    return MissingExplanationAnalyzer()
