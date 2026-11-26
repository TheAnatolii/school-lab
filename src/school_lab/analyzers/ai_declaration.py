from __future__ import annotations

from collections.abc import Mapping

from ..contracts import AnalysisContext, AnalysisReport, Analyzer, Finding, make_report
from ..models import Submission
from .common import ensure_empty_config


class AIDeclarationAnalyzer:
    analyzer_id = "ai-declaration"
    analyzer_version = "1.0.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        declaration = submission.ai_declaration
        incomplete = declaration.used and any(
            not isinstance(value, str) or not value.strip() for value in (declaration.tool, declaration.purpose)
        )
        if incomplete:
            explanation = "При used=true обязательны непустые tool и purpose; декларация неполная."
        elif declaration.used:
            explanation = f"Использование ИИ заявлено: {declaration.tool}; цель: {declaration.purpose}."
        else:
            explanation = "Использование ИИ не заявлено. Авторство автоматически не определялось."
        finding = Finding("rubric_feedback", None, (), explanation)
        return make_report(submission, context, self.analyzer_id, self.analyzer_version, (finding,),
                           review_required=bool(incomplete or (declaration.used and not declaration.verified_by_student)))


def create_ai_declaration_analyzer(config: Mapping[str, object] | None = None) -> Analyzer:
    ensure_empty_config(AIDeclarationAnalyzer.analyzer_id, config)
    return AIDeclarationAnalyzer()
