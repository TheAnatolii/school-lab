"""Центральный сервис анализа.

Он НЕ знает конкретных классов анализаторов: берёт их из реестра по идентификатору,
собирает контекст, вызывает ``analyze`` и проверяет отчёт на соответствие контракту.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from .assignments import AssignmentProvider
from .ai.config import AIConfig
from .contracts import AnalysisContext, AnalysisProvenance, AnalysisReport, Analyzer
from .errors import AnalyzerError, AssignmentNotFoundError, SchoolLabError, UnknownAnalyzerError
from .models import Submission
from .registry import AnalyzerRegistry
from .validation import validate_report


@dataclass(frozen=True)
class AnalysisFailure:
    submission_id: str
    analyzer_id: str
    message: str


@dataclass
class BatchResult:
    reports: list[AnalysisReport] = field(default_factory=list)
    failures: list[AnalysisFailure] = field(default_factory=list)


@dataclass(frozen=True)
class PreparedAnalysis:
    submission: Submission
    context: AnalysisContext
    analyzer: Analyzer

    def run(self) -> AnalysisReport:
        analyzer_id = self.analyzer.analyzer_id
        try:
            report = self.analyzer.analyze(self.submission, self.context)
        except Exception as exc:
            raise AnalyzerError(analyzer_id, self.submission.submission_id, exc) from exc
        validate_report(report, self.submission, self.context, analyzer_id, self.analyzer.analyzer_version)
        return report


class AnalysisService:
    def __init__(
        self,
        registry: AnalyzerRegistry,
        assignments: AssignmentProvider,
        analyzer_ids: Sequence[str],
        configs: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        """Анализаторы создаются сразу: некорректная конфигурация падает до первого запроса."""
        self._assignments = assignments
        configs = configs or {}
        self._analyzers: dict[str, Analyzer] = {
            analyzer_id: registry.create(analyzer_id, configs.get(analyzer_id)) for analyzer_id in analyzer_ids
        }
        self._configs = {analyzer_id: AIConfig.from_mapping(configs.get(analyzer_id)) for analyzer_id in analyzer_ids}

    def analyze(self, analyzer_id: str, submission: Submission) -> AnalysisReport:
        return self.prepare(analyzer_id, submission).run()

    def prepare(
        self, analyzer_id: str, submission: Submission, provenance: AnalysisProvenance | None = None,
    ) -> PreparedAnalysis:
        analyzer = self._analyzers.get(analyzer_id)
        if analyzer is None:
            raise UnknownAnalyzerError(analyzer_id)
        assignment = self._assignments.get(submission.assignment_id)
        if assignment is None:
            raise AssignmentNotFoundError(submission.assignment_id)
        config = self._configs[analyzer_id]
        context = AnalysisContext(assignment=assignment, mode=config.mode.value,
                                  config_version=config.config_version,
                                  feature_schema_version=config.feature_schema_version,
                                  prompt_template_version=config.prompt_template_version,
                                  execution=replace(provenance, analyzer_version=analyzer.analyzer_version)
                                  if provenance is not None else None)
        return PreparedAnalysis(submission, context, analyzer)

    def analyze_many(self, submissions: Iterable[Submission], analyzer_ids: Sequence[str]) -> BatchResult:
        """Сбой одной пары (сдача, анализатор) не останавливает остальные."""
        result = BatchResult()
        for submission in submissions:
            for analyzer_id in analyzer_ids:
                try:
                    result.reports.append(self.analyze(analyzer_id, submission))
                except SchoolLabError as exc:
                    result.failures.append(AnalysisFailure(submission.submission_id, analyzer_id, str(exc)))
        return result
