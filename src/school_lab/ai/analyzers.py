"""Детерминированный baseline и model-stub с общим контрактом результата."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace

from ..contracts import AnalysisContext, AnalysisReport, Analyzer, Criterion, Evidence, Finding, make_report
from ..errors import ConfigError, IncompatibleSchemaError, InputTooLongError
from ..hashing import canonical_json
from ..models import Submission
from ..textutil import count_nonempty, split_lines
from .config import AIConfig, SUPPORTED_FEATURE_SCHEMAS
from .interfaces import AnalysisOutcome, Evaluator, FeedbackBuilder, InputPreparer, ModelAdapter, PreparedInput
from .model import LocalModelStub, parse_feedback
from .provider import MAX_INPUT_BYTES, PROVIDER_ID, ChatProvider, evaluate_citations


class DefaultInputPreparer:
    def __init__(self, schema_version: str) -> None:
        if schema_version not in SUPPORTED_FEATURE_SCHEMAS:
            raise IncompatibleSchemaError(f"схема признаков {schema_version!r} не поддерживается")
        self._schema_version = schema_version

    def prepare(self, submission: Submission, context: AnalysisContext) -> PreparedInput:
        if submission.assignment_id != context.assignment.assignment_id:
            raise ConfigError("контекст относится к другому заданию")
        if context.feature_schema_version != self._schema_version:
            raise IncompatibleSchemaError("схема подготовки не совпадает с контекстом")
        return PreparedInput(
            submission_id=submission.submission_id, assignment_id=submission.assignment_id,
            text_lines=tuple(split_lines(submission.text)), code_lines=tuple(split_lines(submission.code)),
            requirements=context.assignment.requirements, schema_version=self._schema_version,
            nonempty_counts=(count_nonempty(submission.text), count_nonempty(submission.code))
            if self._schema_version == "features-v2" else (),
        )


class RuleBasedEvaluator:
    """Наблюдение ключевых слов, без утверждения о корректности алгоритма."""

    def evaluate(self, prepared: PreparedInput) -> AnalysisOutcome:
        satisfied: list[str] = []
        unmet: list[str] = []
        manual: list[str] = []
        evidence: list[Evidence] = []
        for req in prepared.requirements:
            if not req.keywords:
                manual.append(req.id)
                continue
            hit = self._find(prepared, req.keywords)
            if hit is None:
                unmet.append(req.id)
            else:
                satisfied.append(req.id)
                evidence.append(Evidence(prepared.submission_id, hit[0], hit[1], hit[1]))
        checked = len(satisfied) + len(unmet)
        return AnalysisOutcome(len(satisfied) / checked if checked else None,
                               tuple(satisfied), tuple(unmet), tuple(manual), tuple(evidence), prepared.schema_version)

    @staticmethod
    def _find(prepared: PreparedInput, keywords: tuple[str, ...]) -> tuple[str, int] | None:
        lowered = [k.lower() for k in keywords]
        for name, lines in (("text", prepared.text_lines), ("code", prepared.code_lines)):
            for number, line in enumerate(lines, 1):
                if any(k in line.lower() for k in lowered):
                    return name, number
        return None


def _payload(prepared: PreparedInput) -> dict:
    data = asdict(prepared)
    if len(canonical_json(data).encode()) > MAX_INPUT_BYTES:
        raise InputTooLongError("слишком длинный вход модели")
    return data


class CitationEvaluator:
    def __init__(self, model: ModelAdapter) -> None:
        self._model = model

    def evaluate(self, prepared: PreparedInput) -> AnalysisOutcome:
        return evaluate_citations(self._model.generate(_payload(prepared)), prepared)


class StubModelEvaluator:
    def __init__(self, model: ModelAdapter | None = None, reported_schema_version: str | None = None) -> None:
        self._model = model if model is not None else LocalModelStub()
        self._reported = reported_schema_version

    def evaluate(self, prepared: PreparedInput) -> AnalysisOutcome:
        feedback = parse_feedback(self._model.generate(_payload(prepared)))
        outcome = RuleBasedEvaluator().evaluate(prepared)
        return replace(outcome, schema_version=self._reported or outcome.schema_version,
                       model_explanation=feedback.explanation,
                       review_required=feedback.review_required or bool(outcome.unmet or outcome.manual))


class TemplateFeedbackBuilder:
    def build(self, prepared: PreparedInput, outcome: AnalysisOutcome) -> str:
        def render(ids: tuple[str, ...]) -> str:
            return ", ".join(ids) or "—"
        result = (f"Ключевые слова найдены: {render(outcome.satisfied)}. "
                  f"Не найдены: {render(outcome.unmet)}. Ручная проверка: {render(outcome.manual)}. "
                  "Доля совпадений не является оценкой решения. Поиск строки не доказывает корректность алгоритма.")
        return result + (" " + outcome.model_explanation if outcome.model_explanation else "")


class RequirementsAnalyzer:
    analyzer_version = "1.1.0"

    def __init__(self, analyzer_id: str, config: AIConfig, preparer: InputPreparer,
                 evaluator: Evaluator, feedback: FeedbackBuilder) -> None:
        self.analyzer_id = analyzer_id
        self.config = config
        self._preparer = preparer
        self._evaluator = evaluator
        self._feedback = feedback

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        if (context.mode != self.config.mode.value or context.config_version != self.config.config_version
                or (context.mode == "ml" and context.feature_schema_version != self.config.feature_schema_version)
                or (context.mode == "llm" and context.prompt_template_version != self.config.prompt_template_version)):
            raise ConfigError("конфигурация анализатора не совпадает с контекстом")
        if (self.analyzer_id in (MODEL_STUB_ID, PROVIDER_ID)
                and len(submission.text) + len(submission.code) > MAX_INPUT_BYTES):
            raise InputTooLongError("слишком длинный вход модели")
        prepared = self._preparer.prepare(submission, context)
        outcome = self._evaluator.evaluate(prepared)
        if outcome.schema_version != prepared.schema_version:
            raise IncompatibleSchemaError(f"результат получен по схеме {outcome.schema_version!r}, ожидалась {prepared.schema_version!r}")
        indices = {rid: i for i, rid in enumerate(outcome.satisfied)}
        status = "citation_found" if self.analyzer_id == PROVIDER_ID else "keyword_found"
        criteria = tuple(Criterion(req.id, status if req.id in indices else "insufficient_evidence",
                                   indices.get(req.id)) for req in prepared.requirements)
        finding = Finding("rubric_feedback", outcome.score, outcome.evidence,
                          self._feedback.build(prepared, outcome), criteria)
        return make_report(submission, context, self.analyzer_id, self.analyzer_version, (finding,),
                           review_required=outcome.review_required)


BASELINE_ID = "requirements-baseline"
MODEL_STUB_ID = "model-stub"


class CitationFeedback:
    def build(self, prepared: PreparedInput, outcome: AnalysisOutcome) -> str:
        return (f"Критериев с цитатами: {len(outcome.evidence)} из {len(prepared.requirements)}. "
                "Ссылки сверены с исходником. Смысловую связь проверяет преподаватель.")


def create_provider_analyzer(config: Mapping[str, object], model: ChatProvider) -> Analyzer:
    cfg = AIConfig.from_mapping(config)
    return RequirementsAnalyzer(PROVIDER_ID, cfg, DefaultInputPreparer(cfg.feature_schema_version),
                                CitationEvaluator(model), CitationFeedback())


def create_baseline_analyzer(config: Mapping[str, object] | None = None) -> Analyzer:
    cfg = AIConfig.from_mapping(config)
    return RequirementsAnalyzer(BASELINE_ID, cfg, DefaultInputPreparer(cfg.feature_schema_version),
                                RuleBasedEvaluator(), TemplateFeedbackBuilder())


def create_model_stub_analyzer(
    config: Mapping[str, object] | None = None, *, model: ModelAdapter | None = None,
) -> Analyzer:
    cfg = AIConfig.from_mapping(config)
    return RequirementsAnalyzer(MODEL_STUB_ID, cfg, DefaultInputPreparer(cfg.feature_schema_version),
                                StubModelEvaluator(model), TemplateFeedbackBuilder())
