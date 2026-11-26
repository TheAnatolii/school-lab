"""Явный реестр фабрик анализаторов. Глобального изменяемого состояния нет:
каждый вызов ``default_registry()`` возвращает НОВЫЙ реестр."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from .ai.analyzers import BASELINE_ID, MODEL_STUB_ID, create_baseline_analyzer, create_model_stub_analyzer
from .analyzers import create_length_analyzer, create_template_analyzer
from .contracts import Analyzer
from .errors import ConfigError, UnknownAnalyzerError

AnalyzerFactory = Callable[[Mapping[str, object] | None], Analyzer]


class AnalyzerRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, AnalyzerFactory] = {}

    def register(self, analyzer_id: str, factory: AnalyzerFactory, *, replace: bool = False) -> None:
        if not isinstance(analyzer_id, str) or not analyzer_id.strip():
            raise ValueError("analyzer_id не может быть пустым")
        if analyzer_id in self._factories and not replace:
            raise ValueError(f"анализатор {analyzer_id!r} уже зарегистрирован")
        if not callable(factory):
            raise ConfigError("фабрика должна быть вызываемой")
        self._factories[analyzer_id] = factory

    def create(self, analyzer_id: str, config: Mapping[str, object] | None = None) -> Analyzer:
        try:
            factory = self._factories[analyzer_id]
        except KeyError:
            raise UnknownAnalyzerError(analyzer_id) from None
        analyzer = factory(config)
        if (getattr(analyzer, "analyzer_id", None) != analyzer_id
                or not isinstance(getattr(analyzer, "analyzer_version", None), str)
                or not analyzer.analyzer_version.strip()
                or not callable(getattr(analyzer, "analyze", None))):
            raise ConfigError("фабрика вернула несовместимый анализатор; имя регистрации должно совпадать с analyzer_id")
        return analyzer

    def ids(self) -> list[str]:
        return sorted(self._factories)


def default_registry() -> AnalyzerRegistry:
    registry = AnalyzerRegistry()
    registry.register("length", create_length_analyzer)
    registry.register("template", create_template_analyzer)
    registry.register(BASELINE_ID, create_baseline_analyzer)
    registry.register(MODEL_STUB_ID, create_model_stub_analyzer)
    return registry
