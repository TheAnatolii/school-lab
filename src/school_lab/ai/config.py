"""Версионированная конфигурация ML/LLM без сетевых вызовов."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..errors import ConfigError, IncompatibleSchemaError
from ..hashing import hash_config

SUPPORTED_FEATURE_SCHEMAS = frozenset({"features-v1", "features-v2"})
DEFAULT_FEATURE_SCHEMA = "features-v1"
DEFAULT_PROMPT_TEMPLATE = "prompt-v1"


class AnalysisMode(str, Enum):
    ML = "ml"
    LLM = "llm"


@dataclass(frozen=True, slots=True)
class AIConfig:
    mode: AnalysisMode = AnalysisMode.ML
    feature_schema_version: str = DEFAULT_FEATURE_SCHEMA
    prompt_template_version: str = DEFAULT_PROMPT_TEMPLATE
    config_version: str = "1"

    def __post_init__(self) -> None:
        if not isinstance(self.mode, AnalysisMode):
            raise ConfigError("mode должен быть AnalysisMode")
        for name in ("feature_schema_version", "prompt_template_version", "config_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{name}: нужна непустая строка")
        if self.feature_schema_version not in SUPPORTED_FEATURE_SCHEMAS:
            raise IncompatibleSchemaError(f"версия схемы признаков {self.feature_schema_version!r} не поддерживается")

    def hash_payload(self) -> dict[str, str]:
        version = (
            {"prompt_template_version": self.prompt_template_version} if self.mode is AnalysisMode.LLM
            else {"feature_schema_version": self.feature_schema_version}
        )
        return {"mode": self.mode.value, "config_version": self.config_version, **version}

    @property
    def config_hash(self) -> str:
        return hash_config(self.hash_payload())

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> AIConfig:
        values = dict(data or {})
        unknown = set(values) - {"mode", "feature_schema_version", "prompt_template_version", "config_version"}
        if unknown:
            raise ConfigError(f"неизвестные параметры конфигурации: {sorted(unknown)}")
        if "mode" in values:
            try:
                values["mode"] = AnalysisMode(values["mode"])
            except (ValueError, TypeError) as exc:
                raise ConfigError(f"неизвестный режим {values['mode']!r}; допустимо: ml, llm") from exc
        return cls(**values)
