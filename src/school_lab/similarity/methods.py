"""Методы сравнения не знают о CLI, корпусе и разбиении эксперимента."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

from ..errors import ConfigError
from .features import CodeFeatures

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


def jaccard(left: CodeFeatures, right: CodeFeatures) -> float | None:
    a, b = left.shingles.keys(), right.shingles.keys()
    intersection = len(a & b)
    union = len(a) + len(b) - intersection
    return intersection / union if union else None


def _identity(tokens):
    return tokens


class TfidfMethod:
    """Одноразовый fit. Оценочные записи могут попасть только в transform."""

    version = "tfidf-tokens-v1"

    def __init__(self) -> None:
        self.vectorizer = None
        self.fit_ids: tuple[str, ...] = ()
        self.fit_hashes: tuple[str, ...] = ()
        self.fit_configs: tuple[str, ...] = ()
        self.assignment_configs: dict[str, str] = {}

    def fit(self, tuning: Iterable[CodeFeatures]) -> TfidfMethod:
        if self.vectorizer is not None:
            raise ConfigError("TF-IDF уже обучен; повторный fit запрещён")
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:
            raise ConfigError('установите ML-зависимости: pip install -e ".[ml]"') from exc
        records = list(tuning)
        if not any(r.tokens for r in records):
            raise ConfigError("TF-IDF: пустой словарь набора настройки")
        assignment_configs = {}
        for r in records:
            if r.assignment_id in assignment_configs and assignment_configs[r.assignment_id] != r.config_hash:
                raise ConfigError("TF-IDF: смешаны конфигурации одного задания")
            assignment_configs[r.assignment_id] = r.config_hash
        vectorizer = TfidfVectorizer(analyzer=_identity, lowercase=False, norm="l2")
        vectorizer.fit([r.tokens for r in records])
        self.vectorizer = vectorizer
        self.fit_ids = tuple(r.submission_id for r in records)
        self.fit_hashes = tuple(r.submission_hash for r in records)
        self.fit_configs = tuple(r.config_hash for r in records)
        self.assignment_configs = assignment_configs
        return self

    def transform(self, records: Iterable[CodeFeatures]) -> csr_matrix:
        if self.vectorizer is None:
            raise ConfigError("TF-IDF: сначала выполните fit на наборе настройки")
        records = list(records)
        for r in records:
            expected = self.assignment_configs.get(r.assignment_id)
            if expected is not None and r.config_hash != expected:
                raise ConfigError("TF-IDF: шаблон/схема изменены; обучите новую версию на tune")
        return self.vectorizer.transform([r.tokens for r in records])

    @staticmethod
    def cosine(left: csr_matrix, right: csr_matrix) -> float | None:
        if left.nnz == 0 or right.nnz == 0:
            return None
        value = min(1.0, max(0.0, float(left.multiply(right).sum())))
        return 1.0 if math.isclose(value, 1.0, abs_tol=1e-12) else value


PAIR_FEATURE_NAMES = ("token_jaccard", "tfidf_cosine", "token_length_ratio", "shared_template",
                      "token_missing", "tfidf_missing")


def pair_features(left: CodeFeatures, right: CodeFeatures, token_score: float | None,
                  tfidf_score: float | None) -> tuple[float, ...]:
    longest = max(len(left.tokens), len(right.tokens))
    return (token_score or 0.0, tfidf_score or 0.0,
            min(len(left.tokens), len(right.tokens)) / longest if longest else 0.0,
            float(bool(left.template_evidence and right.template_evidence)),
            float(token_score is None), float(tfidf_score is None))


def validate_probability(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ConfigError("модель вернула невалидную вероятность: требуется конечное число 0–1")
    return float(value)
