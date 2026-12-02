"""Индекс признаков и сервис пар. Полный перебор явно квадратичен; top-k линеен."""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import combinations

from ..contracts import Evidence
from ..errors import ConfigError
from ..hashing import hash_config
from .features import CodeFeatures
from .methods import TfidfMethod, jaccard


@dataclass(frozen=True)
class PairReport:
    left_id: str
    right_id: str
    left_hash: str
    right_hash: str
    assignment_id: str
    method: str
    score: float | None
    review_required: bool
    evidence: tuple[Evidence, ...]
    template_evidence: tuple[Evidence, ...]
    warnings: tuple[str, ...]
    config_hash: str
    explanation: str
    analyzer_version: str = "2.0.0"

    def to_dict(self):
        return asdict(self)


class SimilarityService:
    def __init__(self, records: Iterable[CodeFeatures], *, tfidf: TfidfMethod | None = None,
                 threshold: float = 0.5) -> None:
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ConfigError("порог сходства должен быть конечным числом 0–1")
        self.records: dict[str, CodeFeatures] = {}
        for item in records:
            old = self.records.get(item.submission_id)
            if old is not None:
                if old.submission_hash != item.submission_hash or old.config_hash != item.config_hash:
                    raise ConfigError(f"конфликт версии сдачи {item.submission_id}")
                continue
            self.records[item.submission_id] = item
        self.threshold = threshold
        self.tfidf = tfidf
        self._vectors = {}
        if tfidf is not None and self.records:
            matrix = tfidf.transform(self.records.values())
            self._vectors = {sid: matrix[i] for i, sid in enumerate(self.records)}

    @staticmethod
    def eligible(left: CodeFeatures, right: CodeFeatures) -> bool:
        return (left.submission_id != right.submission_id and left.student_id != right.student_id
                and left.assignment_id == right.assignment_id)

    def same_student_versions(self, submission_id: str) -> tuple[str, ...]:
        if submission_id not in self.records:
            raise ConfigError(f"нет сдачи {submission_id!r}")
        left = self.records[submission_id]
        return tuple(sorted(r.submission_id for r in self.records.values()
                            if r.submission_id != left.submission_id and r.student_id == left.student_id
                            and r.assignment_id == left.assignment_id))

    def compare(self, left_id: str, right_id: str, method: str = "token") -> PairReport:
        left, right = self.records[left_id], self.records[right_id]
        if not self.eligible(left, right):
            raise ConfigError("пара: нужны разные сдачи разных студентов одного задания")
        if left.config_hash != right.config_hash:
            raise ConfigError("пара использует несовместимые конфигурации признаков")
        if method == "token":
            score = jaccard(left, right)
            shared = sorted(left.shingles.keys() & right.shingles.keys())[:5]
            evidence = tuple(Evidence(r.submission_id, "code", *r.shingles[key])
                             for key in shared for r in (left, right))
        elif method == "tfidf":
            if self.tfidf is None:
                raise ConfigError("TF-IDF не обучен на наборе настройки")
            score = self.tfidf.cosine(self._vectors[left_id], self._vectors[right_id])
            # Только реально общие токены с ненулевым весом обученного словаря.
            shared = set(left.tokens) & set(right.tokens) & self.tfidf.vectorizer.vocabulary_.keys()
            evidence = tuple(Evidence(r.submission_id, "code", *r.token_lines[i])
                             for r in (left, right) for i in
                             [next(i for i, value in enumerate(r.tokens) if value in shared)]
                             ) if shared else ()
        else:
            raise ConfigError(f"неизвестный метод {method!r}")
        config_hash = hash_config({"features": left.config_hash, "method": method,
                                  "version": "2.0.0", "threshold": self.threshold,
                                  "tfidf_fit": {"ids": self.tfidf.fit_ids, "hashes": self.tfidf.fit_hashes,
                                                "configs": self.tfidf.fit_configs}
                                  if method == "tfidf" and self.tfidf else None})
        explanation = ("Недостаточно данных; требуется ручной разбор." if score is None else
                       "Токеновое сходство; найденные точные блоки шаблона указаны отдельно. "
                       "Сигнал review_required означает ручной разбор и не доказывает нарушение.")
        return PairReport(left_id, right_id, left.submission_hash, right.submission_hash,
                          left.assignment_id, method, score, score is None or score >= self.threshold,
                          evidence, left.template_evidence + right.template_evidence,
                          left.warnings + right.warnings, config_hash, explanation)

    def pairs(self, method: str = "token", assignment_id: str | None = None) -> Iterator[PairReport]:
        records = (r for r in self.records.values() if assignment_id is None or r.assignment_id == assignment_id)
        for left, right in combinations(records, 2):
            if self.eligible(left, right):
                yield self.compare(left.submission_id, right.submission_id, method)

    def top_k(self, submission_id: str, k: int = 5, method: str = "token") -> list[PairReport]:
        if type(k) is not int or k < 1:
            raise ConfigError("top-k должен быть положительным целым")
        if submission_id not in self.records:
            raise ConfigError(f"нет сдачи {submission_id!r}")
        left = self.records[submission_id]
        reports = (self.compare(submission_id, right.submission_id, method)
                   for right in self.records.values() if self.eligible(left, right))
        return heapq.nsmallest(k, reports, key=lambda r: (-(r.score if r.score is not None else -1), r.right_id))
