"""Взаимозаменяемые источники; контекст владеет временем доступа к записям."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO

from .errors import SubmissionError
from .parsing import decode_json


@dataclass(frozen=True, slots=True)
class SourceRecord:
    line_no: int
    raw: object = None
    error: SubmissionError | None = None


class SubmissionSource(Protocol):
    def open(self) -> AbstractContextManager[Iterator[SourceRecord]]: ...


class InMemorySource:
    def __init__(self, values: Iterable[object]) -> None:
        self._values = copy.deepcopy(tuple(values))
        self._active = False

    @contextmanager
    def open(self) -> Iterator[Iterator[SourceRecord]]:
        if self._active:
            raise RuntimeError("источник уже открыт")
        self._active = True

        def records() -> Iterator[SourceRecord]:
            for number, raw in enumerate(self._values, 1):
                if not self._active:
                    raise RuntimeError("контекст источника закрыт")
                yield SourceRecord(number, copy.deepcopy(raw))

        iterator = records()
        try:
            yield iterator
        finally:
            self._active = False
            iterator.close()


class JsonlSource:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.last_closed: bool | None = None
        self._active = False

    @contextmanager
    def open(self) -> Iterator[Iterator[SourceRecord]]:
        if self._active:
            raise RuntimeError("источник уже открыт")
        # Отложить ошибку UTF-8 до разбора конкретной строки, сохранив соседние записи.
        handle = self.path.open("r", encoding="utf-8", errors="surrogateescape", newline="")
        self._active = True
        iterator = _json_records(handle)
        try:
            with handle:
                yield iterator
        finally:
            iterator.close()
            self._active = False
            self.last_closed = handle.closed


class StringIOSource:
    """Заимствованный поток. Владелец закрывает его; источник завершает только итератор.

    Каждый open читает с текущей позиции. Для повтора владелец вызывает seek(0).
    """

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self._active = False

    @contextmanager
    def open(self) -> Iterator[Iterator[SourceRecord]]:
        if self._active:
            raise RuntimeError("источник уже открыт")
        if self.stream.closed:
            raise ValueError("поток закрыт владельцем")
        self._active = True
        iterator = _json_records(self.stream)
        try:
            yield iterator
        finally:
            iterator.close()
            self._active = False


def _json_records(handle: TextIO) -> Iterator[SourceRecord]:
    for number, line in enumerate(handle, 1):
        try:
            raw = decode_json(line)
        except SubmissionError as exc:
            yield SourceRecord(number, error=exc)
        else:
            yield SourceRecord(number, raw=raw)
