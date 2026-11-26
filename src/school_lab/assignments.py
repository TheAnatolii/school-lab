"""Задания и явный провайдер. Ключевые слова — локальная конфигурация baseline."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Never, Protocol

from .errors import ErrorCode, Issue, SchemaError
from .models import Assignment, Requirement
from .parsing import decode_json
from .textutil import split_lines


class AssignmentProvider(Protocol):
    def get(self, assignment_id: str) -> Assignment | None: ...


class InMemoryAssignmentProvider:
    def __init__(self, assignments: Iterable[Assignment] = ()) -> None:
        self._items: dict[str, Assignment] = {}
        for assignment in assignments:
            if assignment.assignment_id in self._items:
                raise SchemaError([Issue(ErrorCode.ID_CONFLICT, 'assignment_id', 'повтор задания')])
            self._items[assignment.assignment_id] = assignment

    def get(self, assignment_id: str) -> Assignment | None:
        return self._items.get(assignment_id)

    def ids(self) -> list[str]:
        return sorted(self._items)


def load_assignments(path: str | Path) -> InMemoryAssignmentProvider:
    return parse_assignments(decode_json(Path(path).read_text(encoding='utf-8')))


def parse_assignments(data: object) -> InMemoryAssignmentProvider:
    if isinstance(data, Mapping):
        if set(data) != {'assignments'}:
            raise SchemaError([Issue(ErrorCode.UNKNOWN_FIELD, 'assignments', 'ожидается объект только с полем assignments')])
        data = data['assignments']
    if not isinstance(data, list):
        raise SchemaError([Issue(ErrorCode.INVALID_TYPE, 'assignments', 'ожидается список заданий')])
    return InMemoryAssignmentProvider(_parse_assignment(raw, f'assignments[{i}]') for i, raw in enumerate(data))


def _error(field: str, message: str, code: ErrorCode = ErrorCode.INVALID_TYPE) -> Never:
    raise SchemaError([Issue(code, field, message)])


def _nonempty(raw: object, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        _error(field, 'ожидается непустая строка')
    return raw


def _parse_assignment(raw: object, where: str) -> Assignment:
    if not isinstance(raw, Mapping):
        _error(where, 'ожидается объект задания')
    extra = set(raw) - {'assignment_id','title','requirements','allowed_template'}
    if extra:
        _error(where, f'неизвестные поля: {sorted(extra, key=str)}', ErrorCode.UNKNOWN_FIELD)
    for field in ('assignment_id','requirements','allowed_template'):
        if field not in raw:
            _error(where+'.'+field, 'обязательное поле отсутствует', ErrorCode.MISSING_FIELD)
    assignment_id = _nonempty(raw['assignment_id'], where+'.assignment_id')
    title = raw.get('title','')
    if not isinstance(title, str):
        _error(where+'.title', 'ожидается строка')
    requirements = raw['requirements']
    if not isinstance(requirements, list):
        _error(where+'.requirements', 'ожидается список требований')
    parsed: list[Requirement] = []
    for i, req in enumerate(requirements):
        prefix = f'{where}.requirements[{i}]'
        if isinstance(req, str):
            parsed.append(Requirement(f'req-{i+1}', _nonempty(req, prefix)))
        elif isinstance(req, Mapping):
            if set(req) != {'id','description','keywords'}:
                _error(prefix, 'ожидаются ровно id, description, keywords')
            keywords = req['keywords']
            if not isinstance(keywords, list):
                _error(prefix+'.keywords', 'ожидается список строк')
            parsed.append(Requirement(_nonempty(req['id'],prefix+'.id'),
                                      _nonempty(req['description'],prefix+'.description'),
                                      tuple(_nonempty(k,prefix+'.keywords') for k in keywords)))
        else:
            _error(prefix, 'требование должно быть строкой или объектом')
    if len({r.id for r in parsed}) != len(parsed):
        _error(where+'.requirements', 'идентификаторы требований должны быть уникальны')
    template = raw['allowed_template']
    if isinstance(template, str):
        template = split_lines(template)
    if not isinstance(template, list) or any(not isinstance(line,str) or '\n' in line or '\r' in line for line in template):
        _error(where+'.allowed_template', 'ожидается многострочная строка или список отдельных строк')
    return Assignment(assignment_id, title=title, requirements=tuple(parsed), allowed_template=tuple(template))
