"""Детерминированный учебный корпус сходства с происхождением и разметкой пар."""

from __future__ import annotations

import ast
import io
import json
from itertools import combinations
from pathlib import Path
import tokenize

from school_lab.hashing import hash_config

TEMPLATE = 'from typing import Iterable\n\nCOURSE = "school-lab"\n'
# Все корни написаны специально для учебного корпуса; это не работы студентов.
ROOTS = [
    'def solve(values):\n    total = 0\n    for value in values:\n        total += value\n    return total\n',
    'def solve(values):\n    return sum(values)\n',
    'def solve(values):\n    result = []\n    for value in values:\n        if value % 2 == 0:\n            result.append(value)\n    return result\n',
    'def solve(values):\n    return sorted(set(values))\n',
    'def solve(values):\n    counts = {}\n    for value in values:\n        counts[value] = counts.get(value, 0) + 1\n    return counts\n',
    'def solve(values):\n    if not values:\n        return None\n    best = values[0]\n    for value in values:\n        if value > best:\n            best = value\n    return best\n',
    'def solve(values):\n    product = 1\n    for value in values:\n        product *= value\n    return product\n',
    'def solve(values):\n    return max(values, default=None)\n',
    'def solve(values):\n    result = []\n    for value in values:\n        if value > 0:\n            result.append(value)\n    return result\n',
    'def solve(values):\n    return list(reversed(values))\n',
    'def solve(values):\n    seen = set()\n    for value in values:\n        if value in seen:\n            return True\n        seen.add(value)\n    return False\n',
    'def solve(values):\n    return [value * value for value in values]\n',
]


def renamed(code: str) -> str:
    mapping = {'solve': 'process', 'values': 'items', 'value': 'item', 'total': 'accumulator',
               'result': 'output', 'counts': 'frequencies', 'best': 'largest',
               'product': 'accumulator', 'seen': 'visited'}
    return tokenize.untokenize([(t.type, mapping.get(t.string, t.string) if t.type == tokenize.NAME else t.string)
                               for t in tokenize.generate_tokens(io.StringIO(code).readline)])


def dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def build(directory: Path = Path('examples/corpus')) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    submissions, provenance = [], []

    def add(family, split, variant, code, parent=None, template_only=False):
        sid = f'{family}-{variant}'
        submissions.append({'schema_version': 1, 'submission_id': sid, 'student_id': f'student-{sid}',
                            'assignment_id': 'sequences', 'submitted_at': '2026-09-10T10:00:00Z',
                            'text': 'Публичный синтетический учебный пример.', 'code': code,
                            'template_id': 'course-v1',
                            'ai_declaration': {'used': True, 'tool': 'OpenAI Codex',
                                               'purpose': 'synthetic educational corpus',
                                               'verified_by_student': False}})
        provenance.append({'submission_id': sid, 'assignment_id': 'sequences',
                           'family_id': family, 'split': split, 'variant': variant, 'parent_id': parent,
                           'template_only_source': template_only,
                           'origin': 'synthetic authored fixture, scripts/generate_corpus.py; no student data'})
        return sid

    for i, root in enumerate(ROOTS):
        family, split = f'f{i:02}', 'tune' if i < 6 else 'eval'
        base = add(family, split, 'base', TEMPLATE + root)
        add(family, split, 'copy', TEMPLATE + root, base)
        # Меняется форматирование тела; разрешённый блок остаётся точным.
        add(family, split, 'format', TEMPLATE + ast.unparse(ast.parse(root)) + '\n# comment\n', base)
        add(family, split, 'rename', TEMPLATE + renamed(root), base)
    for split in ('tune', 'eval'):
        for i in range(4):
            # Независимые сдачи только разрешённого шаблона. Вторая половина меняет
            # кавычки/пробелы: намеренный сложный случай для точного исключения строк.
            code = TEMPLATE if i < 2 else ast.unparse(ast.parse(TEMPLATE)) + '\n'
            add(f'{split}-template-{i}', split, 'base', code, template_only=True)
    pairs = []
    for left, right in combinations(provenance, 2):
        if left['split'] != right['split']:
            continue
        pairs.append({'left_id': left['submission_id'], 'right_id': right['submission_id'],
                      'split': left['split'], 'derivation_relation': left['family_id'] == right['family_id'],
                      'template_only': left['template_only_source'] and right['template_only_source'],
                      'origin': 'known synthetic lineage; independent roots may implement related algorithms'})
    raw = ''.join(json.dumps(s, ensure_ascii=False, sort_keys=True) + '\n' for s in submissions)
    (directory / 'submissions.jsonl').write_text(raw, encoding='utf-8')
    dump(directory / 'provenance.json', provenance)
    dump(directory / 'pairs.json', pairs)
    dump(directory / 'assignments.json', {'assignments': [{'assignment_id': 'sequences',
         'title': 'Учебные операции над последовательностями', 'requirements': [],
         'allowed_template': TEMPLATE.splitlines()}]})
    split = {name: sorted({p['family_id'] for p in provenance if p['split'] == name}) for name in ('tune', 'eval')}
    dump(directory / 'split.json', {'version': 'family-split-v1', 'seed': 42, 'families': split,
                                   'policy': 'fixed before fitting; no family or parent crosses the split',
                                   'dataset_hash': hash_config({'submissions': submissions,
                                                                'provenance': provenance, 'pairs': pairs})})
    return {'submissions': len(submissions), 'pairs': len(pairs),
            'template_only_pairs': sum(p['template_only'] for p in pairs)}


if __name__ == '__main__':
    print(json.dumps(build(), ensure_ascii=False))
