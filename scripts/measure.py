"""Стоимость проверки контракта: python scripts/measure.py --out out/measurements.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import statistics
import time

from school_lab.contracts import AnalysisContext
from school_lab.models import Assignment, Requirement
from school_lab.parsing import parse_submission
from school_lab.registry import default_registry
from school_lab.validation import validate_report


def measure(count: int, repeats: int) -> dict[str, object]:
    assignment = Assignment('lab-1', requirements=(Requirement('R1', 'функция', ('def ',)),
                                                 Requirement('R2', 'класс', ('class ',)),
                                                 Requirement('R3', 'корректность')),
                            allowed_template=('def solve(data):', '    raise NotImplementedError'))
    context = AnalysisContext(assignment)
    code = 'def solve(data):\n    raise NotImplementedError\n' + '\n'.join(f'x{i} = {i}' for i in range(200))
    submissions = [parse_submission({
        'schema_version':1, 'submission_id':f's-{i}', 'student_id':f'st-{i % 50}',
        'assignment_id':'lab-1', 'submitted_at':'2026-09-10T10:00:00Z',
        'text':'Объяснение\n'*20, 'code':code, 'template_id':None,
        'ai_declaration':{'used':False,'tool':None,'purpose':None,'verified_by_student':True},
    }) for i in range(count)]
    rows = []
    registry = default_registry()
    for name in registry.ids():
        analyzer = registry.create(name)
        raw_times, validation_times = [], []
        for _ in range(repeats):
            start = time.perf_counter()
            reports = [analyzer.analyze(s, context) for s in submissions]
            analyzed = time.perf_counter()
            for sub, report in zip(submissions, reports):
                validate_report(report, sub, context, name, analyzer.analyzer_version)
            checked = time.perf_counter()
            raw_times.append((analyzed-start)/count*1e6)
            validation_times.append((checked-analyzed)/count*1e6)
        raw = statistics.median(raw_times)
        extra = statistics.median(validation_times)
        rows.append({'analyzer':name, 'analysis_us':round(raw,2), 'validation_us':round(extra,2),
                     'total_us':round(raw+extra,2), 'overhead_percent':round(extra/raw*100,1)})
    return {'python':platform.python_version(), 'platform':platform.platform(), 'submissions':count,
            'repeats':repeats, 'code_lines':len(code.splitlines()), 'text_lines':20, 'results':rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submissions', type=int, default=2000)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.submissions <= 0 or args.repeats <= 0:
        parser.error('submissions и repeats должны быть положительными')
    result = measure(args.submissions, args.repeats)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
