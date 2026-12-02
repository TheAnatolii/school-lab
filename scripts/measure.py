"""Измерения анализаторов и конвейера сходства, последовательно и с профилем."""

from __future__ import annotations

import argparse
import cProfile
import gc
import json
import os
from pathlib import Path
import platform
import pstats
import random
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc

from school_lab.assignments import load_assignments
from school_lab.contracts import AnalysisContext
from school_lab.models import Assignment, Requirement
from school_lab.parsing import parse_submission
from school_lab.registry import default_registry
from school_lab.validation import validate_report
from school_lab.similarity import SimilarityService, stream_features
from school_lab.similarity.experiment import save_json
from school_lab.similarity.methods import TfidfMethod
from school_lab.sources import JsonlSource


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



def workload(path: Path, size: int, seed: int):
    rng = random.Random(seed)
    roots = [json.loads(line) for line in Path('examples/corpus/submissions.jsonl').open(encoding='utf-8')]
    with path.open('w', encoding='utf-8') as handle:
        for i in range(size):
            item = dict(roots[rng.randrange(48)])
            item.update(submission_id=f'load-{i}', student_id=f'load-student-{i}')
            item['code'] += f'\nload_value_{i} = {i % 97}\n'
            handle.write(json.dumps(item, ensure_ascii=False) + '\n')


def worker(path: Path, profile: Path | None = None):
    import sklearn  # Холодный импорт не входит в wall time, но остаётся в RSS.
    assignments = load_assignments('examples/corpus/assignments.json')
    provenance = json.loads(Path('examples/corpus/provenance.json').read_text(encoding='utf-8'))
    tuning_ids = {row['submission_id'] for row in provenance if row['split'] == 'tune'}
    fixed = [row for row in stream_features(JsonlSource('examples/corpus/submissions.jsonl'), assignments)
             if row.submission_id in tuning_ids]
    tfidf = TfidfMethod().fit(fixed)  # fit только на tune; не на нагрузочных данных.
    gc.collect()
    profiler = cProfile.Profile() if profile else None
    tracemalloc.start()
    if profiler:
        profiler.enable()
    start = time.perf_counter()
    service = SimilarityService(stream_features(JsonlSource(path), assignments), tfidf=tfidf)
    indexed = time.perf_counter()
    token = service.top_k('load-0', 5, 'token')
    token_done = time.perf_counter()
    cosine = service.top_k('load-0', 5, 'tfidf')
    end = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if profiler:
        profiler.disable()
        profiler.dump_stats(str(profile))
    size = len(service.records)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        rss *= 1024
    return {'size': size, 'wall_seconds': end - start, 'index_seconds': indexed - start,
            'token_topk_seconds': token_done - indexed, 'tfidf_topk_seconds': end - token_done,
            'peak_python_mib': peak / 2**20, 'peak_rss_mib': rss / 2**20,
            'candidate_comparisons_per_method': size - 1,
            'all_pairs_if_requested': size * (size - 1) // 2,
            'topk_sizes': [len(token), len(cosine)], 'profiled': profile is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('out/performance'))
    parser.add_argument('--sizes', nargs='+', type=int, default=[100, 1000, 5000])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--results', type=Path, default=Path('results/performance.json'))
    parser.add_argument('--analyzers', action='store_true', help='измерить односдачные анализаторы')
    parser.add_argument('--submissions', type=int, default=2000, help='размер нагрузки для --analyzers')
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.profile)))
        return
    if args.analyzers:
        if args.submissions < 1 or args.repeats < 1:
            parser.error('submissions и repeats должны быть положительными')
        result = measure(args.submissions, args.repeats)
        target = args.out if args.out.suffix == '.json' else args.out / 'analyzers.json'
        save_json(target, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.repeats < 3 or any(s < 2 for s in args.sizes):
        parser.error('нужно >=3 повторов, размеры >=2')
    args.out.mkdir(parents=True, exist_ok=True)
    samples, medians = [], []
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MLFLOW_ENABLE_TELEMETRY='false')
    for size in args.sizes:
        path = args.out / f'load-{size}.jsonl'
        workload(path, size, args.seed)
        for repeat in range(args.repeats):
            completed = subprocess.run([sys.executable, __file__, '--worker', str(path)],
                                       check=True, capture_output=True, text=True, env=env)
            sample = json.loads(completed.stdout)
            samples.append({**sample, 'repeat': repeat})
            print(f'{size}: repeat {repeat+1}/{args.repeats}, {sample["wall_seconds"]:.3f}s', flush=True)
        group = [s for s in samples if s['size'] == size]
        medians.append({'size': size, **{key: statistics.median(s[key] for s in group)
                                      for key in ('wall_seconds', 'index_seconds', 'token_topk_seconds',
                                                  'tfidf_topk_seconds', 'peak_python_mib', 'peak_rss_mib')}})
    profile = args.out / 'profile.pstats'
    subprocess.run([sys.executable, __file__, '--worker', str(args.out / f'load-{max(args.sizes)}.jsonl'),
                    '--profile', str(profile)], check=True, capture_output=True, text=True, env=env)
    with (args.out / 'profile.txt').open('w', encoding='utf-8') as handle:
        pstats.Stats(str(profile), stream=handle).strip_dirs().sort_stats('cumulative').print_stats(30)
    result = {'seed': args.seed, 'repeats': args.repeats, 'environment': {'python': platform.python_version(),
              'platform': platform.platform(), 'processor': platform.processor(), 'threads_per_library': 1},
              'workload': 'JSONL read/validate/features/full index and one top-5 query per method; serial',
              'memory': 'RSS process high water; tracemalloc includes pipeline/index Python allocations; not constant memory',
              'samples': samples, 'medians': medians,
              'profile': (args.out / 'profile.txt').read_text(encoding='utf-8')}
    save_json(args.out / 'performance.json', result)
    save_json(args.results, result)


if __name__ == '__main__':
    main()
