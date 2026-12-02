"""CLI: тонкая обёртка. Вся логика — в доменных функциях, которые можно звать напрямую."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from .analysis import AnalysisService
from .assignments import load_assignments
from .corpus import DEFAULT_PROCESSING_VERSION, write_corpus
from .errors import ConfigError, SchoolLabError
from .importer import ImportReport, import_source
from .intake import IntakeService
from .registry import default_registry
from .repository import InMemorySubmissionRepository
from .sources import JsonlSource


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="school-lab", description="Приём сдач и анализ сходства")
    commands = parser.add_subparsers(dest="command", required=True)

    imp = commands.add_parser("import", help="импортировать submissions.jsonl и вывести JSON-отчёт")
    imp.add_argument("path")

    ana = commands.add_parser("analyze", help="импортировать и прогнать анализаторы")
    ana.add_argument("path")
    ana.add_argument("--assignments", required=True)
    ana.add_argument("--analyzer", action="append", dest="analyzers", help="можно повторять; по умолчанию все")
    ana.add_argument("--mode", choices=["ml", "llm"])
    ana.add_argument("--feature-schema")
    ana.add_argument("--prompt-version")
    ana.add_argument("--config-version")

    cor = commands.add_parser("corpus", help="выгрузить корпус и manifest")
    cor.add_argument("path")
    cor.add_argument("--out", required=True)
    cor.add_argument("--processing-version", default=DEFAULT_PROCESSING_VERSION)

    sim = commands.add_parser("similarity", help="сравнить пары или получить top-k кандидатов")
    sim.add_argument("path")
    sim.add_argument("--assignments", required=True)
    sim.add_argument("--method", choices=["token", "tfidf"], default="token")
    sim.add_argument("--fit-path", help="отдельный JSONL настройки для TF-IDF")
    sim.add_argument("--submission-id")
    sim.add_argument("--top-k", type=int, default=5)
    sim.add_argument("--assignment-id")
    sim.add_argument("--threshold", type=float, default=0.5)
    sim.add_argument("--out", help="JSONL пар; без опции пары печатаются лениво в stdout")

    exp = commands.add_parser("experiment", help="обучить и оценить ML на фиксированном семейном разбиении")
    exp.add_argument("--corpus", default="examples/corpus")
    exp.add_argument("--out", default="out/experiment")
    exp.add_argument("--tracking-uri")
    exp.add_argument("--seed", type=int, default=42)
    exp.add_argument("--results", default="results", help="каталог итоговых метрик")

    verify = commands.add_parser("verify-experiment", help="проверить сохранённую модель без переобучения")
    verify.add_argument("directory", nargs="?", default="out/experiment")
    return parser


def _ingest(path: str) -> tuple[IntakeService, InMemorySubmissionRepository, ImportReport]:
    repository = InMemorySubmissionRepository()
    service = IntakeService(repository)
    report = import_source(JsonlSource(path), service)
    return service, repository, report


def _dump(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_import(args: argparse.Namespace) -> int:
    _, _, report = _ingest(args.path)
    _dump(report.to_dict())
    return 1 if report.errors else 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    _, repository, report = _ingest(args.path)
    registry = default_registry()
    analyzer_ids = args.analyzers or registry.ids()
    ai_config = {
        key: value
        for key, value in (
            ("mode", args.mode),
            ("feature_schema_version", args.feature_schema),
            ("prompt_template_version", args.prompt_version),
            ("config_version", args.config_version),
        )
        if value is not None
    }
    configs = {aid: ai_config for aid in ("requirements-baseline", "model-stub") if ai_config}
    service = AnalysisService(registry, load_assignments(args.assignments), analyzer_ids, configs)
    result = service.analyze_many(repository.all(), analyzer_ids)
    _dump(
        {
            "import": report.to_dict()["counts"],
            "reports": [r.to_dict() for r in result.reports],
            "failures": [vars(f) for f in result.failures],
        }
    )
    return 1 if report.errors or result.failures else 0


def _cmd_corpus(args: argparse.Namespace) -> int:
    if not args.processing_version.strip():
        raise ConfigError("--processing-version: укажите непустую версию обработки")
    _, repository, report = _ingest(args.path)
    manifest = write_corpus(repository.all(), args.out, args.processing_version)
    _dump({"corpus_hash": manifest.corpus_hash, "records": len(manifest.entries), "out": args.out,
           "import": report.to_dict()})
    return 1 if report.errors else 0


def _cmd_similarity(args: argparse.Namespace) -> int:
    from contextlib import nullcontext
    from pathlib import Path
    from .similarity import SimilarityService, stream_features
    from .similarity.methods import TfidfMethod

    assignments = load_assignments(args.assignments)
    errors = []
    records = stream_features(JsonlSource(args.path), assignments,
                              on_error=lambda line, message: errors.append({"line": line, "message": message}))
    tfidf = None
    if args.method == "tfidf":
        if not args.fit_path:
            raise ConfigError("TF-IDF требует --fit-path: отдельный набор настройки")
        tfidf = TfidfMethod().fit(stream_features(JsonlSource(args.fit_path), assignments))
    service = SimilarityService(records, tfidf=tfidf, threshold=args.threshold)
    if args.top_k < 1:
        raise ConfigError("top-k должен быть положительным")
    if args.submission_id:
        if args.assignment_id and (args.submission_id not in service.records or
                service.records[args.submission_id].assignment_id != args.assignment_id):
            raise ConfigError("сдача не относится к фильтру assignment-id")
        reports = service.top_k(args.submission_id, args.top_k, args.method)
        versions = service.same_student_versions(args.submission_id)
    else:
        reports = service.pairs(args.method, args.assignment_id)
        versions = ()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with (Path(args.out).open('w', encoding='utf-8') if args.out else nullcontext(sys.stdout)) as handle:
        for report in reports:
            handle.write(json.dumps(report.to_dict(), ensure_ascii=False, allow_nan=False) + '\n')
            count += 1
    # Диагностика отдельно от потока JSONL, в том числе повторные версии студента.
    print(json.dumps({"pairs": count, "records": len(service.records), "errors": errors,
                      "same_student_versions": versions}, ensure_ascii=False), file=sys.stderr)
    return 1 if errors else 0


def _cmd_experiment(args: argparse.Namespace) -> int:
    try:
        from .similarity.experiment import run_experiment
        summary = run_experiment(args.corpus, args.out, tracking_uri=args.tracking_uri,
                                 seed=args.seed, results_dir=args.results)
    except ImportError as exc:
        raise ConfigError('установите ML-зависимости: pip install -e ".[ml]"') from exc
    _dump(summary)
    return 0


def _cmd_verify_experiment(args: argparse.Namespace) -> int:
    try:
        from .similarity.experiment import verify_experiment
        _dump(verify_experiment(args.directory))
    except ImportError as exc:
        raise ConfigError('установите ML-зависимости: pip install -e ".[ml]"') from exc
    return 0


_HANDLERS = {"import": _cmd_import, "analyze": _cmd_analyze, "corpus": _cmd_corpus,
             "similarity": _cmd_similarity, "experiment": _cmd_experiment,
             "verify-experiment": _cmd_verify_experiment}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _HANDLERS[args.command](args)
    except (OSError, UnicodeDecodeError, SchoolLabError) as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
