"""CLI: тонкая обёртка. Вся логика — в доменных функциях, которые можно звать напрямую."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .analysis import AnalysisService
from .assignments import load_assignments
from .corpus import DEFAULT_PROCESSING_VERSION, MANIFEST_FILE, RAW_FILE, write_corpus
from .errors import ConfigError, SchoolLabError
from .importer import ImportReport, import_source
from .intake import IntakeService
from .registry import default_registry
from .repository import InMemorySubmissionRepository
from .sources import JsonlSource


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="school-lab", description="Приём и анализ учебных работ")
    commands = parser.add_subparsers(dest="command", required=True)

    imp = commands.add_parser("import", help="импортировать submissions.jsonl и вывести JSON-отчёт")
    imp.add_argument("path")

    ana = commands.add_parser("analyze", help="импортировать и прогнать анализаторы")
    ana.add_argument("path")
    ana.add_argument("--assignments", required=True)
    ana.add_argument("--analyzer", action="append", dest="analyzers", help="можно повторять; по умолчанию все")
    _analysis_options(ana)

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

    summary = commands.add_parser("diagnostics", help="сводка статусов, времени и повторов")
    summary.add_argument("--db", default="out/school-lab.sqlite3")

    serve = commands.add_parser("serve", help="запустить HTTP API приёма и фонового анализа")
    serve.add_argument("--assignments", required=True)
    serve.add_argument("--auth", required=True, help="локальный JSON с учебными токенами")
    serve.add_argument("--db", default="out/school-lab.sqlite3")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--concurrency-limit", type=int, default=3)
    serve.add_argument("--queue-limit", type=int, default=32)
    serve.add_argument("--timeout", type=float, default=10, help="общий тайм-аут выполнения с повторами в секундах")
    serve.add_argument("--max-attempts", type=int, default=3)
    serve.add_argument("--backoff", type=float, default=0.2, help="начальная задержка повтора в секундах")
    _analysis_options(serve)
    return parser


def _analysis_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=["ml", "llm"])
    parser.add_argument("--feature-schema")
    parser.add_argument("--prompt-version")
    parser.add_argument("--config-version")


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


def _analysis_configs(args: argparse.Namespace) -> dict[str, dict[str, object]]:
    from .ai.analyzers import BASELINE_ID, MODEL_STUB_ID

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
    return {aid: ai_config for aid in (BASELINE_ID, MODEL_STUB_ID) if ai_config}


def _cmd_analyze(args: argparse.Namespace) -> int:
    _, repository, report = _ingest(args.path)
    registry = default_registry()
    analyzer_ids = args.analyzers or registry.ids()
    service = AnalysisService(registry, load_assignments(args.assignments), analyzer_ids, _analysis_configs(args))
    result = service.analyze_many(repository.all(), analyzer_ids)
    _dump(
        {
            "import": report.to_dict()["counts"],
            "reports": [r.to_dict() for r in result.reports],
            "failures": [vars(f) for f in result.failures],
        }
    )
    return 1 if report.errors or result.failures else 0


def _check_output(output: Path, *inputs: str | None) -> None:
    if output.exists():
        for path in inputs:
            if path and Path(path).exists() and output.samefile(path):
                raise ConfigError(f"--out совпадает с входным файлом: {path}")


def _cmd_corpus(args: argparse.Namespace) -> int:
    if not args.processing_version.strip():
        raise ConfigError("--processing-version: укажите непустую версию обработки")
    for filename in (RAW_FILE, MANIFEST_FILE):
        _check_output(Path(args.out) / filename, args.path)
    _, repository, report = _ingest(args.path)
    manifest = write_corpus(repository.all(), args.out, args.processing_version)
    _dump({"corpus_hash": manifest.corpus_hash, "records": len(manifest.entries), "out": args.out,
           "import": report.to_dict()})
    return 1 if report.errors else 0


def _cmd_similarity(args: argparse.Namespace) -> int:
    from contextlib import nullcontext
    from .similarity import SimilarityService, stream_features
    from .similarity.methods import TfidfMethod

    fit_path = args.fit_path if args.method == "tfidf" else None
    if args.method == "tfidf" and not fit_path:
        raise ConfigError("TF-IDF требует --fit-path: отдельный набор настройки")
    output = Path(args.out) if args.out else None
    if output is not None:
        _check_output(output, args.path, args.assignments, fit_path)

    assignments = load_assignments(args.assignments)
    errors = []
    records = stream_features(JsonlSource(args.path), assignments,
                              on_error=lambda line, message: errors.append({"line": line, "message": message}))
    tfidf = None
    if fit_path:
        comparison = list(records)
        tuning = list(stream_features(JsonlSource(fit_path), assignments))
        shared_ids = {record.submission_id for record in comparison}.intersection(
            record.submission_id for record in tuning
        )
        if shared_ids:
            raise ConfigError(f"--fit-path и набор сравнения пересекаются по submission_id: {min(shared_ids)!r}")
        tfidf = TfidfMethod().fit(tuning)
        records = iter(comparison)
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
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with (output.open('w', encoding='utf-8') if output is not None else nullcontext(sys.stdout)) as handle:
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


def _cmd_diagnostics(args: argparse.Namespace) -> int:
    from .state import diagnostics
    try:
        _dump(diagnostics(args.db))
    except sqlite3.Error as exc:
        raise ConfigError("не удалось прочитать журнал анализа") from exc
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from .api import create_app
    except ImportError as exc:
        raise ConfigError('установите HTTP-зависимости: pip install -e ".[api]"') from exc
    from .ai.analyzers import MODEL_STUB_ID, create_provider_analyzer
    from .ai.provider import ChatProvider, PROMPT_VERSION, PROVIDER_ID
    from .auth import load_principals
    from .contracts import AnalysisProvenance
    from .execution import ExecutionLimits
    from .hashing import sha256_hex

    if not 0 <= args.port <= 65535:
        raise ConfigError("--port должен быть числом от 0 до 65535")
    registry = default_registry()
    configs = _analysis_configs(args)
    metadata = {MODEL_STUB_ID: AnalysisProvenance(
        model_version="local-stub-v1", mlflow_run_uri=os.getenv("SCHOOL_STUB_RUN_URI"),
    )}
    if endpoint := os.getenv("SCHOOL_MODEL_URL"):
        model = ChatProvider(endpoint, os.getenv("SCHOOL_MODEL_NAME", ""))
        registry.register(PROVIDER_ID, lambda config: create_provider_analyzer(config, model))
        configs[PROVIDER_ID] = {"mode": "llm", "prompt_template_version": PROMPT_VERSION,
                                "config_version": sha256_hex(endpoint)}
        metadata[PROVIDER_ID] = AnalysisProvenance(
            model_version=model.model, mlflow_run_uri=os.getenv("SCHOOL_MODEL_RUN_URI"),
        )
    logging.basicConfig(format="%(message)s")
    logging.getLogger("school_lab.state").setLevel(logging.INFO)
    app = create_app(
        args.db, load_assignments(args.assignments), load_principals(args.auth),
        limits=ExecutionLimits(args.concurrency_limit, args.queue_limit, args.timeout, args.max_attempts, args.backoff),
        configs=configs, registry=registry, provenance=metadata,
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False)
    return 0


_HANDLERS = {"import": _cmd_import, "analyze": _cmd_analyze, "corpus": _cmd_corpus,
             "similarity": _cmd_similarity, "experiment": _cmd_experiment,
             "verify-experiment": _cmd_verify_experiment, "serve": _cmd_serve, "diagnostics": _cmd_diagnostics}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _HANDLERS[args.command](args)
    except (OSError, UnicodeDecodeError, SchoolLabError) as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
