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
    parser = argparse.ArgumentParser(prog="school-lab", description="Приём сдач и анализаторы (ЛР 1)")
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


_HANDLERS = {"import": _cmd_import, "analyze": _cmd_analyze, "corpus": _cmd_corpus}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _HANDLERS[args.command](args)
    except (OSError, UnicodeDecodeError, SchoolLabError) as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
