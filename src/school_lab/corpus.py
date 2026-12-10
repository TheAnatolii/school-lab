"""Корпус для будущих ML/LLM-экспериментов: исходные данные, manifest и версия обработки.

Принципы:
* raw.jsonl хранит ТОЛЬКО исходные text и code; признаки будут жить отдельно
  (в manifest ``features_file = null`` — признаков пока нет);
* ai_declaration в корпус не попадает вообще: это не метка происхождения текста;
* вывод детерминирован (сортировка, каноническое JSON, без времени) -> воспроизводим по хешам.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from .hashing import canonical_json, sha256_hex, hash_config
from .models import Submission

DEFAULT_PROCESSING_VERSION = "corpus-proc-v1"
MANIFEST_VERSION = "1"
RAW_FILE = "raw.jsonl"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class ManifestEntry:
    submission_id: str
    student_id: str  # нужен для будущих разбиений «по студентам», чтобы не было утечки
    assignment_id: str
    content_hash: str
    text_sha256: str
    code_sha256: str


@dataclass(frozen=True)
class Manifest:
    processing_version: str
    corpus_hash: str
    raw_sha256: str
    entries: tuple[ManifestEntry, ...]
    manifest_version: str = MANIFEST_VERSION
    raw_file: str = RAW_FILE
    features_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_corpus(
    submissions: Iterable[Submission], out_dir: str | Path, processing_version: str = DEFAULT_PROCESSING_VERSION
) -> Manifest:
    if not isinstance(processing_version, str) or not processing_version.strip():
        raise ValueError("processing_version не может быть пустой")
    ordered = sorted(submissions, key=lambda s: s.submission_id)
    if len({s.submission_id for s in ordered}) != len(ordered):
        raise ValueError("повтор submission_id в корпусе")
    raw_lines = [
        canonical_json({"submission_id": s.submission_id, "text": s.text, "code": s.code}) for s in ordered
    ]
    raw_bytes = ("\n".join(raw_lines) + "\n" if raw_lines else "").encode("utf-8")
    entries = tuple(
        ManifestEntry(
            submission_id=s.submission_id,
            student_id=s.student_id,
            assignment_id=s.assignment_id,
            content_hash=s.content_hash,
            text_sha256=sha256_hex(s.text),
            code_sha256=sha256_hex(s.code),
        )
        for s in ordered
    )
    manifest = Manifest(
        processing_version=processing_version,
        corpus_hash=_corpus_hash(processing_version, [asdict(e) for e in entries], sha256_hex(raw_bytes)),
        raw_sha256=sha256_hex(raw_bytes),
        entries=entries,
    )
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / RAW_FILE).write_bytes(raw_bytes)
    manifest_text = json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (target / MANIFEST_FILE).write_bytes(manifest_text.encode("utf-8"))
    return manifest


def _corpus_hash(version: str, entries: list[dict[str, Any]], raw_sha256: str) -> str:
    return hash_config({"manifest_version": MANIFEST_VERSION, "processing_version": version,
                        "entries": entries, "raw_sha256": raw_sha256})


def verify_corpus(directory: str | Path) -> list[str]:
    try:
        return _verify_corpus(Path(directory))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return [f"повреждённый корпус: {exc}"]


def _verify_corpus(base: Path) -> list[str]:
    """Пересчитывает хеши и возвращает список расхождений (пустой список = корпус цел)."""
    manifest = json.loads((base / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest["manifest_version"] != MANIFEST_VERSION or manifest["raw_file"] != RAW_FILE:
        return ["неподдерживаемая версия manifest или raw_file"]
    raw_bytes = (base / manifest["raw_file"]).read_bytes()
    problems: list[str] = []
    if manifest["corpus_hash"] != _corpus_hash(manifest["processing_version"], manifest["entries"], manifest["raw_sha256"]):
        problems.append("corpus_hash не совпадает: manifest изменён")
    if sha256_hex(raw_bytes) != manifest["raw_sha256"]:
        problems.append("raw_sha256 не совпадает: raw.jsonl изменён")
    expected = {e["submission_id"]: e for e in manifest["entries"]}
    if len(expected) != len(manifest["entries"]):
        problems.append("повтор submission_id в manifest")
    seen: set[str] = set()
    for line in BytesIO(raw_bytes):
        record = json.loads(line.decode("utf-8"))
        entry = expected.get(record["submission_id"])
        if entry is None:
            problems.append(f"{record['submission_id']}: записи нет в manifest")
            continue
        if record["submission_id"] in seen:
            problems.append(f"{record['submission_id']}: повтор записи raw.jsonl")
        seen.add(record["submission_id"])
        if sha256_hex(record["text"]) != entry["text_sha256"]:
            problems.append(f"{record['submission_id']}: хеш text не совпадает")
        if sha256_hex(record["code"]) != entry["code_sha256"]:
            problems.append(f"{record['submission_id']}: хеш code не совпадает")
    for missing in sorted(set(expected) - seen):
        problems.append(f"{missing}: есть в manifest, но нет в raw.jsonl")
    return problems
