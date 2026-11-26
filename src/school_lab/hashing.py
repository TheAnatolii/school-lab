"""Каноническое JSON и хеши: основа идемпотентности приёма и воспроизводимости."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping


def canonical_json(obj: object) -> str:
    """Детерминированная сериализация: сортировка ключей, без пробелов, UTF-8 как есть."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def hash_config(config: Mapping[str, object]) -> str:
    """config_hash: одинаковая конфигурация -> одинаковый хеш, любое изменение -> другой."""
    return sha256_hex(canonical_json(dict(config)))
