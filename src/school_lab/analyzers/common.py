from __future__ import annotations

from collections.abc import Mapping

from ..errors import ConfigError


def ensure_empty_config(analyzer_id: str, config: Mapping[str, object] | None) -> None:
    if config:
        raise ConfigError(f"анализатор «{analyzer_id}» не принимает параметров, получено: {sorted(config)}")
