"""Load and validate the YAML gateway configuration (providers, models, aliases, fallback)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from ..registry.schemas import RoutyConfig


class ConfigError(RuntimeError):
    pass


def load_config(path: str | Path) -> RoutyConfig:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"Routy config not found: {p} (set ROUTY_CONFIG)")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"Invalid YAML in {p}: {e}") from None
    try:
        return RoutyConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"Invalid Routy config {p}:\n{e}") from None
