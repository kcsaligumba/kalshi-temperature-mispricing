"""Shared config loading. Every module gets paths and settings from config.yaml through here."""

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def path(key: str) -> Path:
    """A project path from the `paths` section of config.yaml, e.g. path("raw")."""
    p = ROOT / load_config()["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p
