"""Load the YAML config and resolve paths relative to the project root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the config file and return it as a dict."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str | Path) -> Path:
    """Turn a config path (relative to the repo root) into an absolute path."""
    p = Path(relative)
    return p if p.is_absolute() else ROOT / p
