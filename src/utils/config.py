"""Central config loader. All scripts call load_config() to get a single
source of truth for paths and hyperparameters (config/config.yaml)."""
from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config(config_path: str | None = None) -> dict:
    path = Path(config_path) if config_path else CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # resolve all paths relative to project root and ensure they exist
    for key, rel in cfg["paths"].items():
        abs_path = PROJECT_ROOT / rel
        abs_path.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(abs_path)
    return cfg


def path_for(cfg: dict, key: str, *parts: str) -> str:
    """Join a configured directory with extra path parts."""
    return str(Path(cfg["paths"][key], *parts))
