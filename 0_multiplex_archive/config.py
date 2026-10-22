from __future__ import annotations
import os
import re
from pathlib import Path
from typing import Any
import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand_string(value: str) -> str:
    def repl(match: re.Match) -> str:
        name, default = match.group(1), match.group(2)
        return os.environ.get(name, default or "")
    value = _ENV_PATTERN.sub(repl, value)
    return os.path.expandvars(os.path.expanduser(value))


def _expand(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    if isinstance(obj, str):
        return _expand_string(obj)
    return obj


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open() as f:
        cfg = yaml.safe_load(f)
    cfg = _expand(cfg)
    if cfg["analysis"].get("design") != "cross_sectional":
        raise ValueError("This package is intentionally cross-sectional; analysis.design must be 'cross_sectional'.")
    return cfg


def workdir(cfg: dict) -> Path:
    p = Path(cfg["project"]["work_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def stage_dir(cfg: dict, stage: str) -> Path:
    p = workdir(cfg) / stage
    p.mkdir(parents=True, exist_ok=True)
    return p
