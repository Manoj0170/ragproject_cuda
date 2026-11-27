"""Configuration: merges configs/*.yaml, then applies environment overrides.

Usage:
    from src.config import load_config
    cfg = load_config()                      # base + retrieval + evaluation
    cfg["retrieval"]["dense_top_k"]
    cfg = load_config(overrides={"retrieval": {"rerank_top_k": 3}})

Secrets never live in YAML: DEEPSEEK_API_KEY / QDRANT_API_KEY come only from the
environment (a local .env file is loaded automatically if present).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_FILES = ("base.yaml", "retrieval.yaml", "evaluation.yaml")


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - optional dependency
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(files: tuple[str, ...] = DEFAULT_FILES,
                overrides: dict | None = None,
                config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    _load_dotenv()
    cfg: dict[str, Any] = {}
    for name in files:
        path = config_dir / name
        if path.exists():
            with open(path, encoding="utf-8") as f:
                cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    cfg = deep_merge(cfg, overrides or {})

    # Environment overrides (secrets + deployment knobs only). Whitespace-only values
    # (e.g. "QDRANT_API_KEY= ") count as unset.
    qdrant = cfg.setdefault("qdrant", {})
    if _env("QDRANT_URL"):
        qdrant["url"] = _env("QDRANT_URL")
    qdrant["api_key"] = _env("QDRANT_API_KEY")

    gen = cfg.setdefault("generation", {})
    if _env("DEEPSEEK_MODEL"):
        gen["model"] = _env("DEEPSEEK_MODEL")
    gen["api_key"] = _env("DEEPSEEK_API_KEY")
    return cfg


def _env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def resolve_path(path: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def collection_name(cfg: dict) -> str:
    """Qdrant collection for the (clause-aware) chunk index, e.g. "cuad_clause"."""
    from src.data.schemas import CHUNKING_STRATEGY

    return f"{cfg['qdrant']['collection_prefix']}_{CHUNKING_STRATEGY}"


def redacted(cfg: dict) -> dict:
    """Copy of the config safe to write into run metadata (no secrets)."""
    out = copy.deepcopy(cfg)
    for section in ("generation", "qdrant"):
        if isinstance(out.get(section), dict) and "api_key" in out[section]:
            out[section]["api_key"] = "***" if out[section]["api_key"] else None
    return out
