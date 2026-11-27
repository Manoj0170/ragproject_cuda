"""Logging helpers, including the per-query JSONL trace logger (plan section 43)."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from src.utils.io import ensure_dir

_CONFIGURED = False


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=getattr(logging, level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        _CONFIGURED = True
    return logging.getLogger(name)


class QueryLogger:
    """Appends one JSON line per query: all retrieval stages, answer, latencies."""

    def __init__(self, path: str | Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled
        self._lock = threading.Lock()
        if enabled:
            ensure_dir(self.path.parent)

    def log(self, record: dict) -> None:
        if not self.enabled:
            return
        line = json.dumps(record, default=str, ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
