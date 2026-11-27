"""Reproducibility metadata for experiment runs."""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone

from src.config import PROJECT_ROOT


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
            text=True, timeout=5, check=False,
        )
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            dirty = subprocess.run(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True,
                text=True, timeout=5, check=False,
            ).stdout.strip()
            return f"{sha}{'-dirty' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        pass
    return "not-a-git-repo"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_id(name: str) -> str:
    return f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
