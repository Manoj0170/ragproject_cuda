"""Contract-level train/dev/test splits (spec section 1).

The official CUAD split decides test; dev is a seeded sample of the official train
contracts. Without official split files a deterministic sha1-hash 70/15/15 fallback is
used and the caller must record `split_source="hash_fallback"`.
"""
from __future__ import annotations

import collections
import hashlib
import random
import re
from pathlib import Path

from src.data.schemas import Split
from src.utils.io import read_json
from src.utils.logging import get_logger

logger = get_logger(__name__)

# "train"/"test" as a whole word of the file stem: test.json, train_separate_questions.json,
# train-titles.txt; NOT latest_notes.txt, attestation.txt, contest.json, testing.json.
_SPLIT_TOKEN_RE = re.compile(r"(?<![a-z])(train|test)(?![a-z])")


def _split_name(path: Path) -> str | None:
    """Split name when exactly one of train/test is a whole word of the file stem."""
    names = set(_SPLIT_TOKEN_RE.findall(path.stem.lower()))
    return names.pop() if len(names) == 1 else None


def _is_candidate(path: Path, root: Path) -> bool:
    """Regular .json/.txt file outside hidden dirs, AppleDouble files and __MACOSX."""
    if any(part.startswith((".", "__MACOSX")) for part in path.relative_to(root).parts):
        return False
    return path.is_file() and path.suffix.lower() in (".json", ".txt")


def _titles_in(path: Path) -> set[str]:
    if path.suffix.lower() == ".txt":
        with open(path, encoding="utf-8") as f:
            return {line.rstrip("\r\n") for line in f if line.strip()}
    try:
        return {entry["title"] for entry in read_json(path)["data"]}
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"split file {path} is not SQuAD-format JSON with data[].title "
                         f"({type(exc).__name__}: {exc})") from exc


def load_official_split(split_dir: str | Path) -> dict[str, set[str]]:
    """{"train": titles, "test": titles} from files under `split_dir`; {} if none found.

    Searches recursively for SQuAD-format .json files (data[].title) and .txt files (one
    title per line) whose stem contains "train" or "test" (but not both) as a whole word.
    Hidden files/dirs and macOS `__MACOSX` / `._*` archive artifacts are ignored.
    """
    root = Path(split_dir)
    if not root.is_dir():
        return {}
    split: dict[str, set[str]] = {}
    for path in sorted(root.rglob("*")):
        name = _split_name(path)
        if name is None or not _is_candidate(path, root):
            continue
        titles = _titles_in(path)
        logger.info("official %s split: %d titles from %s", name, len(titles), path)
        split.setdefault(name, set()).update(titles)
    if not split:
        return {}
    if set(split) != {"train", "test"}:
        raise ValueError(f"official split in {root} must provide both train and test titles")
    overlap = split["train"] & split["test"]
    if overlap:
        raise ValueError(f"{len(overlap)} titles are in both official train and test")
    return split


def _hash_split(title: str, seed: int) -> Split:
    bucket = int(hashlib.sha1(f"{seed}:{title}".encode()).hexdigest(), 16) % 100
    if bucket < 70:
        return "train"
    return "dev" if bucket < 85 else "test"


def assign_splits(titles: list[str], official: dict | None, dev_fraction: float,
                  seed: int) -> dict[str, Split]:
    """Map every title to train/dev/test.

    With an official split: test = official test; dev = a seeded `dev_fraction` sample of
    ALL official train titles (so assignments do not depend on `titles`/limit); train = rest.
    Titles are matched ignoring surrounding whitespace. A subset (e.g. `--limit N`) can
    therefore contain few or no dev titles; a warning is logged when that happens.
    """
    if not official:
        logger.warning("no official CUAD split found; using sha1-hash 70/15/15 fallback")
        return {title: _hash_split(title, seed) for title in titles}

    train_pool = sorted({t.strip() for t in official["train"]})
    test_titles = {t.strip() for t in official["test"]}
    n_dev = int(round(len(train_pool) * dev_fraction))
    dev_titles = set(random.Random(seed).sample(train_pool, n_dev))
    train_titles = set(train_pool)

    splits: dict[str, Split] = {}
    missing = []
    for title in titles:
        key = title.strip()
        if key in test_titles:
            splits[title] = "test"
        elif key in dev_titles:
            splits[title] = "dev"
        elif key in train_titles:
            splits[title] = "train"
        else:
            missing.append(title)
    if missing:
        raise ValueError(
            f"{len(missing)} titles absent from the official split, e.g. {missing[0]!r}")

    counts = collections.Counter(splits.values())
    logger.info("split counts: %s", dict(counts))
    expected_dev = (counts["train"] + counts["dev"]) * dev_fraction
    if counts["dev"] < 0.5 * expected_dev:
        logger.warning(
            "only %d dev titles among %d loaded official-train contracts (~%.1f expected): dev "
            "is sampled from all %d official train titles so splits do not depend on the "
            "limit; limited runs may have few or no dev queries",
            counts["dev"], counts["train"] + counts["dev"], expected_dev, len(train_pool))
    return splits
