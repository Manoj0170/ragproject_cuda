"""Resumable on-disk cache of BGE-M3 embeddings (spec section 3).

Layout under ``root/{model_slug}/{strategy_slug}/``:

- ``shard_{id:06d}.npy``   float32 dense rows, one per entry
- ``shard_{id:06d}.jsonl`` one ``{"key", "dense", "indices", "values"}`` line per entry, same
  order; ``dense`` is a digest of that entry's dense row
- ``index.json``           format, model, strategy, encoder fingerprint, dim, and per shard its
  keys and file sizes

Every file is written under a temporary name and renamed into place, and ``index.json`` is
written last: it is the commit point, so shards it does not list are ignored. Shard ids are
never reused (a new id is above every id in the index or on disk), so the files of a listed
shard are never overwritten. An entry is returned only if its jsonl line carries its key and
the digest of its dense row, so mismatched or corrupted files give misses, never foreign
vectors. A listed shard whose files changed size keeps only its leading entries that verify,
and a listed entry that fails verification on read is forgotten so ``put_many`` stores it
again. One writer per directory at a time.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as npy_format

from src.embeddings.types import SparseVector
from src.utils.hashing import sha256_text

INDEX_FILE = "index.json"
FORMAT_VERSION = 2
Entry = tuple[np.ndarray, SparseVector]

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SHARD_FILE_RE = re.compile(r"shard_(\d+)\.(?:npy|jsonl)")
_NPY_HEADER_READERS = {(1, 0): npy_format.read_array_header_1_0,
                       (2, 0): npy_format.read_array_header_2_0}


def cache_key(model_name: str, text: str) -> str:
    """sha256 of ``model_name + "\\n" + embedded_text``."""
    return sha256_text(f"{model_name}\n{text}")


def slugify(name: str) -> str:
    """Filesystem-safe directory name, e.g. ``"BAAI/bge-m3"`` -> ``"BAAI_bge-m3"``."""
    slug = _SLUG_RE.sub("_", name).strip("_.")
    if not slug:
        raise ValueError(f"cannot build a directory name from {name!r}")
    return slug


class EmbeddingCache:
    """Dense + sparse embeddings keyed by :func:`cache_key`, persisted in immutable shards.

    ``fingerprint`` is a JSON-serializable dict of encoder settings that change the vectors
    without changing the key (e.g. ``BGEM3Embedder.fingerprint``). It is stored in the index,
    and opening an existing cache with a different fingerprint raises ``ValueError``.
    """

    def __init__(self, root: str | Path, model_name: str, strategy: str,
                 shard_size: int = 4096, fingerprint: Mapping[str, Any] | None = None) -> None:
        if shard_size < 1:
            raise ValueError("shard_size must be >= 1")
        self.model_name = model_name
        self.strategy = strategy
        self.shard_size = shard_size
        self.fingerprint: dict[str, Any] = json.loads(json.dumps(dict(fingerprint or {})))
        self.directory = Path(root) / slugify(model_name) / slugify(strategy)
        self.dim: int | None = None
        self._shards: list[dict[str, Any]] = []
        self._locations: dict[str, tuple[int, int]] = {}
        listed_ids = self._load_index()
        self._next_id = 1 + max([*listed_ids, *self._ids_on_disk()], default=-1)

    def key(self, text: str) -> str:
        """Cache key of an embedded text for this cache's model."""
        return cache_key(self.model_name, text)

    def __len__(self) -> int:
        return len(self._locations)

    def __contains__(self, key: object) -> bool:
        return key in self._locations

    def get_many(self, keys: Iterable[str]) -> dict[str, Entry]:
        """Cached ``(dense float32 (dim,), SparseVector)`` for the keys present; misses omitted.

        A listed key whose entry cannot be read back intact is forgotten, so the next
        :meth:`put_many` stores it again.
        """
        wanted: dict[int, dict[int, str]] = {}
        for key in keys:
            location = self._locations.get(key)
            if location is not None:
                shard_pos, row = location
                wanted.setdefault(shard_pos, {})[row] = key
        found: dict[str, Entry] = {}
        for shard_pos, rows in wanted.items():
            found.update(self._read_rows(self._shards[shard_pos]["id"], rows))
            for key in rows.values():
                if key not in found:
                    del self._locations[key]
        return found

    def put_many(self, items: Mapping[str, Entry]) -> None:
        """Persist the entries whose keys are not cached yet and commit the index.

        Every entry is validated before anything is written, and the in-memory view changes
        only once the index is committed.
        """
        dim = self.dim
        new: list[tuple[str, np.ndarray, str]] = []
        for key, (dense, sparse) in items.items():
            if key in self._locations:
                continue
            vector = np.asarray(dense, dtype=np.float32)
            size = vector.shape[0] if vector.ndim == 1 else 0
            if size < 1 or (dim is not None and size != dim):
                expected = "a non-empty 1-D vector" if dim is None else f"shape ({dim},)"
                raise ValueError(f"dense vector for {key!r} has shape {vector.shape}, "
                                 f"expected {expected}")
            if not isinstance(sparse, SparseVector):
                raise TypeError(f"sparse vector for {key!r} is {type(sparse).__name__}, "
                                f"expected SparseVector")
            dim = size
            new.append((key, vector, _encode_line(key, vector, sparse)))
        if not new:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        records = []
        for start in range(0, len(new), self.shard_size):
            shard_id = self._next_id
            self._next_id += 1  # consumed even if the write fails: ids are never reused
            records.append(self._write_shard(shard_id, new[start:start + self.shard_size]))
        self._write_index([*self._shards, *records], dim)
        self.dim = dim
        for record in records:
            self._add_shard(record)

    def _paths(self, shard_id: int) -> tuple[Path, Path]:
        stem = self.directory / f"shard_{shard_id:06d}"
        return stem.with_suffix(".npy"), stem.with_suffix(".jsonl")

    def _add_shard(self, record: dict[str, Any]) -> None:
        position = len(self._shards)
        self._shards.append(record)
        for row, key in enumerate(record["keys"]):
            self._locations[key] = (position, row)

    def _ids_on_disk(self) -> list[int]:
        if not self.directory.is_dir():
            return []
        return [int(match.group(1)) for path in self.directory.iterdir()
                if (match := _SHARD_FILE_RE.fullmatch(path.name))]

    def _load_index(self) -> list[int]:
        """Load the committed index; returns every shard id it lists (usable or not)."""
        path = self.directory / INDEX_FILE
        if not path.exists():
            return []
        try:
            index = json.loads(path.read_text(encoding="utf-8"))
            header = (index["format_version"], index["model_name"], index["strategy"],
                      index.get("fingerprint"))
            dim = int(index["dim"])
            records = [{"id": int(r["id"]), "keys": list(r["keys"]),
                        "dense_bytes": int(r["dense_bytes"]),
                        "sparse_bytes": int(r["sparse_bytes"])} for r in index["shards"]]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"unreadable embedding cache index {path}; delete "
                             f"{self.directory} to rebuild it") from exc
        expected = (FORMAT_VERSION, self.model_name, self.strategy, self.fingerprint)
        if header != expected:
            raise ValueError(f"embedding cache {self.directory} was built for (format, model, "
                             f"strategy, fingerprint) {header!r}, not {expected!r}; delete it "
                             f"to rebuild")
        self.dim = dim
        for record in records:
            if self._sizes(record["id"]) != (record["dense_bytes"], record["sparse_bytes"]):
                record = self._salvage(record)
            if record["keys"]:
                self._add_shard(record)
        return [record["id"] for record in records]

    def _sizes(self, shard_id: int) -> tuple[int, int]:
        """(dense, sparse) file sizes in bytes; -1 for a missing file."""
        npy_path, jsonl_path = self._paths(shard_id)
        return _file_size(npy_path), _file_size(jsonl_path)

    def _salvage(self, record: dict[str, Any]) -> dict[str, Any]:
        """Keep the leading entries that still verify of a shard whose files changed size."""
        npy_path, jsonl_path = self._paths(record["id"])
        keys = record["keys"]
        dense = _read_dense(npy_path, self.dim, len(keys))
        valid = 0
        if jsonl_path.exists():
            with open(jsonl_path, encoding="utf-8", errors="replace") as f:
                for line, key, row in zip(f, keys, dense, strict=False):
                    if _parse_line(line, key, row) is None:
                        break
                    valid += 1
        dense_bytes, sparse_bytes = self._sizes(record["id"])
        return {"id": record["id"], "keys": keys[:valid], "dense_bytes": dense_bytes,
                "sparse_bytes": sparse_bytes}

    def _read_rows(self, shard_id: int, rows: dict[int, str]) -> dict[str, Entry]:
        npy_path, jsonl_path = self._paths(shard_id)
        dense = _read_dense(npy_path, self.dim, max(rows) + 1)
        found: dict[str, Entry] = {}
        if not jsonl_path.exists():
            return found
        with open(jsonl_path, encoding="utf-8", errors="replace") as f:
            for row, line in enumerate(itertools.islice(f, len(dense))):
                key = rows.get(row)
                sparse = None if key is None else _parse_line(line, key, dense[row])
                if sparse is not None:
                    found[key] = (dense[row].copy(), sparse)
        return found

    def _write_shard(self, shard_id: int,
                     entries: list[tuple[str, np.ndarray, str]]) -> dict[str, Any]:
        npy_path, jsonl_path = self._paths(shard_id)
        buffer = io.BytesIO()
        np.save(buffer, np.stack([dense for _, dense, _ in entries]))
        dense_bytes = _atomic_write(npy_path, buffer.getvalue())
        sparse_bytes = _atomic_write(jsonl_path,
                                     "".join(line for _, _, line in entries).encode("utf-8"))
        return {"id": shard_id, "keys": [key for key, _, _ in entries],
                "dense_bytes": dense_bytes, "sparse_bytes": sparse_bytes}

    def _write_index(self, shards: list[dict[str, Any]], dim: int) -> None:
        index = {"format_version": FORMAT_VERSION, "model_name": self.model_name,
                 "strategy": self.strategy, "fingerprint": self.fingerprint, "dim": dim,
                 "shards": shards}
        _atomic_write(self.directory / INDEX_FILE, json.dumps(index).encode("utf-8"))


def _atomic_write(path: Path, data: bytes) -> int:
    """Write ``data`` to a temporary sibling, fsync, then rename over ``path``."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return len(data)


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else -1


def _digest(dense: np.ndarray) -> str:
    """Short content digest of one float32 dense row."""
    return hashlib.blake2b(np.asarray(dense, dtype=np.float32).tobytes(),
                           digest_size=8).hexdigest()


def _encode_line(key: str, dense: np.ndarray, sparse: SparseVector) -> str:
    return json.dumps({"key": key, "dense": _digest(dense),
                       "indices": [int(i) for i in sparse.indices],
                       "values": [float(w) for w in sparse.values]},
                      separators=(",", ":")) + "\n"


def _read_dense(path: Path, dim: int | None, max_rows: int) -> np.ndarray:
    """Up to ``max_rows`` complete float32 rows of a dense shard; tolerates a truncated tail."""
    empty = np.zeros((0, dim or 0), dtype=np.float32)
    if dim is None:
        return empty
    try:
        with open(path, "rb") as f:
            reader = _NPY_HEADER_READERS.get(npy_format.read_magic(f))
            if reader is None:
                return empty
            shape, fortran_order, dtype = reader(f)
            if dtype != np.float32 or fortran_order or len(shape) != 2 or shape[1] != dim:
                return empty
            data = f.read(max_rows * dim * dtype.itemsize)
    except (OSError, ValueError):
        return empty
    rows = len(data) // (dim * dtype.itemsize)
    return np.frombuffer(data, dtype=np.float32, count=rows * dim).reshape(rows, dim)


def _parse_line(line: str, key: str, dense: np.ndarray) -> SparseVector | None:
    """The sparse vector of a jsonl line if it is valid and belongs to ``key`` and ``dense``."""
    try:
        record = json.loads(line)
        if record["key"] != key or record["dense"] != _digest(dense):
            return None
        return SparseVector([int(i) for i in record["indices"]],
                            [float(w) for w in record["values"]])
    except (ValueError, KeyError, TypeError):
        return None
