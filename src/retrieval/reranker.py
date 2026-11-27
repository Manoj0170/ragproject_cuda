"""Cross-encoder reranking with BAAI/bge-reranker-v2-m3 (spec section 5, RESEARCH section 3).

Plain transformers: ``AutoModelForSequenceClassification`` (fp16 off-CPU), raw logits as
scores. The query is capped at ``query_max_fraction * max_length`` tokens, then each
(query, passage) pair is truncated on the passage side to ``max_length`` total tokens.

The passage is the chunk text, by default prefixed with the same leakage-safe contextual
header used for embedding (``indexer.embedded_text``: contract display name + chunker
section title). Without it, same-category clauses from different contracts are
indistinguishable to the cross-encoder even when the question names the contract. The
reranker never sees annotations.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from src.data.schemas import RetrievedChunk
from src.embeddings.bge_m3 import resolve_device
from src.utils.hashing import sha256_text
from src.utils.io import ensure_dir
from src.vectorstore.indexer import embedded_text

CACHE_FILENAME = "rerank_scores.jsonl"


def rerank_cache_key(model_id: str, query: str, chunk_id: str, text: str) -> str:
    """sha256(model_id|query|chunk_id|sha256(text)); ``text`` is the passage actually scored."""
    return sha256_text("|".join((model_id, query, chunk_id, sha256_text(text))))


class RerankCache:
    """Append-only JSONL store of reranker scores (one ``{"key", "score"}`` line per pair)."""

    def __init__(self, cache_dir: str | Path):
        self.path = Path(cache_dir) / CACHE_FILENAME
        self.hits = 0
        self.misses = 0
        self._scores = self._load()

    def _load(self) -> dict[str, float]:
        scores: dict[str, float] = {}
        if not self.path.exists():
            return scores
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    scores[row["key"]] = float(row["score"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue  # blank or torn line from an interrupted run
        return scores

    def get(self, key: str) -> float | None:
        score = self._scores.get(key)
        if score is None:
            self.misses += 1
        else:
            self.hits += 1
        return score

    def put(self, key: str, score: float) -> None:
        self.put_many({key: score})

    def put_many(self, items: dict[str, float]) -> None:
        if not items:
            return
        ensure_dir(self.path.parent)
        lines = "".join(json.dumps({"key": key, "score": float(score)}) + "\n"
                        for key, score in items.items())
        with open(self.path, "a+b") as f:
            # A torn last line (interrupted write) must not swallow the first new record.
            if f.seek(0, 2) > 0:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    lines = "\n" + lines
            f.write(lines.encode("utf-8"))
        self._scores.update({key: float(score) for key, score in items.items()})

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._scores)}


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a sequence-classification cross-encoder.

    ``contextual_header`` must match the index's ``indexing.contextual_header`` so the
    reranker sees the same contract/section context as the embedder. ``model``/``tokenizer``
    may be injected (used as-is, e.g. fakes in tests); otherwise they are loaded lazily on
    first use. ``cache`` (optional) is consulted by ``rerank``.
    """

    def __init__(self, model_name: str, device: str = "auto", max_length: int = 1024,
                 batch_size: int = 8, use_fp16: bool = True, query_max_fraction: float = 0.75,
                 contextual_header: bool = True, cache: RerankCache | None = None,
                 model: Any = None, tokenizer: Any = None):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not 0 < query_max_fraction < 1:
            raise ValueError(f"query_max_fraction must be in (0, 1), got {query_max_fraction}")
        self.model_name = model_name
        self.device = resolve_device(device)
        self.dtype = torch.float16 if use_fp16 and self.device != "cpu" else torch.float32
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_max_tokens = int(max_length * query_max_fraction)
        self.contextual_header = contextual_header
        self.cache = cache
        self._model = model
        self._tokenizer = tokenizer
        # Everything that changes scores is part of the cache identity: truncation, dtype
        # (fp16 vs fp32 logits differ by ~0.002) and device kernels. The passage text (with
        # or without header) is hashed into each key.
        dtype_name = str(self.dtype).removeprefix("torch.")
        self.cache_model_id = (f"{model_name}@max_length={max_length},"
                               f"query_max_tokens={self.query_max_tokens},"
                               f"dtype={dtype_name},device={self.device}")

    def _load(self) -> tuple[Any, Any]:
        if self._tokenizer is None or self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self._model is None:
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, dtype=self.dtype)
                self._model = model.to(self.device).eval()
        return self._tokenizer, self._model

    def passage_text(self, chunk: RetrievedChunk) -> str:
        """The passage scored for ``chunk`` (optionally header + raw text, as embedded)."""
        return embedded_text(chunk, self.contextual_header)

    def cap_query(self, query: str) -> str:
        """Cut ``query`` after its first ``query_max_tokens`` tokens (text kept verbatim)."""
        tokenizer, _ = self._load()
        offsets = tokenizer(query, add_special_tokens=False, truncation=True,
                            max_length=self.query_max_tokens,
                            return_offsets_mapping=True)["offset_mapping"]
        if len(offsets) < self.query_max_tokens:
            return query
        return query[:offsets[-1][1]]

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Raw relevance logits for passages ``texts`` against ``query``, in input order."""
        if not texts:
            return []
        tokenizer, model = self._load()
        capped = self.cap_query(query)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        scores = [0.0] * len(texts)
        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                inputs = tokenizer([capped] * len(idx), [texts[i] for i in idx], padding=True,
                                   truncation="only_second", max_length=self.max_length,
                                   return_tensors="pt")
                inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
                logits = model(**inputs).logits.view(-1).float().cpu().tolist()
                for i, value in zip(idx, logits, strict=True):
                    scores[i] = value
        if not all(math.isfinite(value) for value in scores):
            raise RuntimeError(f"reranker {self.model_name} produced non-finite scores")
        return scores

    def rerank(self, query: str, chunks: list[RetrievedChunk],
               top_k: int) -> list[RetrievedChunk]:
        """Copies of the best ``top_k`` chunks by score, with ``rerank_score``/``rerank_rank``.

        Each chunk is scored as ``passage_text(chunk)``. The sort is stable: equal scores keep
        their input (candidate) order.
        """
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        scores = self._scores_for(query, chunks)
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])
        return [chunks[i].model_copy(update={"rerank_score": scores[i], "rerank_rank": rank},
                                     deep=True)
                for rank, i in enumerate(order[:top_k], start=1)]

    def _scores_for(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        passages = [self.passage_text(chunk) for chunk in chunks]
        if self.cache is None:
            return self.score(query, passages)
        keys = [rerank_cache_key(self.cache_model_id, query, chunk.chunk_id, passage)
                for chunk, passage in zip(chunks, passages, strict=True)]
        scores: dict[int, float] = {}
        missing: list[int] = []
        for i, key in enumerate(keys):
            cached = self.cache.get(key)
            if cached is None:
                missing.append(i)
            else:
                scores[i] = cached
        if missing:
            fresh = self.score(query, [passages[i] for i in missing])
            self.cache.put_many({keys[i]: value for i, value in zip(missing, fresh, strict=True)})
            scores.update(zip(missing, fresh, strict=True))
        return [scores[i] for i in range(len(chunks))]
