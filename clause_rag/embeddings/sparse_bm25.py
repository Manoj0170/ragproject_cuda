"""Real vocabulary-based BM25 sparse encoder for Qdrant sparse vectors."""
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from clause_rag.config import settings

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "will", "with", "shall",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class BM25Encoder:
    def __init__(self, vocab: dict[str, int] | None = None,
                 idf: dict[str, float] | None = None, avgdl: float = 0.0,
                 k1: float = settings.BM25_K1, b: float = settings.BM25_B):
        self.vocab = vocab or {}
        self.idf = idf or {}
        self.avgdl = avgdl
        self.k1 = k1
        self.b = b

    @classmethod
    def fit(cls, texts: Iterable[str], k1: float = settings.BM25_K1,
            b: float = settings.BM25_B) -> "BM25Encoder":
        df: Counter = Counter()
        n_docs = 0
        total_len = 0
        for text in texts:
            toks = tokenize(text)
            n_docs += 1
            total_len += len(toks)
            df.update(set(toks))
        avgdl = total_len / n_docs if n_docs else 0.0
        vocab = {t: i for i, t in enumerate(sorted(df))}
        idf = {t: math.log(1 + (n_docs - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return cls(vocab=vocab, idf=idf, avgdl=avgdl, k1=k1, b=b)

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        toks = tokenize(text)
        if not toks or self.avgdl == 0:
            return [], []
        counts = Counter(toks)
        dl = len(toks)
        norm = 1 - self.b + self.b * dl / self.avgdl
        w: dict[int, float] = {}
        for term, tf in counts.items():
            idx = self.vocab.get(term)
            idf = self.idf.get(term)
            if idx is None or idf is None:
                continue
            w[idx] = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * norm)
        return self._sparse(w)

    def encode_query(self, query: str) -> tuple[list[int], list[float]]:
        toks = tokenize(query)
        if not toks:
            return [], []
        counts = Counter(toks)
        w: dict[int, float] = {}
        for term, tf in counts.items():
            idx = self.vocab.get(term)
            idf = self.idf.get(term, 0.0)
            if idx is None or idf <= 0:
                continue
            w[idx] = idf * tf
        return self._sparse(w)

    @staticmethod
    def _sparse(w: dict[int, float]) -> tuple[list[int], list[float]]:
        items = sorted((i, v) for i, v in w.items() if v > 0)
        return [i for i, _ in items], [v for _, v in items]

    def save(self, path: Path | None = None) -> None:
        path = path or settings.BM25_MODEL_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "idf": self.idf, "avgdl": self.avgdl,
                       "k1": self.k1, "b": self.b}, f)

    @classmethod
    def load(cls, path: Path | None = None) -> "BM25Encoder":
        path = path or settings.BM25_MODEL_PATH
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(vocab=d["vocab"], idf=d["idf"], avgdl=d["avgdl"],
                   k1=d.get("k1", settings.BM25_K1), b=d.get("b", settings.BM25_B))
