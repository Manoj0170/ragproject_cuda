"""Central configuration, overridable via environment variables."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # pragma: no cover
    pass


def _i(k, d): return int(os.getenv(k, str(d)))
def _f(k, d): return float(os.getenv(k, str(d)))
def _b(k, d): return os.getenv(k, str(d)).lower() in {"1", "true", "yes"}


class Settings:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"
    PROCESSED_DIR = DATA_DIR / "clause_rag"
    CUAD_JSON = Path(os.getenv("CUAD_JSON", str(RAW_DIR / "CUAD_v1" / "CUAD_v1.json")))
    BM25_MODEL_PATH = PROCESSED_DIR / "bm25_model.json"
    CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
    GOLDEN_PATH = PROCESSED_DIR / "golden.jsonl"

    CONTRACT_LIMIT = _i("CONTRACT_LIMIT", 510)
    RANDOM_SEED = _i("RANDOM_SEED", 42)

    # Chunking
    CHUNK_TARGET = _i("CHUNK_TARGET", 900)
    CHUNK_OVERLAP = _i("CHUNK_OVERLAP", 150)
    CHUNK_MIN = _i("CHUNK_MIN", 150)
    CLAUSE_MAX = _i("CLAUSE_MAX", 1800)

    # Dense (BGE)
    DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-base-en-v1.5")
    DENSE_DIM = _i("DENSE_DIM", 768)
    DENSE_BATCH = _i("DENSE_BATCH", 32)
    QUERY_INSTRUCTION = os.getenv(
        "QUERY_INSTRUCTION",
        "Represent this sentence for searching relevant passages: ",
    )

    # Reranker
    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large")

    # Qdrant
    QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT = _i("QDRANT_PORT", 6333)
    COLLECTION = os.getenv("QDRANT_COLLECTION", "clause_rag")
    DENSE_VECTOR = "dense"
    SPARSE_VECTOR = "sparse"

    # Retrieval
    # NOTE: widening the pool to 50/50/60 measurably HURT ranking (hit@1
    # 0.378 -> 0.267) because the cross-encoder degrades with more candidates.
    # Keep the pool narrow; see data/reports/ablation.json.
    TOP_K_DENSE = _i("TOP_K_DENSE", 20)
    TOP_K_SPARSE = _i("TOP_K_SPARSE", 20)
    TOP_K_FUSED = _i("TOP_K_FUSED", 30)
    TOP_K_RERANK = _i("TOP_K_RERANK", 5)
    RRF_K = _i("RRF_K", 60)

    # BM25
    BM25_K1 = _f("BM25_K1", 1.5)
    BM25_B = _f("BM25_B", 0.75)

    @classmethod
    def ensure_dirs(cls):
        cls.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        cls.RAW_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
