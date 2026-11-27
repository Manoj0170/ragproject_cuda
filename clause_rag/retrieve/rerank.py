"""Cross-encoder reranking with BAAI/bge-reranker-large."""

from clause_rag.config import settings
from clause_rag.schemas import RetrievedChunk


class Reranker:
    def __init__(self, model_name: str = settings.RERANKER_MODEL,
                 device: str | None = None):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, chunks: list[RetrievedChunk],
               top_k: int = settings.TOP_K_RERANK) -> list[RetrievedChunk]:
        if not chunks:
            return []
        scores = self.model.predict([[query, c.text] for c in chunks])
        for chunk, score in zip(chunks, scores):
            chunk.rerank_score = float(score)
        return sorted(chunks, key=lambda c: c.rerank_score or 0.0,
                      reverse=True)[:top_k]
