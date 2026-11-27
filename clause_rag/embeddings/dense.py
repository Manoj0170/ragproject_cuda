"""Dense semantic embeddings with BGE."""

import numpy as np

from clause_rag.config import settings


class DenseEmbedder:
    def __init__(self, model_name: str = settings.DENSE_MODEL,
                 device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        try:
            self.dim = self.model.get_sentence_embedding_dimension()
        except Exception:
            self.dim = settings.DENSE_DIM

    def embed_documents(self, texts: list[str],
                        batch_size: int = settings.DENSE_BATCH,
                        show_progress: bool = False) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size,
                                 normalize_embeddings=True,
                                 show_progress_bar=show_progress,
                                 convert_to_numpy=True)

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode(settings.QUERY_INSTRUCTION + query,
                                 normalize_embeddings=True,
                                 convert_to_numpy=True)
