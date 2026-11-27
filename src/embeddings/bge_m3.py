"""BGE-M3 dense + learned sparse embeddings with plain transformers (spec section 3).

Follows the algorithm verified against the model card in docs/RESEARCH.md section 2:
dense = CLS hidden state cast to float32 and L2-normalized; sparse = relu(sparse_linear(
last_hidden_state)) with the tokenizer's cls/eos/pad/unk ids removed, MAX weight per
repeated token id, only positive weights kept. Queries and passages share the encoder
(no instruction prefix); only their max_length differs.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.embeddings.types import EmbeddingOutput, SparseVector

SPARSE_HEAD_FILE = "sparse_linear.pt"


def resolve_device(device: str) -> str:
    """``"auto"`` -> mps > cuda > cpu; any explicit device is returned unchanged."""
    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BGEM3Embedder:
    """Encodes texts into BGE-M3 dense and sparse vectors from a single forward pass.

    ``model``, ``tokenizer`` and ``sparse_linear`` may be injected (tests); anything not
    injected is loaded on first use, from a local model directory if ``model_name`` is one,
    otherwise from the Hugging Face cache. fp16 is used only off-CPU.
    """

    def __init__(self, model_name: str, device: str = "auto", use_fp16: bool = True,
                 batch_size: int = 16, max_length_passage: int = 1024,
                 max_length_query: int = 256, model: Any = None, tokenizer: Any = None,
                 sparse_linear: torch.nn.Module | None = None) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model_name = model_name
        self.device = resolve_device(device)
        on_cpu = torch.device(self.device).type == "cpu"
        self.dtype = torch.float16 if use_fp16 and not on_cpu else torch.float32
        self.batch_size = batch_size
        self.max_length_passage = max_length_passage
        self.max_length_query = max_length_query
        self._model = model
        self._tokenizer = tokenizer
        self._sparse_linear = sparse_linear
        self._special_ids = np.zeros(0, dtype=np.int64)
        self._ready = False

    @property
    def dim(self) -> int:
        """Dense dimension (hidden size); reads only the config if the model is not loaded."""
        if self._model is not None:
            return int(self._model.config.hidden_size)
        from transformers import AutoConfig

        return int(AutoConfig.from_pretrained(self.model_name).hidden_size)

    @property
    def fingerprint(self) -> dict[str, int | str]:
        """Settings that change passage vectors but not the cache key (``EmbeddingCache``)."""
        return {"max_length_passage": self.max_length_passage,
                "dtype": str(self.dtype).removeprefix("torch.")}

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> EmbeddingOutput:
        return self._encode(texts, self.max_length_passage, show_progress)

    def encode_queries(self, texts: list[str]) -> EmbeddingOutput:
        return self._encode(texts, self.max_length_query, show_progress=False)

    def _load(self) -> None:
        if self._ready:
            return
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._model is None:
            from transformers import AutoModel

            self._model = AutoModel.from_pretrained(self.model_name, dtype=self.dtype)
        self._model.to(self.device).eval()
        if self._sparse_linear is None:
            self._sparse_linear = self._load_sparse_linear()
        self._sparse_linear.to(device=self.device, dtype=self._model.dtype).eval()
        tok = self._tokenizer
        special = {tok.cls_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id}
        self._special_ids = np.array(sorted(i for i in special if i is not None), dtype=np.int64)
        self._ready = True

    def _load_sparse_linear(self) -> torch.nn.Linear:
        local_dir = Path(self.model_name)
        if local_dir.is_dir():
            path = str(local_dir / SPARSE_HEAD_FILE)
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(self.model_name, SPARSE_HEAD_FILE)
        linear = torch.nn.Linear(self._model.config.hidden_size, 1, dtype=self.dtype)
        linear.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return linear

    def _encode(self, texts: list[str], max_length: int, show_progress: bool) -> EmbeddingOutput:
        if isinstance(texts, str):
            raise TypeError("texts must be a list of strings, not a single string")
        if not texts:
            return EmbeddingOutput(np.zeros((0, self.dim), dtype=np.float32), [])
        self._load()
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        dense = np.empty((len(texts), self.dim), dtype=np.float32)
        sparse: dict[int, SparseVector] = {}
        with tqdm(total=len(texts), disable=not show_progress, desc="bge-m3", unit="text") as bar:
            for start in range(0, len(order), self.batch_size):
                positions = order[start:start + self.batch_size]
                batch_dense, batch_sparse = self._encode_batch(
                    [texts[i] for i in positions], max_length)
                dense[positions] = batch_dense
                sparse.update(zip(positions, batch_sparse, strict=True))
                bar.update(len(positions))
        return EmbeddingOutput(dense, [sparse[i] for i in range(len(texts))])

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str],
                      max_length: int) -> tuple[np.ndarray, list[SparseVector]]:
        enc = self._tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                              return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        hidden = self._model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1)
        weights = torch.relu(self._sparse_linear(hidden)).squeeze(-1).float()
        ids_np = input_ids.cpu().numpy()
        mask_np = attention_mask.cpu().numpy().astype(bool)
        weights_np = weights.cpu().numpy()
        sparse = [self._sparse_vector(ids_np[r], weights_np[r], mask_np[r])
                  for r in range(len(texts))]
        return dense.cpu().numpy(), sparse

    def _sparse_vector(self, token_ids: np.ndarray, weights: np.ndarray,
                       mask: np.ndarray) -> SparseVector:
        keep = mask & (weights > 0) & ~np.isin(token_ids, self._special_ids)
        ids, inverse = np.unique(token_ids[keep], return_inverse=True)
        best = np.zeros(len(ids), dtype=np.float32)
        np.maximum.at(best, inverse, weights[keep])
        return SparseVector(ids.tolist(), best.tolist())
