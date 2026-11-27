# CUAD Hybrid RAG — Implementation Spec (source of truth for builders)

This spec turns the project plan into exact interfaces. Shared data contracts are in
`src/data/schemas.py` (DO NOT change field names without updating every consumer).
Configuration is `src/config.py` + `configs/*.yaml`. Verified external API facts
(DeepSeek, BGE-M3, reranker, Qdrant, CUAD split) are in `docs/RESEARCH.md`.

Python: run everything with `/Users/manojkumarsaka/miniconda3/bin/python` (3.13).
Imports are absolute from the project root: `from src.data.schemas import Chunk`.
Tests: `/Users/manojkumarsaka/miniconda3/bin/python -m pytest tests -q`.

---------------------------------------------------------------------------------
## 0. Hard rules (leakage prevention) — violating any of these is a bug

CUAD annotations are ground truth. They are used ONLY by the evaluation side.
During preprocessing their offsets may be remapped and their spans mapped onto chunk
ids so retrieval can be scored. They never influence document embeddings, Qdrant
retrieval, RRF ranking, reranker scoring, or answer generation.

DO NOT:
- embed CUAD answers, or embed annotation questions into the document index
- put clause categories / labels into any embedded text or Qdrant payload
- store gold_answer, category, is_relevant, answer_start/answer_end, split, or any
  relevance field in Qdrant payloads (only `schemas.ALLOWED_PAYLOAD_KEYS`)
- filter retrieval to the known gold document in the MAIN (global) evaluation
  (contract-scoped filtering is allowed only in the explicit `scope="contract"` diagnostic)
- use gold chunk ids during retrieval
- let DeepSeek see ground truth during GENERATION (the judge may see it)
- compute metrics before retrieval for that query is complete
- silently rewrite annotation answers or discard offset mappings
- hardcode model names outside configs (pass them in from config)
- report fabricated numbers — every number comes from a real run's output files

The contextual header used for embedding (`Contract: {display_name}\nSection:
{section_title}\n\n{text}`) is allowed: it is derived only from the CUAD title
(filename) and chunker-detected headings, never from annotations. Payload `text`
stays the raw chunk text.

---------------------------------------------------------------------------------
## 1. src/data

### cuad_loader.py
```python
def make_document_id(title: str) -> str
    # deterministic slug: lowercase, non-alnum -> "_", collapse "_", strip, max 80 chars,
    # plus "_" + first 8 hex of sha1(title) to guarantee uniqueness.
def make_display_name(title: str) -> str
    # "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT" -> "LIMEENERGYCO Distributor Agreement"
    # heuristic: company = text before first "_" followed by a digit; agreement = text after
    # the last "EX-..." token (title-cased). Fall back to the title with "_" -> " ".
def load_cuad_json(path) -> list[dict]           # raw SQuAD "data" entries
def load_contracts(path, normalizer, limit=None) -> list[ContractDocument]
    # raw_text = paragraphs[0]["context"]; normalized via normalizer; NO annotations.
```

### normalizer.py  (offset-preserving, conservative)
```python
@dataclass
class NormalizationResult:
    text: str
    original_to_normalized: list[int]   # len == len(raw)+1
    normalized_to_original: list[int]   # len == len(text)+1, monotone non-decreasing

class TextNormalizer:
    def __init__(self, collapse_spaces=True, collapse_blank_lines=True,
                 normalize_unicode_whitespace=True, normalize_quotes=True,
                 strip_trailing_line_spaces=True)
    def normalize(self, raw: str) -> NormalizationResult
```
Rules (in one left-to-right pass that records, for every output char, its source index):
CRLF and lone CR -> LF; tab and unicode whitespace (NBSP,  -​, 　,
﻿) -> space; control chars except \n removed; runs of spaces -> one space;
spaces immediately before a newline removed; 3+ consecutive newlines -> exactly 2;
curly quotes/apostrophes -> straight (1:1). Never lowercase, never remove punctuation.
Map semantics:
- `normalized_to_original[j]` = raw index of the source char of output char j; for a
  collapsed run keep the FIRST source index; final element = len(raw).
- `original_to_normalized[i]` = index of the first output char whose source index >= i
  (so deleted chars map to the next kept char); final element = len(text).

### offset_mapper.py
```python
def map_span(result: NormalizationResult, start: int, end: int) -> tuple[int, int]
    # normalized [ns, ne) = kept chars whose original index is in [start, end):
    # ns = original_to_normalized[start]; ne = original_to_normalized[end];
    # then shrink to strip leading/trailing whitespace inside the span. Guarantee ns <= ne.
def to_original_span(result, ns, ne) -> tuple[int, int]
```

### annotation_loader.py
```python
def load_annotations(cuad_entries, documents_by_title: dict[str, ContractDocument],
                     norm_results: dict[str, NormalizationResult]) -> list[AnnotationRecord]
    # one record per answer span; annotation_id = f"{qa_id}__{answer_index}".
    # alignment: if raw_text[s:s+len(t)] != t, search raw_text for t within +/-500 chars,
    # then globally; if found use that offset with alignment_note="realigned: ..."; if not
    # found keep original offsets, alignment_ok=False. Then map to normalized offsets.
def extract_category(question: str) -> str      # text inside first `related to "..."`
```

### splits.py
```python
def load_official_split(split_dir) -> dict[str, set[str]]   # {"train": titles, "test": titles}
def assign_splits(titles: list[str], official: dict | None, dev_fraction: float, seed: int)
        -> dict[str, Split]
    # test = official test titles; dev = seeded random dev_fraction of official train titles;
    # train = remaining. If official is None: deterministic sha1-hash fallback 70/15/15 and
    # the caller must record `split_source="hash_fallback"` in metadata.
```

---------------------------------------------------------------------------------
## 2. src/chunking

### chunk_utils.py
```python
class TokenCounter(Protocol):
    def count(self, text: str) -> int
    def token_spans(self, text: str) -> list[tuple[int, int]]   # char offsets per token
class HFTokenCounter:        # AutoTokenizer(model).__call__(..., return_offsets_mapping=True,
                             # add_special_tokens=False); cache tokenizer instance
class WhitespaceTokenCounter: # regex \S+ ; used by unit tests (no downloads)
def link_neighbors(chunks: list[Chunk]) -> list[Chunk]   # previous/next ids, chunk_index
def make_chunk_id(document_id: str, index: int) -> str   # f"{document_id}_chunk_{index:04d}"
```

### clause_chunker.py
```python
class ClauseChunker:
    def __init__(self, counter: TokenCounter, target_tokens=650, max_tokens=900,
                 overlap_tokens=100, min_tokens=80)
    def chunk(self, doc: ContractDocument) -> list[Chunk]
```
Algorithm:
1. Detect clause boundaries at line starts in `doc.normalized_text`: `Section 1`,
   `SECTION 1.2`, `ARTICLE IV`, numbered `1.` / `1.1` / `1.1.1`, lettered `(a)`,
   roman `(iv)`, and heading lines (short ALL-CAPS line, or short Title Case line
   ending without a period that is followed by a newline). Boundaries split the text
   into clause units (the preamble before the first boundary is a unit).
2. section_title for a unit = its heading line if it starts with one, else the
   nearest preceding heading.
3. Greedy packing: append consecutive units to the current chunk while
   `tokens(current + unit) <= target_tokens`; never exceed `max_tokens`. A unit with
   fewer than `min_tokens` is merged into its neighbour.
4. A unit larger than `max_tokens` is split by paragraphs (`\n\n`), and any paragraph
   still larger by sentences, and any sentence still larger by token windows. Pieces
   of ONE split unit overlap by ~`overlap_tokens` (snap to whitespace). No overlap
   across different clause units.
5. Invariants (tested): every `chunk.text == normalized_text[start_char:end_char]`
   (strip whitespace from edges by moving offsets, not by editing text);
   `token_count <= max_tokens`; chunks in document order; union of chunks covers all
   non-whitespace text; `chunking_strategy="clause"`; neighbours linked.

Clause-aware chunking is the ONLY strategy. Fixed-size chunking (chunker, index, CLI
flags, chunking ablation) was removed by the owner on 2026-09-13. Use
`schemas.CHUNKING_STRATEGY` ("clause") wherever a strategy name is needed for provenance
(artifact file names, embedding-cache directory, run metadata, `config.collection_name(cfg)`).

---------------------------------------------------------------------------------
## 3. src/embeddings  (see docs/RESEARCH.md for the verified BGE-M3 algorithm)

### sparse_utils.py
```python
@dataclass
class SparseVector:
    indices: list[int]; values: list[float]
def lexical_score(q: SparseVector, d: SparseVector) -> float     # dot product on shared ids
def to_qdrant(v: SparseVector) -> qdrant_client.models.SparseVector
def prune(v: SparseVector, top_k: int | None = None, min_weight: float = 0.0) -> SparseVector
```

### bge_m3.py
```python
@dataclass
class EmbeddingOutput:
    dense: np.ndarray            # (n, 1024) float32, L2-normalized
    sparse: list[SparseVector]
class BGEM3Embedder:
    def __init__(self, model_name: str, device: str = "auto", use_fp16: bool = True,
                 batch_size: int = 16, max_length_passage: int = 1024,
                 max_length_query: int = 256)
    def encode_passages(self, texts: list[str], show_progress=False) -> EmbeddingOutput
    def encode_queries(self, texts: list[str]) -> EmbeddingOutput
```
Transformers-only implementation (no FlagEmbedding). Lazy-load model on first use.
Sort by length for batching, restore input order. `device="auto"` -> mps > cuda > cpu.

### embedding_cache.py
```python
class EmbeddingCache:   # data/processed/embeddings/{model_slug}/{strategy}/
    def __init__(self, root: Path, model_name: str, strategy: str)
    def get_many(self, keys: list[str]) -> dict[str, tuple[np.ndarray, SparseVector]]
    def put_many(self, items: dict[str, tuple[np.ndarray, SparseVector]]) -> None
    # key = sha256(model_name + "\n" + embedded_text). Stored as dense .npy shards + sparse
    # .jsonl shards + index .json. Resumable: build_index skips cached keys.
```

---------------------------------------------------------------------------------
## 4. src/vectorstore

### qdrant_client.py
```python
def get_client(url: str | None, api_key: str | None = None, path: str | None = None)
        -> QdrantClient      # url=":memory:" -> in-process (tests)
```
### collection.py
```python
def create_collection(client, name, dense_dim=1024, dense_name="dense",
                      sparse_name="sparse", recreate=False) -> None
    # COSINE dense; sparse with modifier=None (bge-m3 weights are pre-weighted);
    # keyword payload index on "document_id" only.
def collection_exists(client, name) -> bool
```
### indexer.py
```python
def point_id(chunk_id: str) -> str      # uuid5(NAMESPACE_URL, chunk_id)
def embedded_text(chunk: Chunk, contextual_header: bool) -> str
def index_chunks(client, collection: str, chunks: list[Chunk], embedder: BGEM3Embedder,
                 cache: EmbeddingCache | None, contextual_header: bool, batch_size: int = 64,
                 dense_name="dense", sparse_name="sparse", show_progress=True) -> dict
    # asserts set(payload) <= ALLOWED_PAYLOAD_KEYS; returns stats {indexed, cached, embedded, seconds}
```

---------------------------------------------------------------------------------
## 5. src/retrieval

```python
# rrf.py
def reciprocal_rank_fusion(ranked_lists: dict[str, list[RetrievedChunk]], k: int = 60,
                           weights: dict[str, float] | None = None,
                           top_k: int | None = None) -> list[RetrievedChunk]
    # score(d) = sum_r w_r / (k + rank_r(d)); ties broken by best individual rank, then chunk_id.
    # carries dense_score/sparse_score/dense_rank/sparse_rank; sets rrf_score and rrf_rank.

# dense_retriever.py / sparse_retriever.py
class DenseRetriever:
    def __init__(self, client, collection, vector_name="dense")
    def search(self, query_dense: np.ndarray, top_k: int, document_id: str | None = None)
        -> list[RetrievedChunk]      # sets dense_score + dense_rank
class SparseRetriever:  # same with SparseVector, sets sparse_score + sparse_rank

# reranker.py
class CrossEncoderReranker:
    def __init__(self, model_name: str, device="auto", max_length=1024, batch_size=8,
                 use_fp16=True)
    def score(self, query: str, texts: list[str]) -> list[float]
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int)
        -> list[RetrievedChunk]      # sets rerank_score + rerank_rank, stable sort

# hybrid_retriever.py
class HybridRetriever:
    def __init__(self, embedder, client, collection, reranker=None, retrieval_cfg: dict = ...)
    def retrieve(self, question: str, mode: RetrievalMode = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult
```
`retrieve` embeds the query ONCE (dense+sparse), runs the needed searches, fuses
(hybrid), reranks the fused/leg candidates if requested, fills every trace list and
`latency_ms` (embedding, dense_search, sparse_search, fusion, reranking, total).
`scope="contract"` iff `document_id` is given. For mode dense/sparse with reranker,
rerank that leg's top `fused_top_k`.

---------------------------------------------------------------------------------
## 6. src/generation

```python
# llm_client.py
class LLMClient(ABC):
    model: str
    @abstractmethod
    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]   # (parsed_json, raw_text)
class LLMError(RuntimeError): ...
class MissingAPIKeyError(LLMError): ...

# deepseek_client.py
class DeepSeekClient(LLMClient):
    def __init__(self, api_key: str | None, model: str, base_url: str, timeout: float = 60,
                 max_retries: int = 4)
    # openai SDK; response_format={"type": "json_object"}; retry w/ exponential backoff on
    # 429/5xx/timeouts; raise MissingAPIKeyError lazily on first call if no key.

# prompts.py
ANSWER_SYSTEM_PROMPT, build_answer_prompt(question, chunks) -> str
CORRECTNESS_JUDGE_PROMPT, build_correctness_prompt(question, gold_answers, generated) -> str
FAITHFULNESS_JUDGE_PROMPT, build_faithfulness_prompt(question, generated, chunks) -> str
def assemble_context(chunks: list[RetrievedChunk]) -> str
    # "SOURCE 1\nchunk_id: ...\ndocument: {display_name} ({document_id})\nsection: ...\n\n{text}"

# answer_generator.py
class AnswerGenerator:
    def __init__(self, llm: LLMClient, max_context_chunks: int = 5, temperature=0.0,
                 max_tokens=800)
    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer
```
Answer JSON: `{"answer": str, "supported": bool, "source_chunk_ids": [str]}`.
Validation: keep only ids present in the provided chunks (others -> invalid_source_ids);
document_ids derived from valid sources; if `supported` is false, answer must say the
retrieved context is insufficient; parse failures -> supported=False + parse_error.
The generator NEVER receives annotations.

---------------------------------------------------------------------------------
## 7. src/evaluation

```python
# ground_truth.py
def build_queries(cuad_entries, documents_by_title, annotations, splits,
                  natural_templates: dict[str, str]) -> list[BenchmarkQuery]
def build_relevance(queries, annotations_by_id, chunks_by_document, strategy)
        -> list[ChunkRelevance]
    # relevant_chunk_ids: chunk overlaps span (max(cs,as) < min(ce,ae));
    # span_containing_chunk_ids: as >= cs and ae <= ce;
    # spans_split_across_chunks: some aligned span has no containing chunk.
def save_jsonl / load_jsonl helpers live in src/utils/io.py

# question_templates.py   (41 CUAD categories -> natural question; phrasing only)
NATURAL_QUESTIONS: dict[str, str]

# retrieval_metrics.py  (per query, then mean)
recall_at_k(retrieved_ids, relevant_ids, k) -> float        # 1 if any relevant in top-k (plan §24)
chunk_recall_at_k(retrieved_ids, relevant_ids, k) -> float  # |top-k ∩ relevant| / |relevant|
precision_at_k(retrieved_ids, relevant_ids, k) -> float
span_hit_at_k(retrieved_ids, span_containing_ids, k) -> float   # plan §25
document_hit_at_k(retrieved_doc_ids, gold_document_id, k) -> float  # plan §26
reciprocal_rank(retrieved_ids, relevant_ids) -> float       # plan §27
ndcg_at_k(retrieved_ids, relevant_ids, k) -> float           # binary relevance, plan §28
aggregate(per_query: list[dict]) -> dict                     # means + counts

# generation_metrics.py
normalize_answer(s) -> str        # SQuAD: lowercase, strip punctuation+articles, collapse ws
exact_match(pred, golds) -> float # max over golds
token_f1(pred, golds) -> float    # max over golds
semantic_similarity(pred, golds, embedder) -> float   # max cosine of bge-m3 dense vectors

# llm_judge.py
class LLMJudge:
    def __init__(self, llm: LLMClient)
    def correctness(self, question, gold_answers, generated) -> dict
        # {"correctness": 0-4, "label": "correct|partially_correct|incorrect", "reason": str}
    def faithfulness(self, question, generated, chunks) -> dict
        # {"faithfulness": 0-4, "unsupported_claims": [str], "reason": str}
    # temperature 0; clamp/validate scores; on failure return score None + error.

# evaluator.py
class RetrievalEvaluator:
    def __init__(self, retriever: HybridRetriever, ks=(1,3,5,10), retrieval_depth=10)
    def evaluate(self, queries, relevance_by_query, mode, use_reranker, scope="global",
                 query_style="natural_with_contract", limit=None, progress=True)
        -> tuple[list[dict], dict]        # (per_query_records, aggregate_metrics)
class RAGEvaluator:
    def __init__(self, retriever, generator: AnswerGenerator, judge: LLMJudge | None,
                 embedder=None)
    def evaluate(self, queries, relevance_by_query, ...) -> tuple[list[dict], dict]
def write_run(run_name: str, cfg: dict, per_query: list[dict], metrics: dict,
              extra: dict | None = None) -> Path
    # data/outputs/metrics/{run_id}.json with {run_id, timestamp, git_commit (or
    # "not-a-git-repo"), config (redacted), models, split, scope, query_style, metrics, extra}
    # data/outputs/predictions/{run_id}.jsonl per-query records

# error_analysis.py
ERROR_TYPES = [WRONG_DOCUMENT, RIGHT_DOCUMENT_WRONG_CLAUSE, ANSWER_SPAN_SPLIT_ACROSS_CHUNKS,
               DENSE_MISS, SPARSE_MISS, RRF_ORDERING_ERROR, RERANKER_ERROR,
               GENERATOR_HALLUCINATION, GENERATOR_INCOMPLETE, ANNOTATION_ALIGNMENT_ERROR]
def classify(record: dict, k: int = 5) -> dict   # {"primary": type|None, "flags": [types]}
def analyze(per_query: list[dict], k: int = 5, samples_per_type: int = 10) -> dict
```
Per-query record (written by evaluators) must contain: query_id, document_id, category,
question, mode, reranked, scope, retrieved_chunk_ids, retrieved_document_ids,
dense_ids, sparse_ids, rrf_ids, reranked_ids, relevant_chunk_ids,
span_containing_chunk_ids, spans_split_across_chunks, alignment_errors, per-k metrics,
latency_ms; and for RAG: answer, supported, source_chunk_ids, invalid_source_ids, EM, F1,
semantic_similarity, judge outputs.

Error precedence (primary): ANNOTATION_ALIGNMENT_ERROR -> ANSWER_SPAN_SPLIT_ACROSS_CHUNKS
(only if retrieval missed) -> WRONG_DOCUMENT -> RERANKER_ERROR (gold in rrf candidates,
not in final top-k) -> RRF_ORDERING_ERROR (gold in dense/sparse candidates, not in rrf
list) -> RIGHT_DOCUMENT_WRONG_CLAUSE -> GENERATOR_HALLUCINATION (retrieval hit,
faithfulness <= 2 or unsupported claims) -> GENERATOR_INCOMPLETE (retrieval hit,
faithful, correctness <= 2). DENSE_MISS / SPARSE_MISS are flags.

---------------------------------------------------------------------------------
## 8. src/api (FastAPI) and src/utils

`GET /health`, `POST /retrieve {question, top_k, mode?, use_reranker?}`,
`POST /ask {question, top_k}` -> `{answer, supported, sources:[{chunk_id, document_id,
display_name, section_title, text}]}`. Components are created once at startup via a
dependency; `/ask` returns 503 with a clear message if DEEPSEEK_API_KEY is missing.
No evaluation endpoints. Query logging per plan §43 when enabled.

utils: `logging.py` (get_logger, JSONL query logger), `hashing.py` (sha256_text,
file_sha256), `io.py` (read/write json/jsonl, ensure_dir), `run_meta.py` (git_commit(),
run_id(name) -> f"{name}_{YYYYmmdd_HHMMSS}").

---------------------------------------------------------------------------------
## 9. scripts (CLI, argparse, all read configs)

- `prepare_data.py [--limit N]` -> processed contracts, annotations, queries, splits,
  chunks_clause.jsonl, relevance_clause.jsonl + stats.
- `build_index.py [--collection NAME] [--recreate] [--limit N] [--batch-size]`
- `evaluate_retriever.py --mode dense|sparse|hybrid --reranker true|false
   [--scope global|contract] [--split dev|test] [--query-style ...] [--collection] [--limit]`
- `run_ablations.py [--split dev] [--limit N] [--which modes,topk,query_style,scope]`
   -> results tables (markdown + json) in data/outputs/metrics/
- `evaluate_rag.py [--split dev|test] [--sample N] [--judge true|false]`
- `run_server.py [--host --port]`

---------------------------------------------------------------------------------
## 10. tests (pytest, fast, no network, no model downloads by default)

test_normalization, test_offsets, test_chunking, test_retrieval (qdrant ":memory:" +
fake embedder), test_rrf, test_metrics, test_generation (mock LLMClient),
test_error_analysis, test_api (TestClient + fake components), test_leakage (payload
whitelist, retrieval never receives annotation data). Tests needing real models are
marked `@pytest.mark.slow` and skipped unless `RUN_SLOW=1`.
