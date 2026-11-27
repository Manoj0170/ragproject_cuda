# Hybrid RAG for CUAD — Project Plan (user-provided source of truth)

Faithful condensation of the owner's implementation plan. Precedence for builders:
`docs/RESEARCH.md` (verified external API facts) > `docs/IMPLEMENTATION_SPEC.md`
(interfaces) > this plan (goals, rules, evaluation design). `docs/AS_BUILT_API.md`
lists the real signatures of already-built modules.

## 1. Objective
A **hybrid legal RAG system over CUAD with annotation-aware evaluation** (not a generic
"chat with documents" demo):
1. Load CUAD contracts  2. Clean/normalize text  3. Clause-aware chunking
4. Dense + sparse representations with BGE-M3  5. Store chunks + vectors in Qdrant
6. Hybrid retrieval  7. RRF fusion  8. BGE cross-encoder reranking
9. Best chunks + question -> DeepSeek  10. Grounded structured answer
11. Retrieval evaluation against CUAD human annotations
12. Generation evaluation: deterministic metrics + DeepSeek judge
13. Evaluation report + error analysis

**Core rule:** CUAD annotations are ground truth. They are used only by the evaluation
side. During preprocessing their offsets may be remapped and their spans mapped to chunk
ids so retrieval can be scored. They never influence document embeddings, Qdrant
retrieval, RRF ranking, reranker scoring, or answer generation.

## 2. Stack
Python; CUAD; BAAI/bge-m3 (dense + learned sparse); Qdrant; RRF;
BAAI/bge-reranker-v2-m3; DeepSeek API; FastAPI; YAML + env config; pandas/sklearn/custom
metrics; pytest.

## 3. Data representations
- ContractDocument(document_id, filename/title, raw_text, normalized_text, metadata) —
  no annotations.
- AnnotationRecord(annotation_id, document_id, question, category, answer_text,
  original_start/end, normalized_start/end) — evaluation only.
- Normalization must keep original<->normalized offset maps. Conservative rules only
  (CRLF->LF, repeated spaces, tabs, blank lines, unicode whitespace, optional quotes,
  extraction artifacts). Never lowercase, strip punctuation, stem, or rewrite.

## 4. Chunking
Clause-aware first (Section / 1. / 1.1 / 1.1(a) / ARTICLE IV / headings like
Termination, Confidentiality, Indemnification, Governing Law), then length constraints:
target 650, max 900, overlap 100, min 80 tokens. Whole clause <= max -> keep; else split
by paragraph, then sentence. Chunk schema: chunk_id, document_id, chunk_index,
section_title, text, start_char, end_char, previous/next chunk ids.
Annotation-to-chunk mapping: strict containment and overlap. Keep relevant_chunk_ids in
the evaluation store, NEVER in searchable payloads.

## 5. Embeddings, Qdrant, retrieval
- BGE-M3 dense + sparse from one model call; no ColBERT mode (separate reranker).
- One Qdrant point per chunk: dense vector + sparse vector + payload {chunk_id,
  document_id, chunk_index, section_title, text}. Never store gold_answer, category
  labels, is_relevant, ground-truth scores, answer offsets.
- Query: BGE-M3 -> dense search (top 30) + sparse search (top 30) -> RRF (top 20) ->
  bge-reranker-v2-m3 (top 5). Do not add raw dense and sparse scores (different scales);
  use RRF, equal weights first; ablate later on dev.
- Context assembly in reranked order:
  `SOURCE 1 / document_id / section / <text>`; start with top 5 (later 3/5/8).

## 6. Generation (DeepSeek)
- Model name configurable (verified current id: `deepseek-flash`, see RESEARCH.md).
- Prompt: legal contract QA assistant; answer only from supplied passages; no outside
  knowledge; if insufficient evidence say the answer cannot be determined from the
  retrieved context; do not invent clause names, dates, values, obligations; concise;
  identify supporting source passages. Request JSON.
- Answer schema: {"answer", "supported", "source_chunk_ids", "document_ids"}. No
  self-reported confidence probability.
- Two modes: Retrieval mode (retrieve + rerank -> chunks) and RAG mode (+ DeepSeek ->
  answer). Keep them separate so failures are attributable to retrieval vs generation.
- Failure behaviour: weak retrieval -> {"supported": false, "answer": "The retrieved
  contract passages do not provide enough information to answer this question."}.
- Citations: provide available chunk ids in the prompt; validate returned ids
  programmatically; never allow invented ids.
- Provider abstraction: `LLMClient.generate(...)/judge(...)`, `DeepSeekClient(LLMClient)`.
  The API is stateless: send question + retrieved context every call.

## 7. Evaluation
Eval table per item: query_id, document_id, question, answer_text, answer_start,
answer_end, relevant_chunks — never fed to the retriever.

Retrieval metrics (primary: Recall@K, Span Hit@K, MRR; secondary nDCG; diagnostic
Document Hit):
- Recall@K = queries with a relevant chunk in top-K / total (K = 1, 3, 5, 10)
- Span Hit@K = queries whose annotated answer span is contained in a top-K chunk / total
- Document Hit@K = queries with a top-K chunk from the correct contract / total
  (DocumentHit true + SpanHit false = right contract, wrong part)
- MRR = mean(1/rank of first relevant chunk); nDCG@10 secondary

Generation metrics:
- Exact Match (normalized), Token F1, Semantic Similarity Score (embedding cosine; do not
  call it accuracy)
- DeepSeek correctness judge: inputs question + ground-truth answer + generated answer
  (no retrieved context). Schema {"correctness": 0-4, "label", "reason"}.
  Scale: 0 completely wrong, 1 mostly wrong, 2 partially correct, 3 mostly correct,
  4 fully correct. Low randomness.
- Separate faithfulness judge: is every factual claim supported by the retrieved
  context? {"faithfulness": 0-4, "unsupported_claims": []}.

System metrics: retrieval, reranking, generation latency.

Final results table: Recall@1/3/5/10, MRR, nDCG@10, Span Hit@K, Document Hit@K, EM,
Token F1, semantic similarity, LLM correctness, faithfulness, latencies.

## 8. Ablations (all numbers from real runs, never invented)
- Retrieval: A dense only, B sparse only, C dense+sparse+RRF, D C+reranker ->
  table of Recall@5, MRR, Span Hit@5.
- (Chunking ablation removed by the owner on 2026-09-13: clause-aware chunking is the only
  strategy; there is no fixed-size chunker, index, or comparison.)
- Top-K: K = 1, 3, 5, 10 -> retrieval recall, answer quality, latency (larger K raises
  recall but may add generation noise).

## 9. Error taxonomy (auto-classified, samples saved)
WRONG_DOCUMENT, RIGHT_DOCUMENT_WRONG_CLAUSE, ANSWER_SPAN_SPLIT_ACROSS_CHUNKS,
DENSE_MISS, SPARSE_MISS, RRF_ORDERING_ERROR, RERANKER_ERROR, GENERATOR_HALLUCINATION,
GENERATOR_INCOMPLETE, ANNOTATION_ALIGNMENT_ERROR. Example sample:
{"query_id", "error_type", "ground_truth_document", "retrieved_document",
"ground_truth_chunk", "top_chunk"}.

## 10. API (FastAPI)
GET /health; POST /retrieve {question, top_k} -> {question, chunks}; POST /ask ->
{answer, sources}. No benchmark evaluation endpoints (CLI scripts only).

## 11. Config, logging, reproducibility, splits
- YAML config (embedding, chunking, retrieval, reranker, generation, evaluation ks) +
  env vars (QDRANT_URL, QDRANT_API_KEY, DEEPSEEK_API_KEY, DEEPSEEK_MODEL). Never commit .env.
- Dev logging per query: question, dense/sparse/rrf/reranked results, answer,
  latency_ms {embedding, retrieval, reranking, generation}.
- Every experiment writes: config, timestamp, git commit hash, model names, dataset
  split, metric results (e.g. data/outputs/metrics/run_<date>_<n>.json).
- Do not tune on the final test set: dev split for chunk size, RRF, top-K, rerank depth,
  prompt design; final numbers once on held-out test. Preserve CUAD's official split.
- Repeated clause questions: every benchmark item is (query_id, document_id, question,
  answer); never conflate the same question across contracts.
- Global retrieval (search all 510 contracts) is the MAIN evaluation; contract-scoped
  retrieval (filter by known document_id) is a diagnostic baseline only. Global low +
  scoped high => document discovery problem; both low => clause retrieval/chunking
  problem. Never filter to the gold document in the main evaluation.

## 12. Tests
Normalization mapping; annotation offset survival (critical); chunking (no chunk > max,
document_id kept, char ranges correct, headings preserved); retrieval with small known
keyword examples; RRF ordering; reranker determinism for fixed examples; generation with
a mocked DeepSeek (no paid calls in unit tests).

## 13. Build order
1 loader, 2 normalization + offsets, 3 clause chunker, 4 annotation parser + span->chunk,
5 BGE-M3, 6 Qdrant indexing, 7 dense/sparse retrieval, 8 RRF, 9 reranker, 10 DeepSeek
generation, 11 retrieval metrics, 12 generation metrics, 13 DeepSeek judge,
14 ablations, 15 FastAPI, 16 README + results report. Verify each phase.

## 14. Required CLI
`python scripts/prepare_data.py`, `python scripts/build_index.py`,
`python scripts/evaluate_retriever.py --mode hybrid --reranker true`,
`python scripts/evaluate_rag.py`, `python scripts/run_server.py`.

## 15. DO NOT
embed CUAD answers; embed annotation questions into the document index; inject clause
labels into retrieval text; filter queries by the known gold document during the main
evaluation; use gold chunk ids during retrieval; let DeepSeek see ground truth during
generation; calculate metrics before retrieval is complete; silently rewrite annotation
answers; discard annotation offset mappings; hardcode model names; report fabricated
benchmark scores.

## 16. Definition of success
All CUAD contracts load; annotation spans survive normalization; clause chunks retain
offsets; BGE-M3 produces dense + sparse; Qdrant indexes both; hybrid retrieval, RRF and
reranker work; DeepSeek answers only from retrieved context; CUAD evaluation runs
automatically; SpanHit/Recall/MRR reported; DeepSeek judge runs; dense vs sparse vs
hybrid ablation generated; results and errors exported.

## 17. README structure
Overview; Motivation; Architecture; CUAD Dataset; Data Processing; Clause-Aware Chunking;
BGE-M3 Embeddings; Hybrid Retrieval; RRF Fusion; Reranking; DeepSeek Generation;
Evaluation Methodology; Results; Ablation Study; Error Analysis; API Usage; Installation;
Reproduction Instructions.
