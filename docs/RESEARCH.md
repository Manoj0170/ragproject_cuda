# Verified external facts (2026-09-13)

Verified by research agents against primary sources (official docs, official source
code, HF model cards) and local inspection of the installed packages. Where this file
and `IMPLEMENTATION_SPEC.md` disagree, THIS file wins for external API behaviour.

Installed: torch 2.13.0, transformers 5.14.1, sentence-transformers 5.6.1,
qdrant-client 1.18.0 (server 1.18.3), openai 2.52.0. FlagEmbedding NOT installed.

---------------------------------------------------------------------------------
## 1. CUAD official split  (source: github.com/The-Atticus-Project/cuad, CUAD paper)

- Official split exists inside `data.zip` (18,309,308 bytes):
  `https://raw.githubusercontent.com/The-Atticus-Project/cuad/main/data.zip`
  Files at zip root: `CUADv1.json` (byte-identical to our Zenodo CUAD_v1.json),
  `test.json` (102 contracts), `train_separate_questions.json` (408 contracts).
- Both split files are SQuAD 2.0 format; titles match CUAD_v1.json EXACTLY; zero overlap;
  together they cover all 510 titles. Use the split files ONLY for their title sets.
- `train_separate_questions.json` splits multi-span qas into one qa per span with id
  suffixes `_0`, `_1`… — never use it as the gold source. Gold = CUAD_v1.json.
- `test.json` lists answers in a different order for 382 qas — compare answers as sets.
- NO official dev/validation split was released. Dev must be carved from the 408 train
  contracts and documented as project-defined.
- Offsets: `context[answer_start:answer_start+len(text)] == text` for EVERY answer
  (0 mismatches); no leading/trailing whitespace in answers. Realignment code should
  still exist but is expected to never trigger.
- 349 pairs of overlapping/nested answer spans within the same qa: span logic must
  tolerate overlaps (dedupe by (start,end)).
- `is_impossible` is True exactly when `answers` is empty.
- Totals (CUAD_v1.json): 510 contracts, 20,910 qas (510×41), 6,702 answerable
  (contract, category) pairs, 13,823 answer spans. Test split: 1,244 answerable pairs,
  2,643 spans. Train: 5,458 answerable pairs, 11,180 spans. (Paper's "13,101 clauses"
  is a different count — report which number is used.)
- Context is PDF-to-text: redactions `***`, `___`, `[* * *]`, legends, footers.
- Official CUAD answer matching (evaluate.py): word-set Jaccard >= 0.5 after lowercasing,
  removing `. , ; :`, treating `/` as space; for category "Parties" a prediction also
  matches if the gold text is a substring of it. Worth adding as `cuad_jaccard_match`.
- `load_dataset('theatticusproject/cuad-qa')` is broken on datasets>=4 — read the zip.

---------------------------------------------------------------------------------
## 2. BAAI/bge-m3 (transformers-only; faithful to FlagEmbedding m3.py @71fa997)

- Set `os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")` BEFORE importing
  transformers model code: the HF repo has only `pytorch_model.bin`; otherwise transformers
  5.14.1 starts a background Hub conversion thread.
- Load: `AutoTokenizer.from_pretrained("BAAI/bge-m3")`,
  `AutoModel.from_pretrained("BAAI/bge-m3", dtype=...)` (v5 kwarg is `dtype`, not
  `torch_dtype`). Do NOT `snapshot_download` the whole repo (it includes ~2.27GB ONNX).
  Fetch the sparse head with `hf_hub_download("BAAI/bge-m3", "sparse_linear.pt")`.
- Tokenize with `tokenizer(texts, padding=True, truncation=True, max_length=L,
  return_tensors="pt")` per batch (do not use `tokenizer.pad(list_of_dicts)` in v5).
  Tokenizer is tokenizers-backed; sentencepiece is not required.
- Dense: `last_hidden_state[:, 0]` (CLS), cast to float32, then L2-normalize. dim 1024.
- Sparse head: `torch.nn.Linear(1024, 1)` created in the target dtype, then
  `load_state_dict(torch.load(path, map_location="cpu", weights_only=True))`.
  `token_weights = relu(sparse_linear(last_hidden_state)).squeeze(-1)` over all positions.
- Excluded ids: cls/eos/pad/unk = {0, 2, 1, 3} (use tokenizer attributes). `<mask>`
  (250001) is NOT excluded. No stopwords.
- Duplicate token ids in one text: keep the MAX weight (not sum). Keep only `w > 0`.
  No threshold, no top-k pruning, no quantization. Convert to python int/float.
- Lexical score = plain dot product over shared token ids (no IDF, no normalization).
- NO query instruction/prefix for bge-m3. Queries and passages use the same encoder
  (only max_length differs).
- fp16: official uses fp16 only off-CPU (on CPU always float32). On MPS, fp16 works but
  is not BAAI-validated; cast to float32 before normalizing and before emitting weights.
- Regression check (model card, fp16): queries ["What is BGE M3?", "Defination of BM25"],
  passages ["BGE M3 is an embedding model supporting dense retrieval, lexical matching and
  multi-vector interaction.", "BM25 is a bag-of-words retrieval function that ranks a set of
  documents based on the query terms appearing in each document"] ->
  dense sims [[0.626, 0.3477], [0.3496, 0.678]]; lexical [[0.1955, 0.0088], [0.0, 0.1804]].
  Small fp16/fp32 drift is expected (use tolerance ~0.01).
- Sort texts by length before batching; long max_length needs small batches on 16GB.
- Measured on this M4 (same XLM-R-large architecture): ~4k tokens/s in fp16 on MPS.
- LOCALLY VALIDATED (2026-09-13, real weights, MPS): the transformers-only algorithm above
  reproduces the model card — fp16: dense max |diff| 0.0002, lexical max |diff| 0.0000;
  fp32: 0.0003 / 0.0000. Excluded ids resolve to [0, 1, 2, 3]. Throughput 8.2 passages/s
  (fp16) vs 7.2 (fp32) at 510 tokens, batch 16. fp16 on MPS is safe to use.
- Weights are cached locally (HF hub cache): BAAI/bge-m3 snapshot 5617a9f (config,
  pytorch_model.bin, tokenizer files, sparse_linear.pt) and BAAI/bge-reranker-v2-m3
  snapshot 953dc6f (config, model.safetensors, tokenizer files). Set HF_HUB_OFFLINE=1 in
  tests/scripts to avoid Hub calls.

---------------------------------------------------------------------------------
## 3. BAAI/bge-reranker-v2-m3

- XLMRobertaForSequenceClassification, num_labels=1, 567,755,777 params, weights fp32
  (model.safetensors 2.27GB). ~1.06GiB in fp16.
- Use transformers directly: `AutoTokenizer`, `AutoModelForSequenceClassification
  .from_pretrained(name, dtype=torch.float16 if device != "cpu" else torch.float32)`,
  `.eval()`, `torch.no_grad()`, score = `model(**inputs).logits.view(-1).float()`.
  Raw logits (roughly -8..+5); sigmoid is monotonic so ranking is unchanged.
- max_length = 1024 (fine-tuned length; 512 truncates our 650-900 token chunks). It is the
  TOTAL pair length. Cap the query at 3/4 of max_length before pairing.
- Pairs: `tokenizer(queries, passages, padding=True, truncation="only_second" (after
  query cap) or True, max_length=1024, return_tensors="pt")` -> `<s> q </s></s> p </s>`;
  no token_type_ids.
- sentence-transformers CrossEncoder would apply Sigmoid by default and would NOT
  truncate unless max_length is passed — prefer the plain transformers path.
- Throughput on M4 MPS fp16: ~3.9 pairs/s at 1024 tokens, ~8.8 at 512; batch 16 no
  faster than 8. Reranking top-20 ~= 4-5 s/query. Sort by length; CACHE scores per
  (query text, chunk_id) on disk during evaluation.
- fp16 vs fp32 logits differ by <= ~0.002 on a same-family proxy. Avoid bf16 (drift 0.05).

---------------------------------------------------------------------------------
## 4. Qdrant (client 1.18.0, server 1.18.3 — pin image qdrant/qdrant:v1.18.3)

- Only `query_points` exists (search/search_batch/recommend removed in 1.16).
  Results in `response.points`.
- `create_collection(collection_name, vectors_config={"dense": VectorParams(size=1024,
  distance=Distance.COSINE)}, sparse_vectors_config={"sparse":
  SparseVectorParams(modifier=Modifier.NONE)})`. (`sparse_vectors=` kwarg is wrong.)
  bge-m3 weights: modifier NONE (IDF is for BM25/BM42).
- `create_payload_index(collection_name, field_name="document_id",
  field_schema=PayloadSchemaType.KEYWORD)` — BEFORE ingest. No-op (warning) in local mode.
- Single-leg search: `query_points(coll, query=list[float] | SparseVector, using="dense"|
  "sparse", query_filter=Filter(must=[FieldCondition(key="document_id",
  match=MatchValue(value=...))]), limit=N, with_payload=True)`.
- Server-side fusion (optional): `prefetch=[Prefetch(..., filter=flt, limit=30), ...]`,
  `query=RrfQuery(rrf=Rrf(k=60))`. Qdrant's DEFAULT RRF k is 2 and uses 0-based ranks.
  LOCAL mode IGNORES a top-level `query_filter` under fusion — put `filter=` on every
  Prefetch. We use client-side RRF (`src/retrieval/rrf.py`, k=60, 1-based ranks) as the
  primary path; it is transparent, testable, and logs each leg.
- Point ids must be uint64 or UUID: use `str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))`.
- Sparse indices must be unique (max aggregation guarantees it). An empty sparse query
  returns no hits — guard it.
- `upsert(..., wait=True)` default; batch 64-256 points; server max request 32MB.
- Local mode (`QdrantClient(":memory:")`) supports named dense+sparse, query_points,
  prefetch/fusion — suitable for unit tests; brute force and warns above 20k points.
- Client warns if server minor version differs by >1.

---------------------------------------------------------------------------------
## 5. DeepSeek API (api-docs.deepseek.com)

- Model IDs NOW: `deepseek-flash` (DeepSeek-V4.1-Flash) and `deepseek-v4-pro`.
  `deepseek-v4-flash` is a TEMPORARY legacy alias routed to V4.1-Flash. `deepseek-chat` /
  `deepseek-reasoner` were retired 2026-07-24 — never use them. Keep the model in config.
- Base URL `https://api.deepseek.com`; OpenAI SDK works:
  `OpenAI(api_key=..., base_url="https://api.deepseek.com", max_retries=5, timeout=...)`.
- THINKING MODE IS ON BY DEFAULT. In thinking mode `temperature` is silently ignored,
  `reasoning_content` is returned, default max_tokens is 64K. For generation and judging,
  disable it: `extra_body={"thinking": {"type": "disabled"}}` (use exactly one method).
- JSON mode: `response_format={"type": "json_object"}` (only text|json_object; no
  json_schema). The prompt MUST contain the word "json" and should show an example object,
  otherwise the model may emit whitespace until max_tokens. Content may occasionally be
  EMPTY -> retry. `finish_reason == "length"` -> truncated JSON (treat as failure).
  Validate keys/types yourself.
- No `seed` parameter: cache judge outputs on disk; log `model` and `system_fingerprint`.
- Errors: 400/401/422 do not retry; 402 = insufficient balance (do not retry); 429 and
  500/503 retry. The openai SDK already retries 408/409/429/5xx with backoff — raise its
  `max_retries` rather than stacking another aggressive loop; add a small outer retry only
  for empty content / invalid JSON.
- Rate limit = concurrent in-flight requests (2500 for deepseek-flash), not RPM.
- Pricing deepseek-flash per 1M tokens (peak): input cache-miss $0.30, cache-hit $0.006,
  output $1.20; off-peak (all hours except 01-04 & 06-10 UTC weekdays) half price.
  Put fixed system prompts/rubrics first to maximise cache hits.
- Usage fields for cost logging: `usage.prompt_cache_hit_tokens`,
  `usage.prompt_cache_miss_tokens`, `usage.completion_tokens`.
- LIVE-VERIFIED (2026-09-13, project key from .env): `model="deepseek-flash"` served as
  `deepseek-flash`; `extra_body={"thinking": {"type": "disabled"}}` -> no reasoning_content,
  no reasoning tokens; `response_format={"type": "json_object"}` + prompt containing "json"
  -> valid JSON, finish_reason "stop"; usage exposes prompt_cache_hit_tokens /
  prompt_cache_miss_tokens; system_fingerprint present. ~1.8 s for a 130-token call.
