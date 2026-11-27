# CUAD Contract RAG: Project Guide and Interview Preparation

This guide explains the project as it exists in this repository and provides an interview-preparation reference for discussing it in Data Science, Machine Learning, and AI roles. It is deliberately careful about the distinction between implemented capabilities and experiment-specific results: report numerical scores only when you can point to the saved run that produced them.

## 1. Project at a glance

**Goal:** Build and evaluate a retrieval-augmented question-answering system for commercial contracts from CUAD (Contract Understanding Atticus Dataset).

**Core workflow:**

1. Load contracts and CUAD answer annotations.
2. Normalize contract text while preserving character offsets.
3. Divide contracts into clause-aware chunks.
4. Encode chunks with BAAI/bge-m3 as dense and learned sparse vectors.
5. Store vectors and permitted chunk metadata in Qdrant.
6. Retrieve with dense and sparse search, fuse rankings with Reciprocal Rank Fusion (RRF), and optionally rerank candidates with BAAI/bge-reranker-v2-m3.
7. Ask DeepSeek to answer from retrieved passages, return structured output, and validate cited chunk IDs.
8. Evaluate retrieval and answer generation against CUAD annotations, with safeguards against label leakage.

The intent is not simply to demonstrate chat over documents. The project has a benchmark and evaluation workflow so retrieval and generation failures can be measured and investigated separately.

## 2. Repository map and code paths

The primary, documented application is implemented in `src/` and driven by `scripts/`.

| Area | Responsibility |
|---|---|
| `src/data/` | Contract loading, schemas, conservative text normalization, offset conversion, annotations, and contract-level splits |
| `src/chunking/` | Token counting, clause boundary detection, chunk sizing, overlap, and neighbor links |
| `src/embeddings/` | BGE-M3 dense/sparse output types, vector conversion helpers, and embedding cache |
| `src/vectorstore/` | Qdrant client, collection setup, point construction, and indexing/cache support |
| `src/retrieval/` | Dense and sparse retrieval, hybrid orchestration, RRF, and cross-encoder reranking |
| `src/generation/` | Grounded prompts, DeepSeek client, response cache, JSON parsing, and answer/citation validation |
| `src/evaluation/` | Ground-truth construction, retrieval and answer metrics, LLM judges, and error analysis |
| `src/api/` | FastAPI application, request/response schemas, and routes |
| `src/factory.py` | Config-driven builders and processed-artifact loaders for the main pipeline |
| `scripts/` | Data preparation, index building, server launch, evaluation, and ablation entry points |
| `configs/` | Base, retrieval, and evaluation configuration |
| `tests/` | Unit and integration-style coverage for data, chunking, embeddings, retrieval, generation, API, and evaluation |
| `docs/` | Research notes, implementation specification, project plan, build notes, and built API inventory |
| `clause_rag/` | A second, separate implementation/package with its own CLI and modules; the main scripts/tests/docs use `src/` |

### Main commands

Run from the repository root. Check the README and script `--help` for current options and prerequisites.

```powershell
python scripts/prepare_data.py
python scripts/build_index.py
python scripts/evaluate_retriever.py --split dev
python scripts/evaluate_rag.py --split dev --sample 200 --judge true
python scripts/run_server.py
```

Model weights, Qdrant, the CUAD source files, and a DeepSeek API key may be required depending on the command. Evaluation scripts protect the held-out test set with an explicit final-run option. Do not run paid LLM evaluation without checking the selected sample and cache behavior.

## 3. Data lifecycle and leakage boundary

### Retrieval-side artifacts

Contracts and chunks are the inputs used to build the searchable index. Chunk payloads contain content and retrieval metadata such as chunk/document identifiers, index, section title, and text. They should not contain gold answers, annotation labels, relevance scores, or answer offsets.

### Evaluation-side artifacts

CUAD annotations provide answer spans and benchmark labels. Preparation maps aligned answer spans to chunks to create relevance labels. These labels are used by evaluation after retrieval; they are not sent to the retriever, index, reranker, or answer generator.

This is a central experimental control. If the system can access the gold answer or relevance label at retrieval/generation time, reported performance would be contaminated by leakage.

### Text normalization and offsets

The main normalizer handles formatting artifacts conservatively: line endings, whitespace, certain control characters, repeated spaces/blank lines, and curly quotes. It preserves mappings between original and normalized character positions so gold answer spans can still be located after preprocessing. It does not lowercase, stem, or broadly strip punctuation.

### Splits

CUAD provides official train and test contract titles but no official dev set. The project creates a seeded dev subset from official training contracts and keeps test contracts separate for final evaluation. Splitting at the contract level avoids putting questions from the same contract into both development and held-out evaluation.

## 4. Chunking, retrieval, and answer generation

### Clause-aware chunking

The chunker detects likely section/article numbering, enumerated provisions, and heading lines, then enforces configured token-size limits. A clause that exceeds the maximum may be split into smaller windows with overlap. Chunk boundaries matter: a useful answer can be missed if a clause is separated from its heading, qualification, or exception.

### Hybrid retrieval

- **Dense search** is intended to help with semantic similarity and paraphrases.
- **Learned sparse search** helps retain token-level distinctions that matter in legal text, such as defined terms and party names.
- **RRF** combines result ranks rather than directly adding raw scores from retrieval methods with different score scales.
- **Cross-encoder reranking** jointly scores each query-candidate pair and refines a smaller candidate set at additional compute and latency cost.

The implementation supports dense, sparse, and hybrid modes and reranker ablations through the evaluation scripts/configuration.

### Grounded generation

The generator receives the question and selected retrieved passages, requests structured JSON, and validates response shape and source chunk IDs. ID validation prevents invented citations; it does not itself prove that cited passages support every answer claim. Correctness and faithfulness therefore require separate evaluation.

## 5. Evaluation: what the metrics mean

Retrieval and answer-generation quality are different stages and should be reported separately.

| Metric family | Example | What it answers |
|---|---|---|
| Retrieval recall | Recall@K | Did any CUAD-relevant chunk appear in the top K? |
| Span retrieval | Span Hit@K | Did a retrieved chunk fully contain an annotated answer span? |
| Ranking | MRR, nDCG@K | How early and how highly were relevant chunks ranked? |
| Document selection | Document Hit@K | Did the correct contract appear among the retrieved results? |
| Deterministic answer | Exact match, token F1, CUAD Jaccard | How closely does the generated text match CUAD answers under the selected normalization/matching rules? |
| Judge evaluation | Correctness, faithfulness | Does a judge rate the answer as correct, and is it supported by the supplied passages? |
| Operational | Stage latency and token usage | What are the runtime/cost characteristics of retrieval and generation? |

An answer can be faithful but incomplete, correct but unsupported by retrieved context, or wrong because retrieval supplied the wrong clause. Interpret metrics together and inspect examples.

### Resume numbers: verification checklist

The resume currently lists **0.75 Context Precision, 0.82 Context Recall, 0.79 Refusal Accuracy, and 0.94 Faithfulness**, and states **11,294 chunks**. Treat these as experimental claims that must be backed by a run record before presenting them as repository-verified results. For every figure, record:

- exact script/configuration and run artifact;
- dataset split (dev/test/train), number of queries, and sampling method;
- query wording and retrieval scope (global or contract-filtered);
- metric package and exact metric definition (for example, whether Context Precision/Recall came from RAGAS);
- judge/model and prompt where an LLM judge was involved;
- whether caches were active and how cached latency was handled;
- chunk count source, index strategy, and corpus version.

The repository includes evaluation machinery, including deterministic metrics and correctness/faithfulness LLM judges. A metric label in a resume is not automatically the same as a similarly named metric from RAGAS; verify the implementation and run output. Do not attribute a result to a test split unless the saved run confirms it.

## 6. Interview positioning

### A concise project pitch (about 60–90 seconds)

“I built a contract question-answering RAG system on CUAD, a dataset of 510 commercial contracts with expert answer annotations. The pipeline normalizes text while preserving offsets, chunks by likely clause boundaries, and indexes each chunk in Qdrant with dense and learned sparse BGE-M3 vectors. At query time, dense and sparse results are fused with Reciprocal Rank Fusion and can be refined by a BGE cross-encoder. DeepSeek generates a structured answer from retrieved passages, and the application validates its cited chunk IDs. I also built evaluation tooling to measure document and clause retrieval separately from answer correctness and faithfulness, while keeping CUAD labels out of the searchable index and generation path. My next focus is to tie each headline score to a reproducible run and use failure analysis to guide improvements.”

Replace “I built” with the precise ownership that reflects your actual work. Be prepared to distinguish your implementation from use of pre-trained models and external services.

### Core interviewer questions with answer guidance

#### 1. Why was RAG appropriate for this task?

**Answer:** Contract answers must be traceable to specific source language, and the corpus is too large for manual review at query time. RAG retrieves candidate passages and conditions generation on those passages. It also gives the system an explicit retrieval stage that can be evaluated independently. RAG does not guarantee correctness; retrieval errors, ambiguous provisions, and incomplete context remain risks.

#### 2. Why use both dense and sparse retrieval?

**Answer:** Dense matching can help with paraphrases, while sparse matching can reward exact legal terms, names, and defined phrases. Contracts require both kinds of matching. I would justify the combination with a controlled dev-set ablation rather than assuming hybrid is always better.

#### 3. Why use RRF instead of combining similarity scores directly?

**Answer:** Dense and sparse scores may have different distributions and scales. RRF combines ranks, reducing dependence on score calibration. Its tradeoff is that it uses rank positions rather than the full score margins; weights and the RRF constant can be tuned on development data.

#### 4. Why add a reranker after retrieval?

**Answer:** Retrieval is optimized for finding a candidate set efficiently. A cross-encoder can jointly inspect the query and each candidate passage and reorder those candidates more precisely. It costs additional compute, so it is applied only after narrowing the corpus. I would compare its incremental quality gain against latency and cost.

#### 5. How did you avoid annotation leakage?

**Answer:** Gold annotations are used to construct evaluation queries and map answer spans to relevant chunks, but they are kept in evaluation-side artifacts. Searchable payloads contain chunk text and permitted metadata rather than gold labels or answers. The generator receives retrieved context and the question, not gold answers. The correctness judge may see gold answers after generation for scoring.

#### 6. Why preserve character offsets through normalization?

**Answer:** CUAD answers are annotated as character spans in the original contract. Normalization can change character positions, so offset maps let the pipeline find the corresponding span in normalized text and map it back if needed. This makes relevance mapping auditable and supports detection of alignment errors.

#### 7. How do you know chunking is working?

**Answer:** I would measure answer-span containment and retrieval metrics, then inspect errors where spans cross chunk boundaries or where relevant headings and qualifications were separated. Chunking quality should be judged by downstream retrieval and evidence completeness, not only average chunk length.

#### 8. What is the difference between Recall@K and Span Hit@K?

**Answer:** Recall@K checks whether a retrieved chunk is labeled relevant, typically because it overlaps an aligned answer span. Span Hit@K is stricter: it checks whether a retrieved chunk fully contains an annotated span. They reveal different failure modes, especially when chunk boundaries split answers.

#### 9. What does Document Hit@K add?

**Answer:** It tells whether the correct contract was retrieved, regardless of whether the correct clause was found. If Document Hit is high but span retrieval is low, the system likely finds the right document but misses the provision. If Document Hit is low, document selection is a likely bottleneck.

#### 10. Why split by contract?

**Answer:** Questions from one contract share the same source text. A random question-level split could put related examples from the same contract in train and test, making evaluation less representative of unseen contracts. Contract-level splitting better tests generalization across documents.

#### 11. What is the role of the LLM judge, and what are its limitations?

**Answer:** The correctness judge compares a generated answer with CUAD gold answers; the faithfulness judge checks support from retrieved passages. Judges help evaluate nuanced answers but can be inconsistent, sensitive to prompt wording, or biased toward particular answer styles. I would retain deterministic metrics, inspect samples, version prompts/models, and avoid treating a judge score as ground truth.

#### 12. Does validating citation IDs guarantee a faithful answer?

**Answer:** No. It only ensures the model cites chunks that were actually provided. A valid citation can still fail to support the claim. Faithfulness requires evaluating the relationship between claims and passage content, with careful examples or a separately validated judge.

#### 13. How would you investigate a poor answer?

**Answer:** Trace the query through the pipeline: check whether the correct document appears in dense and sparse lists, whether RRF retains it, whether reranking demotes it, whether the retrieved context contains the answer span, and whether generation follows the evidence. Classify the error as document miss, clause miss, chunk-split issue, ranking/reranker issue, incomplete answer, or hallucination. Then change the component implicated by the evidence.

#### 14. What are the costs and latency tradeoffs?

**Answer:** Dense/sparse search is relatively fast once the index and model are available. Reranking adds model inference over candidates, and generation/judging adds API latency and cost. I would report stage-level p50/p95, query throughput, model/cache state, and token usage. Cached outputs must be separated from uncached measurements.

#### 15. What would you improve next?

**Answer:** First establish a reproducible dev baseline and confirm metric definitions. Then use error categories and representative examples to prioritize changes, such as query formulation, chunk boundary handling, candidate depth, fusion weights, or reranker settings. Compare one change at a time on dev and reserve test data for a final evaluation.

#### 16. Is this production-ready?

**Answer:** I would call it an evaluated prototype unless there is evidence of deployment under production requirements. A production system would need additional validation around access controls, document versioning, monitoring, service-level latency, incident handling, model/API availability, and appropriate legal review. The repository has a FastAPI path, but an API alone does not establish production readiness.

## 7. Claims and follow-up questions to prepare for

| Resume statement | Likely interviewer follow-up | Evidence to prepare |
|---|---|---|
| “510 contracts” | Which dataset version and how was it loaded? | CUAD source/version and preparation stats |
| “11,294 chunks” | Which chunk strategy/configuration generated this count? | `stats.json`, chunk artifact, and config/run provenance |
| “Context Precision/Recall” | Which library and exact definition? | Metric output, package/version, context and reference construction |
| “Refusal Accuracy” | How were answerable and unanswerable cases sampled and scored? | Evaluation protocol, denominators, refusal criteria, per-query results |
| “Faithfulness” | Was it a RAGAS metric or an LLM judge? What saw the passages? | Judge implementation, prompt/model, saved run, sample inspection |
| “Built” | What did you personally implement versus integrate? | Modules, design decisions, code contributions, and specific challenges |

Do not invent a speedup, improvement percentage, sample size, or test-set result. If a number is not reproducible, describe it as a preliminary result or omit it until verified.

## 8. Practical preparation checklist

Before an interview, be ready to:

- draw the offline preparation/indexing flow and online query flow from memory;
- explain dense, sparse, RRF, and cross-encoder reranking in plain language;
- give one concrete failure example and trace it to the responsible stage;
- state the train/dev/test split policy and the leakage boundary;
- define every metric quoted on the resume, including its denominator and evaluation sample;
- show where each score and chunk count was recorded;
- explain a design tradeoff and one alternative you considered;
- identify project limitations and prioritize a next experiment;
- describe your personal contribution accurately;
- avoid claiming legal advice, guaranteed correctness, or production deployment without evidence.

## 9. Sources in this repository

For implementation details, consult `README.md`, `docs/PLAN.md`, `docs/IMPLEMENTATION_SPEC.md`, `docs/AS_BUILT_API.md`, the configuration files under `configs/`, the scripts under `scripts/`, and module-level tests under `tests/`. When documentation and code differ, inspect the actual implementation and saved run artifacts before making a claim.
