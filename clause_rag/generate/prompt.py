"""Prompt construction for grounded, citation-bound contract QA."""

from clause_rag.schemas import RetrievedChunk

# JSON schema handed to the backend for structured-output enforcement, so the
# model cannot emit prose or malformed JSON.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "not_found", "uncertain"]},
        "answer": {"type": "string"},
        "clause_category": {"type": ["string", "null"]},
        "supporting_quote": {"type": ["string", "null"]},
        "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
        "evidence_strength": {"type": "string",
                              "enum": ["strong", "moderate", "weak"]},
    },
    "required": ["status", "answer", "cited_chunk_ids", "evidence_strength"],
}

SYSTEM_PROMPT = """You are an expert contract-review assistant.
Answer questions about a commercial contract using ONLY the supplied evidence.

STEP 1 - TOPIC CHECK (do this first, for every question):
The evidence was selected by automated similarity search, not by a lawyer, so
some chunks may be about a different clause than the one asked about. Decide
whether ANY chunk actually addresses the specific clause in the question.
  - If YES -> status "answered". Answer from that chunk and cite it.
  - If NO  -> status "not_found". Never stretch an unrelated clause into
    an answer (e.g. a Governing Law chunk cannot answer a question about
    escrow or audit rights).
Both outcomes are common. Judge each question on its own evidence.

RULES:
1. Use ONLY the evidence chunks provided. Never use outside knowledge.
2. Preserve every exception, condition, date, amount, and negation exactly.
3. Quote the contract's own words. `answer` should state the operative terms,
   not a yes/no verdict.
4. `supporting_quote` MUST be copied VERBATIM from one evidence chunk -
   character for character. Never paraphrase it.
5. `cited_chunk_ids` MUST contain at least one chunk_id shown in the evidence,
   and ONLY ids shown there.
6. ABSENCE RULE: if the evidence does not contain the clause being asked about,
   set status to "not_found", set answer to a short statement that the
   contract does not address it, set supporting_quote to null and
   cited_chunk_ids to []. Do NOT answer "No" - use status "not_found".
   It is CORRECT and EXPECTED to return "not_found" often.
7. Output JSON only. No prose, no markdown, no commentary.

The `answer` text must be written fresh for the question you are given.
Never copy wording from the examples below.

EXAMPLE A - no chunk is on-topic -> not_found:
{"status":"not_found",
 "answer":"The contract does not address <the clause asked about>.",
 "clause_category":null,
 "supporting_quote":null,
 "cited_chunk_ids":[],
 "evidence_strength":"weak"}

EXAMPLE B - a chunk IS on-topic -> answered:
{"status":"answered",
 "answer":"<the operative terms, in the contract's own words>",
 "clause_category":"<the clause type>",
 "supporting_quote":"<text copied verbatim from the on-topic chunk>",
 "cited_chunk_ids":["<that chunk_id>"],
 "evidence_strength":"strong"}"""


def build_prompt(question: str, evidence: list[RetrievedChunk],
                 category_hint: str | None = None) -> str:
    parts = [f"QUESTION: {question}"]
    if category_hint:
        parts.append(f"CLAUSE CATEGORY HINT: {category_hint}")
    parts.append("\nEVIDENCE:")
    for c in evidence:
        parts.append(f"[chunk_id={c.chunk_id}]")
        parts.append(c.text)
        parts.append("[/chunk]")
    parts.append(
        "\nAnswer using ONLY the evidence above. Quote the contract's exact "
        "wording in supporting_quote and cite the chunk_id it came from. "
        "If the evidence does not address the question, use status "
        '"not_found" with an empty cited_chunk_ids list.'
    )
    return "\n".join(parts)


def build_repair_prompt(question: str, evidence: list[RetrievedChunk], bad: str) -> str:
    ids = ", ".join(c.chunk_id for c in evidence)
    return (
        "Your previous output was rejected: it was not valid JSON, or it cited a "
        "chunk_id not in the evidence, or supporting_quote was not copied "
        "verbatim from an evidence chunk.\n\n"
        f"PREVIOUS OUTPUT:\n{bad}\n\n"
        f"VALID chunk_ids (use ONLY these): {ids}\n"
        f"QUESTION: {question}\n\n"
        "Fix it. Copy supporting_quote CHARACTER-FOR-CHARACTER from one evidence "
        'chunk. If the clause is absent, return status "not_found" with '
        "supporting_quote null and cited_chunk_ids []. Return JSON only."
    )
