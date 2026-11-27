"""Grounding validation: citations must exist; quotes must be exact substrings."""

from clause_rag.schemas import Answer, RetrievedChunk


def _norm(s: str) -> str:
    return " ".join(s.split())


def citations_valid(answer: Answer, evidence: list[RetrievedChunk]) -> bool:
    ids = {c.chunk_id for c in evidence}
    return all(cid in ids for cid in answer.cited_chunk_ids)


def quote_valid(answer: Answer, evidence: list[RetrievedChunk]) -> bool:
    if not answer.supporting_quote:
        return True
    q = _norm(answer.supporting_quote)
    return any(q in _norm(c.text) for c in evidence)


def validate(answer: Answer, evidence: list[RetrievedChunk]) -> bool:
    if not citations_valid(answer, evidence):
        return False
    if not quote_valid(answer, evidence):
        return False
    if answer.status == "answered" and not answer.answer.strip():
        return False
    return True


def scorecard(answer: Answer, evidence: list[RetrievedChunk]) -> dict:
    return {
        "status": answer.status,
        "evidence_strength": answer.evidence_strength,
        "evidence_chunks": len(evidence),
        "cited_chunks": len(answer.cited_chunk_ids),
        "citations_valid": citations_valid(answer, evidence),
        "quote_valid": quote_valid(answer, evidence),
    }
