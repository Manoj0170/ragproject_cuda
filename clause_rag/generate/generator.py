"""Answer generation with a pluggable backend.

The local LLM backends (Ollama, HF Transformers) were removed. A backend is any
object exposing ``complete(prompt, system) -> str``; the hosted DeepSeek client
replaces them in the new ``src/generation`` package.
"""
import json

from clause_rag.generate.prompt import build_prompt, build_repair_prompt
from clause_rag.generate.validate import validate
from clause_rag.schemas import Answer, RetrievedChunk


def _extract_json(text: str) -> str:
    """Extract the first balanced JSON object from model output."""
    if "```" in text:
        text = text.replace("```json", "```")
        for part in text.split("```"):
            part = part.strip()
            if part.startswith("{") and part.endswith("}"):
                return part
    start = text.find("{")
    if start == -1:
        return text.strip()
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:].strip()


class Generator:
    """Produces a grounded, schema-validated Answer with one repair retry.

    `last_diagnostics` records WHY an attempt succeeded or failed, so evaluation
    can separate a JSON/parse failure from a grounding failure instead of
    collapsing both into one number.
    """

    def __init__(self, backend):
        if backend is None:
            raise ValueError("Generator requires a backend (local LLMs were removed)")
        self.backend = backend
        self.last_diagnostics: dict = {}

    def generate(self, question: str, evidence: list[RetrievedChunk],
                 category_hint: str | None = None) -> Answer:
        diag = {"parse_ok": False, "cites_ok": False, "quote_ok": False,
                "repaired": False, "salvaged": False, "fallback": False}

        prompt = build_prompt(question, evidence, category_hint)
        raw = self.backend.complete(prompt)
        answer, why = self._attempt(raw, evidence)
        diag.update(why)

        if answer is None:
            diag["repaired"] = True
            raw2 = self.backend.complete(build_repair_prompt(question, evidence, raw))
            answer, why2 = self._attempt(raw2, evidence)
            diag.update({k: v for k, v in why2.items() if v or k not in diag})
            diag["parse_ok"] = why2["parse_ok"] or why["parse_ok"]

        # Salvage: the content is grounded (valid citations) but the quote was
        # paraphrased. Drop the quote rather than discarding a good answer.
        if answer is None and diag.get("_candidate") is not None:
            cand = diag.pop("_candidate")
            if cand is not None and diag["cites_ok"]:
                cand.supporting_quote = None
                answer = cand
                diag["salvaged"] = True
        diag.pop("_candidate", None)

        if answer is None:
            diag["fallback"] = True
            answer = Answer(status="uncertain",
                            answer="Unable to produce a grounded answer.",
                            evidence_strength="weak")

        self.last_diagnostics = diag
        return answer

    @staticmethod
    def _attempt(raw: str, evidence: list[RetrievedChunk]) -> tuple[Answer | None, dict]:
        from clause_rag.generate.validate import citations_valid, quote_valid

        why = {"parse_ok": False, "cites_ok": False, "quote_ok": False,
               "_candidate": None}
        try:
            answer = Answer(**json.loads(_extract_json(raw)))
        except Exception:
            return None, why

        why["parse_ok"] = True
        why["cites_ok"] = citations_valid(answer, evidence)
        why["quote_ok"] = quote_valid(answer, evidence)
        why["_candidate"] = answer

        if validate(answer, evidence):
            return answer, why
        return None, why
