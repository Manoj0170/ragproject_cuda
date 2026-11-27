"""End-to-end: retrieve -> generate -> validate, with a scorecard."""

from clause_rag.generate.generator import Generator
from clause_rag.generate.validate import scorecard
from clause_rag.retrieve.pipeline import HybridRetriever
from clause_rag.schemas import Answer


class ClauseRAG:
    def __init__(self, retriever: HybridRetriever | None = None,
                 generator: Generator | None = None):
        self.retriever = retriever or HybridRetriever()
        self.generator = generator or Generator()

    def ask(self, question: str, contract_id: str | None = None,
            categories: list[str] | None = None,
            category_hint: str | None = None) -> dict:
        evidence = self.retriever.retrieve(question, contract_id=contract_id,
                                           categories=categories)
        answer: Answer = self.generator.generate(question, evidence, category_hint)
        return {"question": question, "answer": answer, "evidence": evidence,
                "scorecard": scorecard(answer, evidence)}
