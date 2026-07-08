"""End-to-end RAG pipeline."""

from dataclasses import dataclass

from src.generate import GeneratedAnswer, check_ollama_available, generate_answer
from src.retrieve import HybridRetriever, RetrievedChunk, get_retriever
from src.verify import VerificationResult, verify_answer


@dataclass
class PipelineResult:
    question: str
    answer: str
    citations: list[str]
    chunks: list[RetrievedChunk]
    verification: VerificationResult
    refused: bool
    model: str


def ask(question: str, retriever: HybridRetriever | None = None) -> PipelineResult:
    retriever = retriever or get_retriever()
    chunks = retriever.retrieve(question)
    generated: GeneratedAnswer = generate_answer(question, chunks)
    verification = verify_answer(generated.answer, generated.citations, chunks)

    return PipelineResult(
        question=question,
        answer=generated.answer,
        citations=generated.citations,
        chunks=chunks,
        verification=verification,
        refused=generated.refused,
        model=generated.model,
    )


def format_result(result: PipelineResult) -> str:
    lines = [
        f"Q: {result.question}",
        f"A: {result.answer}",
        f"Faithfulness: {result.verification.faithfulness_score:.0%}",
        f"Verified: {'Yes' if result.verification.passed else 'No'}",
    ]
    if result.citations:
        lines.append(f"Citations: {', '.join(result.citations)}")
    return "\n".join(lines)
