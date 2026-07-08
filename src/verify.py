"""Post-generation claim verification against retrieved sources."""

import re
from dataclasses import dataclass

from src.config import MIN_FAITHFULNESS_SCORE
from src.retrieve import RetrievedChunk


@dataclass
class VerificationResult:
    faithfulness_score: float
    supported_claims: int
    total_claims: int
    unsupported_claims: list[str]
    valid_citations: list[str]
    invalid_citations: list[str]
    passed: bool


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]+\]", "", text)
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def _content_words(text: str) -> set[str]:
    stop = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "to", "of", "in",
        "for", "on", "with", "at", "by", "from", "as", "into", "through",
        "during", "before", "after", "and", "or", "but", "if", "than", "that",
        "this", "these", "those", "it", "its", "you", "your", "they", "their",
        "we", "our", "not", "no", "also", "only", "about", "when", "while",
        "who", "which", "what", "how", "where", "there", "here", "such",
    }
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {w for w in words if w not in stop}


def _claim_supported(claim: str, source_text: str, threshold: float = 0.35) -> bool:
    claim_words = _content_words(claim)
    if not claim_words:
        return True
    source_words = _content_words(source_text)
    overlap = len(claim_words & source_words) / len(claim_words)
    return overlap >= threshold


def verify_answer(
    answer: str,
    citations: list[str],
    chunks: list[RetrievedChunk],
    min_score: float = MIN_FAITHFULNESS_SCORE,
) -> VerificationResult:
    chunk_map = {c.chunk_id: c.text for c in chunks}
    valid_citations = [c for c in citations if c in chunk_map]
    invalid_citations = [c for c in citations if c not in chunk_map]

    if "don't have enough evidence" in answer.lower():
        return VerificationResult(
            faithfulness_score=1.0,
            supported_claims=0,
            total_claims=0,
            unsupported_claims=[],
            valid_citations=[],
            invalid_citations=[],
            passed=True,
        )

    sentences = _split_sentences(answer)
    if not sentences:
        return VerificationResult(
            faithfulness_score=0.0,
            supported_claims=0,
            total_claims=0,
            unsupported_claims=[],
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            passed=False,
        )

    cited_sources = " ".join(chunk_map[c] for c in valid_citations) if valid_citations else ""
    all_sources = " ".join(c.text for c in chunks)

    supported = 0
    unsupported: list[str] = []
    for sentence in sentences:
        source = cited_sources if cited_sources else all_sources
        if _claim_supported(sentence, source):
            supported += 1
        else:
            unsupported.append(sentence)

    score = supported / len(sentences) if sentences else 0.0
    if invalid_citations:
        score *= 0.8

    return VerificationResult(
        faithfulness_score=round(score, 3),
        supported_claims=supported,
        total_claims=len(sentences),
        unsupported_claims=unsupported,
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        passed=score >= min_score and not invalid_citations,
    )
