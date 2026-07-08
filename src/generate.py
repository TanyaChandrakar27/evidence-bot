"""LLM answer generation with citations via Ollama."""

import re
from dataclasses import dataclass

import ollama

from src.config import MIN_RETRIEVAL_SCORE, OLLAMA_HOST, OLLAMA_MODEL
from src.retrieve import RetrievedChunk

SYSTEM_PROMPT = """You are EvidenceBot, a student finance assistant. Use ONLY the provided context to answer.
- Cite sources with [chunk_id] tags from the context labels.
- Be concise (2-4 sentences).
- Do not invent facts not found in the context.
- Only say "I don't have enough evidence to answer that." if the context is completely unrelated to the question."""


@dataclass
class GeneratedAnswer:
    answer: str
    citations: list[str]
    refused: bool
    model: str


def _format_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[{c.chunk_id}] (Source: {c.title})\n{c.text}")
    return "\n\n---\n\n".join(parts)


def _extract_citations(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\[([a-z0-9_]+)\]", text)))


def check_ollama_available() -> tuple[bool, str]:
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        listed = client.list()
        models = []
        for m in listed.models:
            name = getattr(m, "model", None) or getattr(m, "name", "")
            models.append(name)
        if not any(OLLAMA_MODEL.split(":")[0] in m for m in models):
            return False, (
                f"Model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}"
            )
        return True, "ok"
    except Exception as e:
        return False, (
            f"Ollama not running. Install from https://ollama.com and run: "
            f"ollama pull {OLLAMA_MODEL}. Error: {e}"
        )


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    model: str = OLLAMA_MODEL,
) -> GeneratedAnswer:
    if not chunks or chunks[0].score < MIN_RETRIEVAL_SCORE:
        return GeneratedAnswer(
            answer="I don't have enough evidence to answer that.",
            citations=[],
            refused=True,
            model=model,
        )

    context = _format_context(chunks)
    user_prompt = f"""Here are the only sources you may use to answer. Each source has an ID in brackets:

{context}

Based ONLY on the sources above, answer this question and cite the relevant source IDs like [chunk_id]:

Question: {question}

Answer:"""

    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.1, "num_predict": 400},
    )
    answer = (getattr(response.message, "content", None) or response["message"]["content"]).strip()
    citations = _extract_citations(answer)
    refused = "don't have enough evidence" in answer.lower()

    return GeneratedAnswer(
        answer=answer,
        citations=citations,
        refused=refused,
        model=model,
    )
