"""Ingest and chunk student finance documents."""

import json
import re
from pathlib import Path

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_PROCESSED, DATA_RAW

# Optional: fetch additional pages from public sources
PUBLIC_URLS = [
    (
        "https://studentaid.gov/help-center/answers/article/what-is-fafsa",
        "fafsa_overview_web.html",
    ),
]


def _extract_source_url(text: str) -> str:
    match = re.search(r"\*\*Source:\*\*\s*(.+)", text)
    if match:
        source = match.group(1).strip()
        if "studentaid.gov" in source.lower():
            return "https://studentaid.gov"
        if "ftc" in source.lower():
            return "https://consumer.ftc.gov"
        if "cfpb" in source.lower():
            return "https://www.consumerfinance.gov"
        return source
    return "https://studentaid.gov"


def _extract_title(text: str, filename: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return filename.replace("_", " ").replace(".md", "").title()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if end < len(text):
            break_at = chunk.rfind("\n\n")
            if break_at > chunk_size // 2:
                end = start + break_at
                chunk = text[start:end]

        chunks.append(chunk.strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return [c for c in chunks if c]


def load_markdown_files(raw_dir: Path = DATA_RAW) -> list[dict]:
    documents: list[dict] = []
    for path in sorted(raw_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = _extract_title(text, path.name)
        source_url = _extract_source_url(text)
        documents.append(
            {
                "doc_id": path.stem,
                "title": title,
                "source_url": source_url,
                "filename": path.name,
                "text": text,
            }
        )
    return documents


def build_chunks(documents: list[dict] | None = None) -> list[dict]:
    if documents is None:
        documents = load_markdown_files()

    chunks: list[dict] = []
    for doc in documents:
        for i, chunk in enumerate(chunk_text(doc["text"])):
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}_{i}",
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "source_url": doc["source_url"],
                    "chunk_index": i,
                    "text": chunk,
                }
            )
    return chunks


def save_chunks(chunks: list[dict], output_path: Path = DATA_PROCESSED / "chunks.json") -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def run_ingest() -> list[dict]:
    chunks = build_chunks()
    save_chunks(chunks)
    print(f"Ingested {len(chunks)} chunks from {len(load_markdown_files())} documents.")
    return chunks


if __name__ == "__main__":
    run_ingest()
