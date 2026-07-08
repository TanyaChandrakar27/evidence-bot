# EvidenceBot

**Citation-verified RAG for student finance** — a free, local LLM project that answers questions about federal student aid with source citations and hallucination checks.

Built for students with **no API budget**: runs entirely on your laptop using Ollama, ChromaDB, and sentence-transformers.

---

## What it does

1. **Retrieves** relevant passages from a student finance knowledge base (FAFSA, loans, grants, scams, repayment)
2. **Generates** answers with inline `[chunk_id]` citations using a local LLM
3. **Verifies** each claim against retrieved sources and reports a faithfulness score
4. **Refuses** to answer when evidence is insufficient

---

## Architecture

```
User Question
     │
     ▼
┌─────────────┐     ┌──────────────┐
│ Hybrid      │────▶│ Top-K chunks │
│ BM25+Vector │     └──────┬───────┘
└─────────────┘            │
                           ▼
                    ┌──────────────┐
                    │ Ollama LLM   │
                    │ + citations  │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ Verification │
                    │ layer        │
                    └──────────────┘
```

---

## Requirements

- Python 3.10+
- 8GB RAM (tested with `phi3:mini` ~2.3GB)
- [Ollama](https://ollama.com) installed

---

## Quick start

### 1. Clone / open project and create a virtual environment

```bash
cd evidence-bot
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 2. Install dependencies

On 8GB RAM laptops, install the CPU-only PyTorch build first (saves memory and disk):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> First install may take 10–20 minutes while PyTorch and embedding models download.

### 3. Build the search index

```bash
python scripts/setup_pipeline.py
```

First run downloads the embedding model (~80MB). Takes 1–2 minutes.

### 4. Install and pull the LLM

```bash
# Install Ollama from https://ollama.com, then:
ollama pull phi3:mini
```

### 5. Launch the app

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## Run evaluation

```bash
# Retrieval only (no Ollama needed)
python -m src.evaluate --retrieval-only

# Full pipeline benchmark (20 questions)
python -m src.evaluate
```

Results are saved to `benchmarks/eval_results.json`.

---

## Project structure

```
evidence-bot/
├── app/streamlit_app.py    # Web UI
├── benchmarks/qa_pairs.json # 20 evaluation questions
├── data/raw/               # Student finance corpus (10 docs)
├── scripts/setup_pipeline.py
├── src/
│   ├── ingest.py           # Chunk documents
│   ├── embed.py            # ChromaDB indexing
│   ├── retrieve.py         # Hybrid BM25 + vector search
│   ├── generate.py         # Ollama answer generation
│   ├── verify.py           # Claim verification
│   ├── evaluate.py         # Benchmark runner
│   └── pipeline.py         # End-to-end orchestration
└── requirements.txt
```

---

## Resume bullet points

- Built a citation-verified RAG pipeline for student finance Q&A using hybrid retrieval (BM25 + vector) and local LLMs via Ollama — zero API cost
- Implemented claim-level hallucination detection with faithfulness scoring and refusal when evidence is insufficient
- Evaluated on a 20-question benchmark measuring retrieval recall, answer faithfulness, and citation accuracy

---

## Data sources

Content is based on publicly available information from:

- [Federal Student Aid (studentaid.gov)](https://studentaid.gov)
- [Federal Trade Commission — Consumer Advice](https://consumer.ftc.gov)

This project is for educational purposes and is **not** financial advice.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Ollama not running` | Start Ollama app, then `ollama pull phi3:mini` |
| Slow answers | Normal on 8GB RAM; `phi3:mini` takes 15–30s per question |
| Out of memory | Close other apps; try `ollama pull llama3.2:1b` and set `OLLAMA_MODEL` in `src/config.py` |
| Index not found | Run `python scripts/setup_pipeline.py` |

---

## License

MIT — free to use for learning and portfolio projects.
