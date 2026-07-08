"""One-command setup: ingest, embed, and verify index."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.embed import build_index  # noqa: E402
from src.evaluate import evaluate_retrieval_only  # noqa: E402
from src.ingest import run_ingest  # noqa: E402


def main():
    print("=" * 50)
    print("EvidenceBot Setup")
    print("=" * 50)

    print("\n[1/3] Ingesting documents...")
    chunks = run_ingest()

    print("\n[2/3] Building vector index (first run downloads ~80MB model)...")
    build_index(chunks)

    print("\n[3/3] Running retrieval benchmark...")
    metrics = evaluate_retrieval_only()
    print(f"Retrieval recall@k: {metrics['retrieval_recall_at_k']:.0%} ({metrics['hits']}/{metrics['total']})")

    print("\n" + "=" * 50)
    print("Setup complete!")
    print("=" * 50)
    print("\nNext steps:")
    print("  1. Install Ollama: https://ollama.com")
    print("  2. Pull model:     ollama pull phi3:mini")
    print("  3. Run the app:    streamlit run app/streamlit_app.py")
    print("  4. Run full eval:  python -m src.evaluate")


if __name__ == "__main__":
    main()
