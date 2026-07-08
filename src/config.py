"""Project configuration — tuned for 8GB RAM laptops."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"

# Lightweight embedding model (~80MB)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Ollama model — llama3.2:1b is fast and lightweight
OLLAMA_MODEL = "llama3.2:1b"
OLLAMA_HOST = "http://localhost:11434"

# Chunking
CHUNK_SIZE = 1200  # characters (~300 tokens)
CHUNK_OVERLAP = 200

# Retrieval
TOP_K_VECTOR = 10
TOP_K_BM25 = 10
TOP_K_FINAL = 4
HYBRID_VECTOR_WEIGHT = 0.6
HYBRID_BM25_WEIGHT = 0.4

# Verification
MIN_FAITHFULNESS_SCORE = 0.45
MIN_RETRIEVAL_SCORE = 0.25

COLLECTION_NAME = "student_finance"
