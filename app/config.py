"""
Configuration settings for the RAG Question Answering system.

All tunable parameters are centralized here for easy experimentation.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
DATA_DIR = BASE_DIR / "data"

# Auto-create directories
UPLOAD_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# ── Chunking Configuration ──────────────────────────────────────────
# 500 characters ≈ 80-100 words ≈ 3-5 sentences.
# See EXPLANATIONS.md for detailed rationale.
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 100       # overlap between consecutive chunks

# ── Embedding Configuration ─────────────────────────────────────────
# all-MiniLM-L6-v2: 384-dim, fast, good quality, runs on CPU
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ── LLM Configuration ───────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
LLM_TEMPERATURE = 0.3    # Low temperature for factual answers
LLM_MAX_TOKENS = 1024

# ── Rate Limiting ────────────────────────────────────────────────────
RATE_LIMIT_QUERY = "10/minute"
RATE_LIMIT_UPLOAD = "5/minute"

# ── FAISS Persistence ───────────────────────────────────────────────
FAISS_INDEX_PATH = str(DATA_DIR / "faiss.index")
METADATA_PATH = str(DATA_DIR / "metadata.json")

# ── Retrieval Parameters ────────────────────────────────────────────
TOP_K = 5                   # Default number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.25 # Minimum cosine similarity to include

# ── Upload Constraints ──────────────────────────────────────────────
SUPPORTED_FORMATS = {".pdf", ".txt"}
MAX_FILE_SIZE_MB = 50
