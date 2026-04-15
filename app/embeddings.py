"""
Embedding generation module using sentence-transformers.

Model: all-MiniLM-L6-v2
    - 384 dimensions
    - ~22 M parameters (fast on CPU)
    - Trained on 1B+ sentence pairs
    - No API key required — runs fully locally

Embeddings are L2-normalized so that inner-product search in FAISS
is equivalent to cosine similarity.
"""
import logging
import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL, EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)

# ── Singleton model instance ────────────────────────────────────────
_model: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    """
    Get or lazily initialize the embedding model.

    The model is loaded once and cached for the lifetime of the process.
    First call will download the model (~80 MB) if not already cached.
    """
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL} ...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info(
            f"Model loaded successfully (dimension={EMBEDDING_DIMENSION})"
        )
    return _model


def generate_embeddings(
    texts: List[str], batch_size: int = 32
) -> np.ndarray:
    """
    Generate normalized embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.
        batch_size: Batch size for encoding (tune for memory/speed).

    Returns:
        np.ndarray of shape (len(texts), EMBEDDING_DIMENSION), dtype float32.
        Each row is a unit vector (L2-normalized).
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,  # unit vectors for cosine sim via IP
    )
    return np.array(embeddings, dtype=np.float32)


def generate_query_embedding(query: str) -> np.ndarray:
    """Generate a single normalized embedding for a query string."""
    return generate_embeddings([query])[0]


def is_model_loaded() -> bool:
    """Check whether the embedding model has been initialized."""
    return _model is not None
