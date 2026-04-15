"""
FAISS-based vector store with JSON metadata persistence.

Design decisions:
    - IndexFlatIP (Inner Product) with normalized vectors ≡ cosine similarity.
    - Exact search (no approximate index) — acceptable for < 100 K vectors
      where recall matters more than sub-millisecond latency.
    - Thread-safe via a reentrant lock so background ingestion and
      concurrent queries don't corrupt the index.
    - Metadata stored as a JSON sidecar; FAISS only stores float vectors.
"""
import json
import logging
import threading
import numpy as np
import faiss
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from app.config import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    EMBEDDING_DIMENSION,
    SIMILARITY_THRESHOLD,
)

logger = logging.getLogger(__name__)


class VectorStore:
    """Thread-safe FAISS vector store with disk-backed metadata."""

    def __init__(self):
        self._lock = threading.RLock()
        self._index: Optional[faiss.IndexFlatIP] = None
        self._metadata: List[Dict] = []
        self._load_or_create()

    # ── Initialization ──────────────────────────────────────────────

    def _load_or_create(self):
        """Load an existing index from disk, or create a fresh one."""
        index_path = Path(FAISS_INDEX_PATH)
        metadata_path = Path(METADATA_PATH)

        if index_path.exists() and metadata_path.exists():
            try:
                self._index = faiss.read_index(str(index_path))
                with open(metadata_path, "r", encoding="utf-8") as f:
                    self._metadata = json.load(f)
                logger.info(
                    f"Loaded FAISS index with {self._index.ntotal} vectors"
                )
                return
            except Exception as e:
                logger.error(f"Error loading index: {e}. Creating new one.")

        self._create_new_index()

    def _create_new_index(self):
        """Create an empty FAISS IndexFlatIP."""
        self._index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
        self._metadata = []
        logger.info(f"Created new FAISS index (dim={EMBEDDING_DIMENSION})")

    # ── Write operations ────────────────────────────────────────────

    def add_vectors(self, embeddings: np.ndarray, metadata_list: List[Dict]):
        """
        Add vectors with associated metadata to the store.

        Args:
            embeddings: Array of shape (n, EMBEDDING_DIMENSION), dtype float32.
            metadata_list: One metadata dict per vector.
        """
        with self._lock:
            if embeddings.shape[1] != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected dim {EMBEDDING_DIMENSION}, "
                    f"got {embeddings.shape[1]}"
                )

            self._index.add(embeddings)
            self._metadata.extend(metadata_list)
            self._save()

            logger.info(
                f"Added {len(metadata_list)} vectors. "
                f"Total: {self._index.ntotal}"
            )

    def delete_document(self, document_id: str):
        """
        Remove all vectors belonging to a document.

        FAISS IndexFlat does not support deletion, so we rebuild the
        entire index from the remaining vectors.
        """
        with self._lock:
            keep_indices = [
                i
                for i, meta in enumerate(self._metadata)
                if meta["document_id"] != document_id
            ]

            if len(keep_indices) == len(self._metadata):
                return  # nothing to delete

            if not keep_indices:
                self._create_new_index()
                self._save()
                return

            # Reconstruct vectors for kept indices
            vectors = np.array(
                [self._index.reconstruct(i) for i in keep_indices],
                dtype=np.float32,
            )
            self._metadata = [self._metadata[i] for i in keep_indices]
            self._create_new_index()
            self._index.add(vectors)
            self._save()

            logger.info(
                f"Deleted document {document_id}. "
                f"Remaining vectors: {self._index.ntotal}"
            )

    # ── Read operations ─────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Search for the most similar vectors.

        Args:
            query_vector: 1-D or 2-D query embedding.
            top_k: Number of results to return.
            document_ids: Optional filter — only return chunks from
                          these documents.

        Returns:
            List of (metadata_dict, cosine_similarity_score) tuples,
            sorted by descending similarity, filtered by threshold.
        """
        with self._lock:
            if self._index.ntotal == 0:
                return []

            if query_vector.ndim == 1:
                query_vector = query_vector.reshape(1, -1)

            # Over-fetch when filtering so we don't miss relevant results
            search_k = min(
                top_k * 4 if document_ids else top_k,
                self._index.ntotal,
            )

            scores, indices = self._index.search(query_vector, search_k)

            results: List[Tuple[Dict, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:
                    continue

                meta = self._metadata[idx]

                if document_ids and meta["document_id"] not in document_ids:
                    continue

                if score < SIMILARITY_THRESHOLD:
                    continue

                results.append((meta, float(score)))

                if len(results) >= top_k:
                    break

            return results

    # ── Persistence ─────────────────────────────────────────────────

    def _save(self):
        """Persist the FAISS index and metadata JSON to disk."""
        try:
            faiss.write_index(self._index, FAISS_INDEX_PATH)
            with open(METADATA_PATH, "w", encoding="utf-8") as f:
                json.dump(self._metadata, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error saving index: {e}")
            raise

    # ── Properties ──────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal if self._index else 0

    @property
    def is_loaded(self) -> bool:
        return self._index is not None

    def get_document_ids(self) -> List[str]:
        """Return the set of unique document IDs in the store."""
        return list({meta["document_id"] for meta in self._metadata})


# ── Module-level singleton ──────────────────────────────────────────
vector_store = VectorStore()
