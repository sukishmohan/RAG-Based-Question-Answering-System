"""
Background document ingestion pipeline.

Pipeline steps (runs as a FastAPI BackgroundTask):
    1. Parse document (PDF / TXT)
    2. Chunk text with recursive character splitting
    3. Generate embeddings (sentence-transformers)
    4. Store vectors + metadata in FAISS

The document_registry dict tracks the status of every upload
so clients can poll for completion.
"""
import time
import logging
from typing import Dict
from datetime import datetime, timezone

from app.document_parser import parse_document
from app.chunking import chunk_text, create_chunk_metadata
from app.embeddings import generate_embeddings
from app.vector_store import vector_store
from app.metrics import metrics
from app.config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)

# ── In-memory document status registry ──────────────────────────────
document_registry: Dict[str, Dict] = {}


def register_document(document_id: str, filename: str, file_path: str):
    """Register a new document as PENDING before background ingestion."""
    document_registry[document_id] = {
        "document_id": document_id,
        "filename": filename,
        "file_path": file_path,
        "status": "pending",
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "num_chunks": None,
        "ingestion_time_seconds": None,
        "error": None,
    }


def ingest_document(document_id: str):
    """
    Background task: process and ingest a document end-to-end.

    This function is designed to be passed to
    ``BackgroundTasks.add_task()``. It mutates the document_registry
    entry in place so the status endpoint can report progress.
    """
    if document_id not in document_registry:
        logger.error(f"Document {document_id} not found in registry")
        return

    doc = document_registry[document_id]
    doc["status"] = "processing"
    start_time = time.time()

    try:
        # ── Step 1: Parse ───────────────────────────────────────────
        logger.info(f"[{document_id}] Parsing: {doc['filename']}")
        text = parse_document(doc["file_path"])
        logger.info(f"[{document_id}] Extracted {len(text)} characters")

        # ── Step 2: Chunk ───────────────────────────────────────────
        logger.info(
            f"[{document_id}] Chunking "
            f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
        )
        chunks = chunk_text(
            text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        logger.info(f"[{document_id}] Created {len(chunks)} chunks")

        if not chunks:
            raise ValueError("No chunks created — document may be empty")

        # ── Step 3: Embed ───────────────────────────────────────────
        logger.info(f"[{document_id}] Generating embeddings …")
        embeddings = generate_embeddings(chunks)
        logger.info(
            f"[{document_id}] Generated {embeddings.shape[0]} embeddings"
        )

        # ── Step 4: Store ───────────────────────────────────────────
        metadata_list = create_chunk_metadata(
            chunks, document_id, doc["filename"]
        )
        vector_store.add_vectors(embeddings, metadata_list)

        # ── Finalize ────────────────────────────────────────────────
        elapsed = time.time() - start_time
        doc["status"] = "completed"
        doc["num_chunks"] = len(chunks)
        doc["ingestion_time_seconds"] = round(elapsed, 2)

        metrics.record_ingestion(elapsed * 1000, len(chunks))

        logger.info(
            f"[{document_id}] ✓ Ingestion complete: "
            f"{len(chunks)} chunks in {elapsed:.2f}s"
        )

    except Exception as e:
        elapsed = time.time() - start_time
        doc["status"] = "failed"
        doc["error"] = str(e)
        doc["ingestion_time_seconds"] = round(elapsed, 2)
        logger.error(f"[{document_id}] ✗ Ingestion failed: {e}")
