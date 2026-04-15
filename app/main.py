"""
FastAPI application — RAG-based Question Answering API.

Endpoints:
    POST   /documents/upload        Upload a PDF or TXT document
    GET    /documents                List all uploaded documents
    GET    /documents/{id}/status    Check ingestion status
    DELETE /documents/{id}           Delete a document and its vectors
    POST   /query                    Ask a question (RAG pipeline)
    GET    /metrics                  View performance metrics
    GET    /health                   System health check
"""
import time
import uuid
import logging
from pathlib import Path

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Request,
    BackgroundTasks,
)
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.config import (
    UPLOAD_DIR,
    SUPPORTED_FORMATS,
    MAX_FILE_SIZE_MB,
    RATE_LIMIT_QUERY,
    RATE_LIMIT_UPLOAD,
)
from app.models import (
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    DocumentUploadResponse,
    DocumentStatusResponse,
    DocumentListItem,
    HealthResponse,
    IngestionStatus,
)
from app.ingestion import register_document, ingest_document, document_registry
from app.embeddings import generate_query_embedding, is_model_loaded
from app.vector_store import vector_store
from app.llm import generate_answer
from app.metrics import metrics

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Rate Limiter ─────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

# ── FastAPI Application ─────────────────────────────────────────────
app = FastAPI(
    title="RAG Question Answering API",
    description=(
        "Upload documents (PDF / TXT) and ask questions using "
        "Retrieval-Augmented Generation. Powered by FAISS + "
        "sentence-transformers + Llama 3.1 via Groq."
    ),
    version="1.0.0",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup ──────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """Pre-load the embedding model on startup to avoid first-request delay."""
    logger.info("=" * 60)
    logger.info("  RAG Question Answering API — Starting Up")
    logger.info("=" * 60)

    from app.embeddings import get_model

    get_model()  # triggers download / load

    logger.info(f"  FAISS index: {vector_store.total_vectors} vectors loaded")
    logger.info("  API is ready to accept requests")
    logger.info("=" * 60)


# ═════════════════════════════════════════════════════════════════════
#  HEALTH
# ═════════════════════════════════════════════════════════════════════


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check system health and component readiness."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        faiss_index_loaded=vector_store.is_loaded,
        embedding_model_loaded=is_model_loaded(),
        total_vectors=vector_store.total_vectors,
    )


# ═════════════════════════════════════════════════════════════════════
#  DOCUMENTS
# ═════════════════════════════════════════════════════════════════════


@app.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    tags=["Documents"],
)
@limiter.limit(RATE_LIMIT_UPLOAD)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a document for background ingestion.

    **Supported formats:** PDF, TXT
    The document is saved and then chunked + embedded in a background job.
    Poll ``/documents/{id}/status`` to track progress.
    """
    # Validate extension
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported format: '{ext}'. "
                f"Allowed: {', '.join(SUPPORTED_FORMATS)}"
            ),
        )

    # Read and validate size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({size_mb:.1f} MB). Max: {MAX_FILE_SIZE_MB} MB",
        )

    # Save to uploads/
    document_id = str(uuid.uuid4())
    safe_filename = f"{document_id}_{file.filename}"
    file_path = UPLOAD_DIR / safe_filename

    with open(file_path, "wb") as f:
        f.write(content)

    # Register and kick off background ingestion
    register_document(document_id, file.filename, str(file_path))
    background_tasks.add_task(ingest_document, document_id)

    logger.info(f"Upload accepted: {file.filename} → {document_id}")

    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename,
        status=IngestionStatus.PENDING,
        message="Document uploaded. Ingestion started in background.",
    )


@app.get(
    "/documents/{document_id}/status",
    response_model=DocumentStatusResponse,
    tags=["Documents"],
)
async def get_document_status(document_id: str):
    """Get the ingestion status of a specific document."""
    if document_id not in document_registry:
        raise HTTPException(status_code=404, detail="Document not found")

    doc = document_registry[document_id]
    return DocumentStatusResponse(
        document_id=doc["document_id"],
        filename=doc["filename"],
        status=IngestionStatus(doc["status"]),
        num_chunks=doc["num_chunks"],
        ingestion_time_seconds=doc["ingestion_time_seconds"],
        error=doc["error"],
    )


@app.get(
    "/documents",
    response_model=list[DocumentListItem],
    tags=["Documents"],
)
async def list_documents():
    """List all uploaded documents and their statuses."""
    return [
        DocumentListItem(
            document_id=doc["document_id"],
            filename=doc["filename"],
            status=IngestionStatus(doc["status"]),
            uploaded_at=doc["uploaded_at"],
            num_chunks=doc["num_chunks"],
        )
        for doc in document_registry.values()
    ]


@app.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(document_id: str):
    """Delete a document, its file, and all associated vectors."""
    if document_id not in document_registry:
        raise HTTPException(status_code=404, detail="Document not found")

    # Remove vectors
    vector_store.delete_document(document_id)

    # Remove file
    doc = document_registry[document_id]
    file_path = Path(doc["file_path"])
    if file_path.exists():
        file_path.unlink()

    # Remove from registry
    del document_registry[document_id]

    logger.info(f"Deleted document {document_id}")
    return {"message": f"Document {document_id} deleted successfully"}


# ═════════════════════════════════════════════════════════════════════
#  QUERY (RAG Pipeline)
# ═════════════════════════════════════════════════════════════════════


@app.post("/query", response_model=QueryResponse, tags=["Query"])
@limiter.limit(RATE_LIMIT_QUERY)
async def query_documents(request: Request, query: QueryRequest):
    """
    Ask a question against ingested documents using RAG.

    **Pipeline:**
    1. Embed the query with sentence-transformers
    2. Retrieve top-k similar chunks from FAISS
    3. Generate an answer via LLM (Groq / Llama 3.1)

    Returns the answer, retrieved source chunks, and latency breakdown.
    """
    total_start = time.time()

    # Guard: no documents
    if vector_store.total_vectors == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents have been ingested yet. Upload documents first.",
        )

    # ── Step 1: Retrieve ────────────────────────────────────────────
    retrieval_start = time.time()
    query_embedding = generate_query_embedding(query.question)
    results = vector_store.search(
        query_embedding,
        top_k=query.top_k,
        document_ids=query.document_ids,
    )
    retrieval_ms = (time.time() - retrieval_start) * 1000

    if not results:
        raise HTTPException(
            status_code=404,
            detail=(
                "No relevant chunks found for your question. "
                "Try rephrasing or uploading more relevant documents."
            ),
        )

    # ── Step 2: Generate ────────────────────────────────────────────
    generation_start = time.time()

    context_chunks = []
    retrieved_chunks = []
    similarity_scores = []

    for meta, score in results:
        context_chunks.append({**meta, "similarity_score": score})
        retrieved_chunks.append(
            RetrievedChunk(
                chunk_text=meta["chunk_text"],
                source_document=meta["filename"],
                document_id=meta["document_id"],
                chunk_index=meta["chunk_index"],
                similarity_score=round(score, 4),
            )
        )
        similarity_scores.append(score)

    answer = generate_answer(query.question, context_chunks)
    generation_ms = (time.time() - generation_start) * 1000

    total_ms = (time.time() - total_start) * 1000

    # ── Record metrics ──────────────────────────────────────────────
    metrics.record_query(
        total_ms, retrieval_ms, generation_ms, similarity_scores
    )

    avg_sim = sum(similarity_scores) / len(similarity_scores)
    logger.info(
        f"Query answered in {total_ms:.0f}ms "
        f"(retrieval={retrieval_ms:.0f}ms, generation={generation_ms:.0f}ms, "
        f"chunks={len(results)}, avg_sim={avg_sim:.3f})"
    )

    return QueryResponse(
        answer=answer,
        question=query.question,
        retrieved_chunks=retrieved_chunks,
        num_chunks_retrieved=len(retrieved_chunks),
        query_latency_ms=round(total_ms, 2),
        retrieval_latency_ms=round(retrieval_ms, 2),
        generation_latency_ms=round(generation_ms, 2),
    )


# ═════════════════════════════════════════════════════════════════════
#  METRICS
# ═════════════════════════════════════════════════════════════════════


@app.get("/metrics", tags=["System"])
async def get_metrics():
    """View aggregated performance metrics (latency, similarity, counts)."""
    return metrics.get_summary()
