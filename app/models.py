"""
Pydantic models for request/response validation.

All API inputs are validated via Pydantic with field constraints
to ensure data integrity and provide clear error messages.
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


# ── Enums ────────────────────────────────────────────────────────────

class IngestionStatus(str, Enum):
    """Status of a document's ingestion pipeline."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# ── Document Models ─────────────────────────────────────────────────

class DocumentUploadResponse(BaseModel):
    """Response after uploading a document."""
    document_id: str
    filename: str
    status: IngestionStatus
    message: str


class DocumentStatusResponse(BaseModel):
    """Detailed status of a document's ingestion."""
    document_id: str
    filename: str
    status: IngestionStatus
    num_chunks: Optional[int] = None
    ingestion_time_seconds: Optional[float] = None
    error: Optional[str] = None


class DocumentListItem(BaseModel):
    """Summary info for document listing."""
    document_id: str
    filename: str
    status: IngestionStatus
    uploaded_at: str
    num_chunks: Optional[int] = None


# ── Query Models ────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Request to ask a question against ingested documents.

    Fields:
        question: The natural-language question (3-1000 chars).
        top_k: Number of chunks to retrieve for context (1-20).
        document_ids: Optional filter to restrict search to specific documents.
    """
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to ask against uploaded documents"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve for context"
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional: restrict search to these document IDs"
    )


class RetrievedChunk(BaseModel):
    """A single chunk retrieved during similarity search."""
    chunk_text: str
    source_document: str
    document_id: str
    chunk_index: int
    similarity_score: float


class QueryResponse(BaseModel):
    """Full response to a query, including answer, sources, and latency metrics."""
    answer: str
    question: str
    retrieved_chunks: List[RetrievedChunk]
    num_chunks_retrieved: int
    query_latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float


# ── System Models ───────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """System health check response."""
    status: str
    version: str
    faiss_index_loaded: bool
    embedding_model_loaded: bool
    total_vectors: int
