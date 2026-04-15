# RAG-Based Question Answering System

A production-ready Retrieval-Augmented Generation (RAG) API that lets users upload documents (PDF / TXT), automatically chunks and embeds them, and answers natural-language questions grounded in the uploaded content.

---

## Architecture Overview

```
┌──────────────┐     ┌─────────────────────────────────────────────┐
│   Client     │     │              FastAPI Server                  │
│  (curl/UI)   │     │                                             │
│              │ ──► │  POST /documents/upload                     │
│              │     │    │                                        │
│              │     │    ▼                                        │
│              │     │  ┌──────────────────────────────────────┐   │
│              │     │  │  Background Ingestion Pipeline       │   │
│              │     │  │  ┌────────┐ ┌────────┐ ┌─────────┐  │   │
│              │     │  │  │ Parse  │→│ Chunk  │→│ Embed   │  │   │
│              │     │  │  │PDF/TXT │ │500char │ │MiniLM   │  │   │
│              │     │  │  └────────┘ └────────┘ └────┬────┘  │   │
│              │     │  └─────────────────────────────┼────────┘   │
│              │     │                                ▼            │
│              │     │                          ┌──────────┐       │
│              │     │                          │  FAISS   │       │
│              │     │                          │  Index   │       │
│              │     │                          └────┬─────┘       │
│              │     │                               │             │
│              │ ──► │  POST /query                   │             │
│              │     │    │  embed query ──► search ──┘             │
│              │     │    ▼                                        │
│              │     │  ┌───────────────────┐                      │
│              │     │  │  Groq LLM API     │                      │
│              │     │  │  (Llama 3.1 8B)   │                      │
│              │     │  └───────┬───────────┘                      │
│              │ ◄── │          ▼                                   │
│              │     │   answer + sources + metrics                 │
└──────────────┘     └─────────────────────────────────────────────┘
```

---

## Tech Stack

| Component            | Technology                          | Justification                                           |
|----------------------|-------------------------------------|---------------------------------------------------------|
| **API Framework**    | FastAPI                             | Async, auto-docs (Swagger), Pydantic validation         |
| **Embeddings**       | sentence-transformers (MiniLM-L6-v2)| 384-dim, runs on CPU, no API key needed                 |
| **Vector Store**     | FAISS (IndexFlatIP)                 | Exact cosine similarity, simple, fast for <100K vectors  |
| **LLM**             | Groq API (Llama 3.1 8B Instant)    | Free tier, fast inference, no GPU required locally      |
| **Rate Limiting**    | slowapi                             | Lightweight, integrates natively with FastAPI            |
| **Document Parsing** | PyPDF2                              | Pure Python, no system dependencies                     |

---

## Project Structure

```
intern/
├── app/
│   ├── __init__.py           # Package marker
│   ├── main.py               # FastAPI app, all routes
│   ├── config.py             # Centralized configuration
│   ├── models.py             # Pydantic request/response models
│   ├── document_parser.py    # PDF and TXT parsing
│   ├── chunking.py           # Recursive character text splitting
│   ├── embeddings.py         # Sentence-transformer embeddings
│   ├── vector_store.py       # FAISS index + JSON metadata
│   ├── llm.py                # Groq/LLM integration
│   ├── ingestion.py          # Background ingestion pipeline
│   └── metrics.py            # Performance metrics tracking
├── uploads/                  # Uploaded documents (auto-created)
├── data/                     # FAISS index + metadata (auto-created)
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── EXPLANATIONS.md           # Design decisions & analysis
```

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- A free [Groq API key](https://console.groq.com)

### 1. Clone the Repository

```bash
git clone <repository-url>
cd intern
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
copy .env.example .env    # Windows
# cp .env.example .env    # macOS/Linux
```

Edit `.env` and add your Groq API key:

```
GROQ_API_KEY=gsk_your_key_here
```

### 5. Run the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.
Interactive docs at `http://localhost:8000/docs`.

> **Note:** On first startup, the embedding model (~80 MB) will be downloaded automatically.

---

## API Reference

### Documents

#### Upload a Document

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@document.pdf"
```

**Response:**
```json
{
  "document_id": "a1b2c3d4-...",
  "filename": "document.pdf",
  "status": "pending",
  "message": "Document uploaded. Ingestion started in background."
}
```

#### Check Ingestion Status

```bash
curl http://localhost:8000/documents/{document_id}/status
```

**Response:**
```json
{
  "document_id": "a1b2c3d4-...",
  "filename": "document.pdf",
  "status": "completed",
  "num_chunks": 42,
  "ingestion_time_seconds": 3.14
}
```

#### List All Documents

```bash
curl http://localhost:8000/documents
```

#### Delete a Document

```bash
curl -X DELETE http://localhost:8000/documents/{document_id}
```

### Query

#### Ask a Question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of the document?",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "answer": "Based on the provided context...",
  "question": "What is the main topic of the document?",
  "retrieved_chunks": [
    {
      "chunk_text": "...",
      "source_document": "document.pdf",
      "document_id": "a1b2c3d4-...",
      "chunk_index": 7,
      "similarity_score": 0.8234
    }
  ],
  "num_chunks_retrieved": 5,
  "query_latency_ms": 1523.45,
  "retrieval_latency_ms": 12.34,
  "generation_latency_ms": 1510.11
}
```

**Optional:** Filter by specific documents:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Summarize the key findings",
    "top_k": 3,
    "document_ids": ["a1b2c3d4-...", "e5f6g7h8-..."]
  }'
```

### System

#### Health Check

```bash
curl http://localhost:8000/health
```

#### Performance Metrics

```bash
curl http://localhost:8000/metrics
```

**Response:**
```json
{
  "total_documents": 3,
  "total_chunks": 127,
  "total_queries": 15,
  "avg_query_latency_ms": 1450.23,
  "p95_query_latency_ms": 2100.50,
  "avg_retrieval_latency_ms": 8.45,
  "avg_generation_latency_ms": 1440.12,
  "avg_retrieval_similarity": 0.6823,
  "recent_similarity_scores": [0.82, 0.76, 0.71, 0.68, 0.55]
}
```

---

## Rate Limits

| Endpoint              | Limit        |
|-----------------------|--------------|
| `POST /documents/upload` | 5 / minute  |
| `POST /query`            | 10 / minute |

Exceeding the limit returns **HTTP 429 Too Many Requests**.

---

## Design Decisions

See [EXPLANATIONS.md](EXPLANATIONS.md) for detailed explanations of:

- Chunk size selection rationale
- A retrieval failure case observed during development
- Metrics tracked and why

---

## License

MIT
