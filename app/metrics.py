"""
Metrics tracking module for monitoring RAG system performance.

Tracks:
    - Query latency (end-to-end, retrieval, generation)
    - Retrieval similarity scores
    - Ingestion latency and chunk counts
    - P95 latency for tail-latency awareness

All operations are thread-safe for concurrent access from
background tasks and request handlers.
"""
import threading
from typing import Dict, List
from dataclasses import dataclass, field


@dataclass
class MetricsStore:
    """Thread-safe in-memory metrics aggregator."""

    _lock: threading.Lock = field(default_factory=threading.Lock)

    # Latency tracking (milliseconds)
    query_latencies: List[float] = field(default_factory=list)
    retrieval_latencies: List[float] = field(default_factory=list)
    generation_latencies: List[float] = field(default_factory=list)
    ingestion_latencies: List[float] = field(default_factory=list)

    # Quality tracking
    similarity_scores: List[float] = field(default_factory=list)

    # Counters
    total_queries: int = 0
    total_documents: int = 0
    total_chunks: int = 0

    def record_query(
        self,
        query_latency_ms: float,
        retrieval_latency_ms: float,
        generation_latency_ms: float,
        scores: List[float],
    ):
        """Record metrics for a single query."""
        with self._lock:
            self.query_latencies.append(query_latency_ms)
            self.retrieval_latencies.append(retrieval_latency_ms)
            self.generation_latencies.append(generation_latency_ms)
            self.similarity_scores.extend(scores)
            self.total_queries += 1

    def record_ingestion(self, latency_ms: float, num_chunks: int):
        """Record metrics for a document ingestion."""
        with self._lock:
            self.ingestion_latencies.append(latency_ms)
            self.total_documents += 1
            self.total_chunks += num_chunks

    def get_summary(self) -> Dict:
        """Return an aggregated metrics summary."""
        with self._lock:

            def _safe_avg(lst: List[float]) -> float:
                return round(sum(lst) / len(lst), 2) if lst else 0.0

            def _p95(lst: List[float]) -> float:
                if not lst:
                    return 0.0
                sorted_lst = sorted(lst)
                idx = int(len(sorted_lst) * 0.95)
                return round(sorted_lst[min(idx, len(sorted_lst) - 1)], 2)

            return {
                "total_documents": self.total_documents,
                "total_chunks": self.total_chunks,
                "total_queries": self.total_queries,
                "avg_query_latency_ms": _safe_avg(self.query_latencies),
                "p95_query_latency_ms": _p95(self.query_latencies),
                "avg_retrieval_latency_ms": _safe_avg(self.retrieval_latencies),
                "avg_generation_latency_ms": _safe_avg(
                    self.generation_latencies
                ),
                "avg_ingestion_latency_ms": _safe_avg(
                    self.ingestion_latencies
                ),
                "avg_retrieval_similarity": round(
                    (
                        sum(self.similarity_scores)
                        / len(self.similarity_scores)
                    )
                    if self.similarity_scores
                    else 0.0,
                    4,
                ),
                "recent_similarity_scores": [
                    round(s, 4) for s in self.similarity_scores[-10:]
                ],
            }


# ── Module-level singleton ──────────────────────────────────────────
metrics = MetricsStore()
