"""
LLM integration module using Groq API.

Uses Llama 3.1 8B Instant via Groq for fast, free-tier inference.
The prompt is carefully designed to:
    - Ground the LLM in the retrieved context only
    - Require source attribution
    - Gracefully handle insufficient context
"""
import logging
from groq import Groq
from typing import List, Dict
from app.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS

logger = logging.getLogger(__name__)

_client = None


def get_client() -> Groq:
    """Get or initialize the Groq client (singleton)."""
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Please add it to your .env file. "
                "Get a free key at https://console.groq.com"
            )
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


SYSTEM_PROMPT = """\
You are a precise, helpful question-answering assistant.
Your role is to answer questions based ONLY on the provided context documents.

Rules:
1. Answer based strictly on the provided context — do NOT use prior knowledge.
2. If the context does not contain enough information, say so clearly.
3. Cite which source(s) you used (by their source number).
4. Be concise but thorough.
5. If sources give conflicting information, acknowledge the conflict.
"""


def _build_context(context_chunks: List[Dict]) -> str:
    """Format retrieved chunks into a numbered context block."""
    parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("filename", "Unknown")
        score = chunk.get("similarity_score", 0)
        text = chunk.get("chunk_text", "")
        parts.append(
            f"[Source {i}: {source} | relevance: {score:.2f}]\n{text}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(question: str, context_chunks: List[Dict]) -> str:
    """
    Generate an answer using the LLM with retrieved context.

    Args:
        question: The user's question.
        context_chunks: List of chunk metadata dicts (must include
                        'chunk_text', 'filename', 'similarity_score').

    Returns:
        The LLM-generated answer string.

    Raises:
        ValueError: If the Groq API key is not configured.
    """
    context_str = _build_context(context_chunks)

    user_prompt = (
        f"Context Documents:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Provide a clear, well-structured answer based on the context above."
    )

    try:
        client = get_client()
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        answer = response.choices[0].message.content
        logger.info(f"LLM generated {len(answer)} chars")
        return answer

    except Exception as e:
        logger.error(f"LLM generation error: {e}")
        raise
