"""
Recursive character text splitting for document chunking.

Strategy: Split by the highest-priority separator first (paragraphs),
then fall back to sentences, clauses, words, and finally characters.
This preserves semantic coherence within each chunk.

Chunk Size Rationale (500 chars, 100 char overlap):
    See EXPLANATIONS.md for the detailed justification.
    Summary: 500 chars ≈ 80-100 words ≈ 3-5 sentences — large enough
    to retain context, small enough for precise retrieval. The 100-char
    overlap (20%) prevents information loss at chunk boundaries.
"""
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

# Separators ordered by semantic priority:
# paragraph > line break > sentence-ending > clause > word > character
SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]


def _split_text(text: str, separator: str) -> List[str]:
    """Split text by separator, keeping the separator attached to each part."""
    if separator == "":
        return list(text)

    parts = text.split(separator)
    result = []
    for i, part in enumerate(parts):
        if not part:
            continue
        # Re-attach separator to every part except the last
        if i < len(parts) - 1:
            result.append(part + separator)
        else:
            result.append(part)
    return result


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    separators: List[str] = None,
) -> List[str]:
    """
    Recursively chunk text using hierarchical separators.

    Algorithm:
        1. Find the highest-priority separator present in the text.
        2. Split the text by that separator.
        3. Greedily merge adjacent splits until adding the next would
           exceed chunk_size.
        4. If any single split is still larger than chunk_size, recurse
           with lower-priority separators.
        5. Apply overlap between consecutive chunks at the end.

    Args:
        text: The full text to chunk.
        chunk_size: Maximum characters per chunk (before overlap is added).
        chunk_overlap: Characters of overlap between consecutive chunks.
        separators: Custom separator hierarchy (defaults to SEPARATORS).

    Returns:
        List of text chunks with overlap applied.
    """
    if separators is None:
        separators = SEPARATORS.copy()

    if not text or not text.strip():
        return []

    # ── Find the best (highest-priority) separator ──────────────────
    separator = separators[-1]
    for sep in separators:
        if sep == "":
            separator = sep
            break
        if sep in text:
            separator = sep
            break

    # ── Split and greedily merge ────────────────────────────────────
    splits = _split_text(text, separator)
    final_chunks: List[str] = []
    current_chunk = ""

    for split in splits:
        # Would adding this split exceed the limit?
        if len(current_chunk) + len(split) > chunk_size:
            # Flush current chunk
            if current_chunk.strip():
                final_chunks.append(current_chunk.strip())

            # If the split itself exceeds chunk_size, recurse
            if len(split) > chunk_size and len(separators) > 1:
                sub_chunks = chunk_text(
                    split,
                    chunk_size=chunk_size,
                    chunk_overlap=0,        # overlap applied once at the end
                    separators=separators[1:],
                )
                final_chunks.extend(sub_chunks)
                current_chunk = ""
            elif len(split) > chunk_size:
                # Last-resort hard split (character level)
                for i in range(0, len(split), chunk_size):
                    piece = split[i : i + chunk_size].strip()
                    if piece:
                        final_chunks.append(piece)
                current_chunk = ""
            else:
                current_chunk = split
        else:
            current_chunk += split

    if current_chunk.strip():
        final_chunks.append(current_chunk.strip())

    # ── Apply overlap ───────────────────────────────────────────────
    if chunk_overlap > 0 and len(final_chunks) > 1:
        overlapped = [final_chunks[0]]
        for i in range(1, len(final_chunks)):
            prev = final_chunks[i - 1]
            overlap_text = prev[-chunk_overlap:] if len(prev) > chunk_overlap else prev
            overlapped.append(overlap_text + final_chunks[i])
        final_chunks = overlapped

    # Filter empties
    final_chunks = [c for c in final_chunks if c.strip()]

    if final_chunks:
        avg_len = sum(len(c) for c in final_chunks) / len(final_chunks)
        logger.info(
            f"Chunking complete: {len(final_chunks)} chunks "
            f"(avg {avg_len:.0f} chars)"
        )

    return final_chunks


def create_chunk_metadata(
    chunks: List[str],
    document_id: str,
    filename: str,
) -> List[Dict]:
    """
    Create metadata entries for each chunk to be stored alongside
    the FAISS vectors.

    Returns:
        List of dicts with document_id, filename, chunk_index,
        chunk_text, char_count, and word_count.
    """
    return [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": i,
            "chunk_text": chunk,
            "char_count": len(chunk),
            "word_count": len(chunk.split()),
        }
        for i, chunk in enumerate(chunks)
    ]
