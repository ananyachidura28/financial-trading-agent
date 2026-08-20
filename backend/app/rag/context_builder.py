import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def select_optimal_context_chunks(
    chunks: List[Dict[str, Any]],
    max_context_chunks: int = 5,
    min_relevance_threshold: float = 0.25,
    max_total_chars: int = 8000,
) -> List[Dict[str, Any]]:
    """
    Select and optimize candidate document chunks for LLM RAG prompt injection.
    
    Requirements:
    1. Only include chunks meeting or exceeding min_relevance_threshold.
    2. Deduplicate identical chunks while preserving the entry with the highest similarity score.
    3. Respect configurable max_context_chunks boundary.
    4. Enforce max_total_chars cap to prevent context window bloat while keeping multi-chunk context intact.
    5. Preserve 100% of source metadata fields (document_id, company, document_type, page_number, chunk_id, content, similarity_score, source).
    """
    if not chunks:
        return []

    # 1. Filter out chunks below min_relevance_threshold
    relevant_chunks = [
        c for c in chunks
        if float(c.get("similarity_score", 0.0)) >= min_relevance_threshold
    ]
    if not relevant_chunks:
        return []

    # 2. Sort candidate chunks by similarity_score desc
    sorted_chunks = sorted(
        relevant_chunks,
        key=lambda x: (
            -float(x.get("similarity_score", 0.0)),
            str(x.get("chunk_id", "")),
            str(x.get("document_id", "")),
        )
    )

    # 3. Deduplicate while preserving complete metadata & highest score
    seen_keys = set()
    deduped_chunks = []

    def get_dedup_key(c: Dict[str, Any]) -> str:
        cid = c.get("chunk_id", "")
        if cid:
            return cid
        doc = c.get("document_id", "")
        page = c.get("page_number", 1)
        content_snippet = c.get("content", "").strip()[:50]
        return f"{doc}_p{page}_{hash(content_snippet)}"

    for chunk in sorted_chunks:
        key = get_dedup_key(chunk)
        if key not in seen_keys:
            seen_keys.add(key)
            # Ensure chunk dictionary preserves all metadata keys
            preserved_chunk = {
                "document_id": chunk.get("document_id", ""),
                "company": chunk.get("company", "Unknown"),
                "document_type": chunk.get("document_type", "Financial Report"),
                "page_number": chunk.get("page_number", 1),
                "chunk_id": chunk.get("chunk_id", ""),
                "content": chunk.get("content", ""),
                "similarity_score": round(float(chunk.get("similarity_score", 0.0)), 4),
                "source": chunk.get("source", ""),
            }
            if "vector_score" in chunk:
                preserved_chunk["vector_score"] = chunk["vector_score"]
            if "keyword_score" in chunk:
                preserved_chunk["keyword_score"] = chunk["keyword_score"]

            deduped_chunks.append(preserved_chunk)

    # 4. Truncate to max_context_chunks and max_total_chars
    selected_chunks = []
    accumulated_chars = 0

    for chunk in deduped_chunks:
        if len(selected_chunks) >= max_context_chunks:
            break

        content_len = len(chunk.get("content", ""))
        # Allow at least 2 chunks for multi-chunk context even if character limit is tight
        if len(selected_chunks) >= 2 and accumulated_chars + content_len > max_total_chars:
            break

        selected_chunks.append(chunk)
        accumulated_chars += content_len

    return selected_chunks


def build_optimized_context_payload(
    chunks: List[Dict[str, Any]],
    max_context_chunks: int = 5,
    min_relevance_threshold: float = 0.25,
    max_total_chars: int = 8000,
) -> Dict[str, Any]:
    """
    Build structured context payload ready for Gemini RAG prompt injection.
    
    Returns:
    - selected_chunks: Filtered, deduplicated list of chunks
    - formatted_context: Formatted markdown string of selected chunks
    - selected_count: Number of selected chunks
    - is_sufficient: True if selected_count > 0, else False
    """
    selected_chunks = select_optimal_context_chunks(
        chunks=chunks,
        max_context_chunks=max_context_chunks,
        min_relevance_threshold=min_relevance_threshold,
        max_total_chars=max_total_chars,
    )

    if not selected_chunks:
        return {
            "selected_chunks": [],
            "formatted_context": "No relevant document chunks retrieved meeting the relevance threshold.",
            "selected_count": 0,
            "is_sufficient": False,
        }

    formatted_pieces = []
    for idx, chunk in enumerate(selected_chunks, start=1):
        piece = (
            f"--- [Retrieved Chunk {idx}] ---\n"
            f"Document ID: {chunk.get('document_id', 'Unknown')}\n"
            f"Source File: {chunk.get('source', 'Unknown')}\n"
            f"Page Number: {chunk.get('page_number', 'N/A')}\n"
            f"Company: {chunk.get('company', 'Unknown')}\n"
            f"Document Type: {chunk.get('document_type', 'Financial Report')}\n"
            f"Chunk ID: {chunk.get('chunk_id', 'N/A')}\n"
            f"Similarity Score: {chunk.get('similarity_score', 0.0)}\n"
            f"Content:\n{chunk.get('content', '').strip()}\n"
        )
        formatted_pieces.append(piece)

    formatted_context = "\n\n".join(formatted_pieces)

    return {
        "selected_chunks": selected_chunks,
        "formatted_context": formatted_context,
        "selected_count": len(selected_chunks),
        "is_sufficient": True,
    }
