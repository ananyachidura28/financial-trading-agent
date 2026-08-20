import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.embedder import generate_embedding
from backend.app.rag.vector_store import get_supabase_client


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
    match_threshold: float = 0.0,
    similarity_threshold: Optional[float] = None,
    company_filter: Optional[str] = None,
    document_type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve top_k most relevant document chunks from Supabase pgvector for a natural-language query.
    
    Parameters:
    - query: User natural language search string
    - top_k: Maximum number of chunks to return (default 5)
    - match_threshold: Minimum similarity threshold float for Supabase RPC (default 0.0)
    - similarity_threshold: Optional alias for match_threshold
    - company_filter: Optional case-insensitive company name filter (e.g. 'NVIDIA', 'AAPL')
    - document_type_filter: Optional document category filter (e.g. 'ANNUAL_REPORT', '10-K')
    
    Returns list of dicts with preserved metadata:
    - document_id
    - company
    - document_type
    - page_number
    - chunk_id
    - content
    - similarity_score
    - source
    """
    if not query or not query.strip():
        return []

    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        raise ValueError("Gemini API key and Supabase credentials must be configured in .env for retrieval.")

    # Determine effective similarity threshold
    effective_threshold = similarity_threshold if similarity_threshold is not None else match_threshold

    # 1. Generate 768-dimensional query vector embedding
    query_vector = generate_embedding(query, model=settings.EMBEDDING_MODEL)
    if not query_vector:
        raise RuntimeError("Failed to generate embedding for query.")

    # 2. Query Supabase pgvector via match_document_chunks RPC
    client = get_supabase_client()
    params = {
        "query_embedding": query_vector,
        "match_threshold": effective_threshold,
        "match_count": top_k,
        "filter_company": company_filter,
        "filter_document_type": document_type_filter,
    }

    try:
        response = client.rpc("match_document_chunks", params).execute()
        rows = response.data if response.data else []
    except Exception as e:
        error_msg = str(e)
        if settings.SUPABASE_KEY and settings.SUPABASE_KEY in error_msg:
            error_msg = error_msg.replace(settings.SUPABASE_KEY, "[REDACTED]")
        raise RuntimeError(f"Supabase pgvector similarity search failed: {error_msg}") from None

    if not rows:
        return []

    # 3. Format result chunks with complete metadata preservation
    results = []
    for row in rows:
        metadata = row.get("metadata") or {}
        chunk_id = metadata.get("chunk_id") if isinstance(metadata, dict) else ""
        if not chunk_id:
            chunk_id = f"{row.get('document_id', 'doc')}_p{row.get('page_number', 1)}_id{row.get('id')}"

        similarity = round(float(row.get("similarity", 0.0)), 4)
        if similarity < effective_threshold:
            continue

        results.append({
            "document_id": row.get("document_id", ""),
            "company": row.get("company", "Unknown"),
            "document_type": row.get("document_type", "Financial Report"),
            "page_number": row.get("page_number", 1),
            "chunk_id": chunk_id,
            "content": row.get("content", ""),
            "similarity_score": similarity,
            "source": row.get("source", ""),
        })

    # 4. Deterministic ordering: primary similarity_score desc, secondary chunk_id asc, tertiary document_id asc
    results.sort(key=lambda x: (-x["similarity_score"], str(x["chunk_id"]), str(x["document_id"])))

    return results[:top_k]
