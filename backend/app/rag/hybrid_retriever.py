import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.query_analyzer import analyze_query
from backend.app.rag.retriever import retrieve_relevant_chunks
from backend.app.rag.keyword_retriever import retrieve_keyword_chunks


def combine_hybrid_results(
    vector_chunks: List[Dict[str, Any]],
    keyword_chunks: List[Dict[str, Any]],
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Deduplicate and combine vector and keyword search results using configurable score weighting.
    
    Parameters:
    - vector_chunks: List of chunk dicts returned by vector similarity search
    - keyword_chunks: List of chunk dicts returned by keyword / FTS search
    - vector_weight: Weight assigned to vector similarity score (default 0.7)
    - keyword_weight: Weight assigned to keyword relevance score (default 0.3)
    - top_k: Maximum number of merged hybrid chunks to return (default 5)
    
    Returns:
    - Deduplicated list of hybrid chunk dicts with updated 'similarity_score'
    """
    if not vector_chunks and not keyword_chunks:
        return []

    # Handle single-source fallback cases cleanly
    if not vector_chunks:
        results = []
        for chunk in keyword_chunks:
            c_copy = dict(chunk)
            c_copy["vector_score"] = 0.0
            c_copy["keyword_score"] = chunk.get("similarity_score", 0.0)
            results.append(c_copy)
        results.sort(key=lambda x: (-x["similarity_score"], str(x.get("chunk_id", "")), str(x.get("document_id", ""))))
        return results[:top_k]

    if not keyword_chunks:
        results = []
        for chunk in vector_chunks:
            c_copy = dict(chunk)
            c_copy["vector_score"] = chunk.get("similarity_score", 0.0)
            c_copy["keyword_score"] = 0.0
            results.append(c_copy)
        results.sort(key=lambda x: (-x["similarity_score"], str(x.get("chunk_id", "")), str(x.get("document_id", ""))))
        return results[:top_k]

    # Normalize weights so vector_weight + keyword_weight == 1.0
    total_w = vector_weight + keyword_weight
    v_w = vector_weight / total_w if total_w > 0 else 0.7
    k_w = keyword_weight / total_w if total_w > 0 else 0.3

    # Dictionary mapping unique chunk_key -> merged chunk dictionary
    merged_map: Dict[str, Dict[str, Any]] = {}

    def get_chunk_key(c: Dict[str, Any]) -> str:
        cid = c.get("chunk_id", "")
        if cid:
            return cid
        doc = c.get("document_id", "")
        page = c.get("page_number", 1)
        content_snippet = c.get("content", "")[:30]
        return f"{doc}_p{page}_{hash(content_snippet)}"

    # 1. Process vector chunks
    for v_chunk in vector_chunks:
        key = get_chunk_key(v_chunk)
        v_score = float(v_chunk.get("similarity_score", 0.0))
        merged_map[key] = {
            "chunk": dict(v_chunk),
            "vector_score": v_score,
            "keyword_score": 0.0,
        }

    # 2. Process keyword chunks and merge
    for k_chunk in keyword_chunks:
        key = get_chunk_key(k_chunk)
        k_score = float(k_chunk.get("similarity_score", 0.0))
        if key in merged_map:
            merged_map[key]["keyword_score"] = k_score
        else:
            merged_map[key] = {
                "chunk": dict(k_chunk),
                "vector_score": 0.0,
                "keyword_score": k_score,
            }

    # 3. Calculate combined hybrid score and format output chunks
    hybrid_results = []
    for item in merged_map.values():
        chunk = dict(item["chunk"])
        v_s = item["vector_score"]
        k_s = item["keyword_score"]

        # Calculate hybrid score
        hybrid_score = round((v_w * v_s) + (k_w * k_s), 4)

        chunk["vector_score"] = round(v_s, 4)
        chunk["keyword_score"] = round(k_s, 4)
        chunk["similarity_score"] = hybrid_score

        hybrid_results.append(chunk)

    # 4. Deterministic sorting: hybrid_score desc, vector_score desc, keyword_score desc, chunk_id asc
    hybrid_results.sort(
        key=lambda x: (
            -x["similarity_score"],
            -x.get("vector_score", 0.0),
            -x.get("keyword_score", 0.0),
            str(x.get("chunk_id", "")),
            str(x.get("document_id", "")),
        )
    )

    return hybrid_results[:top_k]


def retrieve_hybrid_chunks(
    query: str,
    top_k: int = 5,
    company_filter: Optional[str] = None,
    document_type_filter: Optional[str] = None,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
) -> List[Dict[str, Any]]:
    """
    Execute Hybrid Retrieval combining Vector Similarity Search and Keyword Search.
    
    Parameters:
    - query: User natural language search string
    - top_k: Maximum number of merged chunks to return (default 5)
    - company_filter: Optional case-insensitive company name filter
    - document_type_filter: Optional document category filter
    - vector_weight: Weight assigned to vector search score (default 0.7)
    - keyword_weight: Weight assigned to keyword search score (default 0.3)
    
    Returns:
    - Deduplicated list of hybrid chunk dicts with complete source metadata
    """
    if not query or not query.strip():
        return []

    analysis = analyze_query(query)
    eff_company = company_filter or analysis.get("company")
    eff_doc_type = document_type_filter or analysis.get("document_type")

    # 1. Fetch top candidate chunks from vector search
    try:
        vector_chunks = retrieve_relevant_chunks(
            query=query,
            top_k=top_k * 2,
            company_filter=eff_company,
            document_type_filter=eff_doc_type,
        )
    except Exception:
        vector_chunks = []

    # 2. Fetch top candidate chunks from keyword search
    try:
        keyword_chunks = retrieve_keyword_chunks(
            query=query,
            top_k=top_k * 2,
            company_filter=eff_company,
            document_type_filter=eff_doc_type,
        )
    except Exception:
        keyword_chunks = []

    # 3. Combine, rank, and deduplicate hybrid search results
    return combine_hybrid_results(
        vector_chunks=vector_chunks,
        keyword_chunks=keyword_chunks,
        vector_weight=vector_weight,
        keyword_weight=keyword_weight,
        top_k=top_k,
    )
