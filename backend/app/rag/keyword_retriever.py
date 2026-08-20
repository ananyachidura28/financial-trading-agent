import re
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.vector_store import get_supabase_client
from backend.app.rag.query_analyzer import analyze_query, ENGLISH_STOPWORDS


def calculate_text_relevance_score(content: str, keywords: List[str]) -> float:
    """
    Calculate normalized keyword density relevance score between 0.0 and 1.0.
    """
    if not content or not keywords:
        return 0.0

    content_lower = content.lower()
    matches = 0
    total_kw = len(keywords)

    for kw in keywords:
        pattern = rf"\b{re.escape(kw.lower())}\b"
        if re.search(pattern, content_lower):
            matches += 1

    if total_kw == 0:
        return 0.0

    match_ratio = matches / total_kw
    # Scale score into [0.05, 0.95] range
    return round(min(max(match_ratio * 0.90 + 0.05, 0.0), 1.0), 4)


def retrieve_keyword_chunks(
    query: str,
    top_k: int = 5,
    company_filter: Optional[str] = None,
    document_type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve top_k document chunks from Supabase PostgreSQL using keyword / full-text search.
    
    Parameters:
    - query: Natural language user query or space-separated keywords
    - top_k: Maximum number of chunks to return (default 5)
    - company_filter: Optional case-insensitive company name filter
    - document_type_filter: Optional document category filter
    
    Returns list of dicts matching exact vector retrieval schema:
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

    if not settings.is_supabase_configured():
        raise ValueError("Supabase credentials must be configured in .env for keyword retrieval.")

    # 1. Extract clean keywords using query_analyzer
    analysis = analyze_query(query)
    extracted_keywords = analysis.get("important_keywords", [])
    if not extracted_keywords:
        raw_words = [w.lower() for w in re.findall(r"\b\w{2,}\b", query) if w.lower() not in ENGLISH_STOPWORDS]
        extracted_keywords = list(dict.fromkeys(raw_words))

    search_terms_str = " ".join(extracted_keywords) if extracted_keywords else query.strip()

    client = get_supabase_client()
    rows = []

    # 2. Try RPC function match_document_chunks_keywords first
    try:
        rpc_params = {
            "query_text": search_terms_str,
            "match_count": top_k * 2,
            "filter_company": company_filter or analysis.get("company"),
            "filter_document_type": document_type_filter or analysis.get("document_type"),
        }
        response = client.rpc("match_document_chunks_keywords", rpc_params).execute()
        if response and response.data:
            rows = response.data
    except Exception:
        rows = []

    # 3. Fallback: Query PostgREST API directly using text_search or ilike
    if not rows and extracted_keywords:
        try:
            primary_kw = extracted_keywords[0]
            query_builder = client.table("document_chunks").select("*")

            eff_company = company_filter or analysis.get("company")
            eff_doc_type = document_type_filter or analysis.get("document_type")

            if eff_company:
                query_builder = query_builder.ilike("company", f"%{eff_company}%")
            if eff_doc_type:
                query_builder = query_builder.eq("document_type", eff_doc_type)

            query_builder = query_builder.ilike("content", f"%{primary_kw}%").limit(top_k * 3)
            resp = query_builder.execute()
            if resp and resp.data:
                rows = resp.data
        except Exception as e:
            error_msg = str(e)
            if settings.SUPABASE_KEY and settings.SUPABASE_KEY in error_msg:
                error_msg = error_msg.replace(settings.SUPABASE_KEY, "[REDACTED]")
            raise RuntimeError(f"Supabase keyword search failed: {error_msg}") from None

    if not rows:
        return []

    # 4. Format results with full metadata preservation and calculated relevance score
    results = []
    for row in rows:
        metadata = row.get("metadata") or {}
        chunk_id = metadata.get("chunk_id") if isinstance(metadata, dict) else ""
        if not chunk_id:
            chunk_id = f"{row.get('document_id', 'doc')}_p{row.get('page_number', 1)}_id{row.get('id')}"

        content_text = row.get("content", "")
        sim_score = float(row.get("similarity", 0.0))
        if sim_score <= 0.0:
            sim_score = calculate_text_relevance_score(content_text, extracted_keywords)

        results.append({
            "document_id": row.get("document_id", ""),
            "company": row.get("company", "Unknown"),
            "document_type": row.get("document_type", "Financial Report"),
            "page_number": row.get("page_number", 1),
            "chunk_id": chunk_id,
            "content": content_text,
            "similarity_score": round(sim_score, 4),
            "source": row.get("source", ""),
        })

    # 5. Deterministic sorting: primary similarity_score desc, secondary chunk_id asc, tertiary document_id asc
    results.sort(key=lambda x: (-x["similarity_score"], str(x["chunk_id"]), str(x["document_id"])))

    return results[:top_k]
