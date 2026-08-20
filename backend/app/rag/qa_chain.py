import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.retriever import retrieve_relevant_chunks
from backend.app.rag.prompts import build_financial_rag_prompt
from backend.app.rag.guardrails import validate_query_guardrails, GUARDRAIL_DISCLAIMER_RESPONSE
from backend.app.rag.errors import sanitize_log_message, format_user_error_message, LLMGenerationError

# Insufficient context standard response template
INSUFFICIENT_CONTEXT_ANSWER = (
    "### Answer\n"
    "The available financial documents do not contain sufficient context to answer this question accurately.\n\n"
    "### Evidence\n"
    "* No relevant document chunks meeting the minimum relevance threshold were retrieved matching your query.\n\n"
    "### Sources\n"
    "* None\n\n"
    "### Limitations\n"
    "* The system only provides answers grounded strictly in filed annual reports and 10-K disclosures."
)


def build_context_string(chunks: List[Dict[str, Any]]) -> str:
    """Format top retrieved document chunks into structured text for Gemini RAG prompt."""
    if not chunks:
        return "No relevant document chunks retrieved."

    formatted_pieces = []
    for idx, chunk in enumerate(chunks, start=1):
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

    return "\n\n".join(formatted_pieces)


def extract_deduplicated_sources(retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract unique source metadata from retrieved chunks without fabricating pages or documents.
    Deduplicates by (document_id, page_number) while preserving maximum similarity_score per page.
    """
    sources_map: Dict[tuple, Dict[str, Any]] = {}

    for chunk in retrieved_chunks:
        doc_id = chunk.get("document_id") or chunk.get("source") or "UNKNOWN_DOC"
        page_num = chunk.get("page_number")
        key = (doc_id, page_num)

        similarity = chunk.get("similarity_score", 0.0)

        if key not in sources_map:
            sources_map[key] = {
                "company": chunk.get("company", "Unknown"),
                "document_id": doc_id,
                "document_type": chunk.get("document_type", "Financial Report"),
                "source": chunk.get("source", ""),
                "page_number": page_num,
                "similarity_score": similarity,
                "chunk_id": chunk.get("chunk_id", ""),
            }
        else:
            if similarity > sources_map[key]["similarity_score"]:
                sources_map[key]["similarity_score"] = similarity

    return list(sources_map.values())


def generate_rag_answer(
    user_question: str,
    retrieved_chunks: List[Dict[str, Any]],
    model: Optional[str] = None,
    relevance_threshold: float = 0.30,
) -> Dict[str, Any]:
    """
    Generate grounded financial answer using Gemini LLM from supplied retrieved chunks and metadata.
    Detects empty retrieval or low-similarity results to prevent hallucinated answers or fake citations.
    """
    scores = [c.get("similarity_score", 0.0) for c in retrieved_chunks if "similarity_score" in c]
    top_score = round(max(scores), 4) if scores else 0.0
    avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

    # 1. Grounded-Answer Safeguard: Check for empty retrieval or results below relevance threshold
    if not retrieved_chunks or top_score < relevance_threshold:
        return {
            "query": user_question,
            "answer": INSUFFICIENT_CONTEXT_ANSWER,
            "llm_response": INSUFFICIENT_CONTEXT_ANSWER,
            "sources": [],
            "retrieved_chunks": retrieved_chunks,
            "relevance_summary": {
                "retrieved_chunks_count": len(retrieved_chunks),
                "top_similarity_score": top_score,
                "average_similarity_score": avg_score,
            },
            "guardrail_triggered": False,
            "insufficient_context": True,
        }

    if not settings.is_gemini_configured():
        user_err = format_user_error_message(ValueError("Gemini API key is missing"))
        return {
            "query": user_question,
            "answer": user_err,
            "llm_response": user_err,
            "sources": [],
            "retrieved_chunks": retrieved_chunks,
            "relevance_summary": {"retrieved_chunks_count": len(retrieved_chunks)},
            "guardrail_triggered": False,
            "insufficient_context": True,
            "error": "Gemini unconfigured",
        }

    target_model = model or settings.LLM_MODEL
    client = genai.Client(api_key=settings.GEMINI_API_KEY)

    # 2. Build structured context string from retrieved chunks
    context_text = build_context_string(retrieved_chunks)

    # 3. Extract unique, non-duplicated source references with metadata
    sources_summary = extract_deduplicated_sources(retrieved_chunks)

    # 4. Construct dedicated prompt using prompts module
    prompt_payload = build_financial_rag_prompt(
        user_question=user_question,
        retrieved_context=context_text,
        source_metadata=sources_summary,
    )

    # 5. Call Gemini LLM with retry loop for rate limit resilience
    llm_answer = None
    last_error = None

    for attempt in range(3):
        try:
            config = types.GenerateContentConfig(
                system_instruction=prompt_payload["system_instruction"],
                temperature=0.1,
            )
            response = client.models.generate_content(
                model=target_model,
                contents=prompt_payload["user_prompt"],
                config=config,
            )
            if response and response.text:
                llm_answer = response.text.strip()
                break
        except Exception as e:
            last_error = e
            err_str = str(e)
            if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 2:
                time.sleep(5)  # Wait for quota reset
                continue
            else:
                break

    if not llm_answer:
        error_msg = sanitize_log_message(str(last_error)) if last_error else "Rate limit / quota exceeded"
        user_facing_msg = format_user_error_message(LLMGenerationError(error_msg))
        return {
            "query": user_question,
            "answer": user_facing_msg,
            "llm_response": user_facing_msg,
            "sources": sources_summary,
            "retrieved_chunks": retrieved_chunks,
            "relevance_summary": {
                "retrieved_chunks_count": len(retrieved_chunks),
                "top_similarity_score": top_score,
                "average_similarity_score": avg_score,
            },
            "guardrail_triggered": False,
            "insufficient_context": True,
            "error": error_msg,
        }

    return {
        "query": user_question,
        "answer": llm_answer,
        "llm_response": llm_answer,
        "sources": sources_summary,
        "retrieved_chunks": retrieved_chunks,
        "relevance_summary": {
            "retrieved_chunks_count": len(retrieved_chunks),
            "top_similarity_score": top_score,
            "average_similarity_score": avg_score,
        },
        "guardrail_triggered": False,
        "insufficient_context": False,
    }


def answer_financial_question(
    query: str,
    top_k: int = 5,
    company_filter: Optional[str] = None,
    document_type_filter: Optional[str] = None,
    model: Optional[str] = None,
    relevance_threshold: float = 0.30,
) -> Dict[str, Any]:
    """
    Complete Grounded RAG Question-Answering Pipeline:
    User Question -> Guardrail Check -> Retrieve Relevant Chunks -> Grounded Context Check -> Gemini LLM -> Answer.
    """
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        user_facing_msg = format_user_error_message(ValueError("GEMINI_API_KEY or Supabase configuration missing"))
        return {
            "query": query,
            "answer": user_facing_msg,
            "llm_response": user_facing_msg,
            "sources": [],
            "retrieved_chunks": [],
            "relevance_summary": {"retrieved_chunks_count": 0},
            "guardrail_triggered": False,
            "insufficient_context": True,
            "error": "Configuration missing",
        }

    # 0. Early Guardrail Check: Intercept investment advice or trading recommendation requests
    is_allowed, disclaimer = validate_query_guardrails(query)
    if not is_allowed:
        return {
            "query": query,
            "answer": disclaimer,
            "llm_response": disclaimer,
            "sources": [],
            "retrieved_chunks": [],
            "relevance_summary": {
                "retrieved_chunks_count": 0,
                "top_similarity_score": 0.0,
                "average_similarity_score": 0.0,
            },
            "guardrail_triggered": True,
            "guardrail_reason": "Investment advice request intercepted",
            "insufficient_context": False,
        }

    # 1. Retrieve top_k relevant chunks using vector similarity search
    retrieved_chunks = retrieve_relevant_chunks(
        query=query,
        top_k=top_k,
        company_filter=company_filter,
        document_type_filter=document_type_filter,
    )

    # 2. Generate grounded answer via Gemini LLM with relevance threshold validation
    return generate_rag_answer(
        user_question=query,
        retrieved_chunks=retrieved_chunks,
        model=model,
        relevance_threshold=relevance_threshold,
    )
