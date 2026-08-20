from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from backend.app.config.settings import settings
from backend.app.rag.retriever import retrieve_relevant_chunks
from backend.app.rag.qa_chain import answer_financial_question

router = APIRouter(prefix="/api/v1", tags=["RAG Question Answering"])


class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural-language search query")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top relevant chunks to retrieve")
    company_filter: Optional[str] = Field(default=None, description="Optional company filter")
    document_type_filter: Optional[str] = Field(default=None, description="Optional document type filter")


class ChunkResult(BaseModel):
    content: str
    similarity_score: float
    source: str
    company: str
    document_type: str
    page_number: int
    chunk_id: str


class SearchResponse(BaseModel):
    query: str
    top_k: int
    results_count: int
    results: List[ChunkResult]


class AskRequest(BaseModel):
    query: str = Field(..., description="Financial question string")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top relevant chunks to retrieve")
    company_filter: Optional[str] = Field(default=None, description="Optional company filter")
    document_type_filter: Optional[str] = Field(default=None, description="Optional document type filter")


class AskResponse(BaseModel):
    query: str
    llm_response: str
    retrieved_chunks_count: int
    sources: List[Dict[str, Any]]


@router.post("/search", response_model=SearchResponse)
def search_document_chunks(request: SearchRequest):
    """
    Search vector database for relevant financial document chunks using pgvector similarity.
    """
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        raise HTTPException(
            status_code=503,
            detail="Retrieval service requires GEMINI_API_KEY and Supabase credentials configured in .env",
        )
    try:
        chunks = retrieve_relevant_chunks(
            query=request.query,
            top_k=request.top_k,
            company_filter=request.company_filter,
            document_type_filter=request.document_type_filter,
        )
        return {
            "query": request.query,
            "top_k": request.top_k,
            "results_count": len(chunks),
            "results": chunks,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ask", response_model=AskResponse)
def ask_rag_question(request: AskRequest):
    """
    Complete RAG Question-Answering endpoint:
    Question -> Query Vector -> Supabase Vector Search -> Context Construction -> Gemini LLM -> Grounded Labeled Answer.
    """
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        raise HTTPException(
            status_code=503,
            detail="RAG Question-Answering service requires GEMINI_API_KEY and Supabase credentials configured in .env",
        )
    try:
        result = answer_financial_question(
            query=request.query,
            top_k=request.top_k,
            company_filter=request.company_filter,
            document_type_filter=request.document_type_filter,
        )
        return {
            "query": result["query"],
            "llm_response": result["llm_response"],
            "retrieved_chunks_count": result["retrieved_chunks_count"],
            "sources": result["sources"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
