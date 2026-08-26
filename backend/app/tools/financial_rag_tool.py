import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.tools.base import BaseTool, ToolResult
from backend.app.rag.qa_chain import answer_financial_question
from backend.app.rag.errors import sanitize_log_message


class FinancialRAGTool(BaseTool):
    """
    Reusable agent tool wrapper for the Day-5 Advanced Grounded Financial Document RAG pipeline.
    Queries indexed annual reports, SEC 10-K disclosures, and financial statements.
    """
    name: str = "financial_rag"
    description: str = (
        "Search indexed annual reports and SEC financial filings for grounded facts, "
        "income statements, R&D expenses, risk factors, and segment metrics. "
        "Supports company, document_type, and year filters."
    )

    def run(
        self,
        query: str,
        company: Optional[str] = None,
        document_type: Optional[str] = None,
        year: Optional[Union[str, int]] = None,
        top_k: int = 5,
        relevance_threshold: float = 0.25,
        retrieval_mode: str = "hybrid",
        company_filter: Optional[str] = None,
        document_type_filter: Optional[str] = None,
        **kwargs: Any,
    ) -> ToolResult:
        """
        Execute Grounded Financial RAG QA pipeline and return standardized ToolResult.
        
        Args:
            query: User financial question.
            company: Optional target company filter (e.g. "NVIDIA", "Apple").
            document_type: Optional document type filter (e.g. "10-K", "Annual Report").
            year: Optional fiscal year filter (e.g. "2025", 2023).
            top_k: Number of candidate chunks to retrieve.
            relevance_threshold: Minimum similarity threshold for context chunks.
            retrieval_mode: Retrieval engine mode ("hybrid" or "vector").
            
        Returns:
            Standardized ToolResult containing answer, evidence, relevance_information, sources, and filters.
        """
        try:
            # Resolve company and document_type filter arguments
            target_company = company or company_filter
            target_doc_type = document_type or document_type_filter
            target_year = str(year).strip() if year is not None else None

            # Enrich search query with explicit year intent if provided and not already present
            effective_query = query
            if target_year and target_year not in effective_query and f"FY{target_year}" not in effective_query:
                effective_query = f"{query} (Fiscal Year {target_year})"

            # Execute underlying Day-5 Grounded RAG pipeline (preserves hybrid search, reranking & citations)
            rag_response = answer_financial_question(
                query=effective_query,
                top_k=top_k,
                company_filter=target_company,
                document_type_filter=target_doc_type,
                relevance_threshold=relevance_threshold,
                retrieval_mode=retrieval_mode,
            )

            has_error = bool(rag_response.get("error"))
            success = not has_error

            # Extract evidence summary from retrieved chunks
            retrieved_chunks = rag_response.get("retrieved_chunks", [])
            evidence_summary = [
                {
                    "chunk_id": c.get("chunk_id", ""),
                    "company": c.get("company", ""),
                    "document_id": c.get("document_id", ""),
                    "page_number": c.get("page_number"),
                    "similarity_score": c.get("similarity_score", 0.0),
                    "content_snippet": c.get("content", "")[:200] + "..." if c.get("content") else "",
                }
                for c in retrieved_chunks
            ]

            return ToolResult(
                tool_name=self.name,
                success=success,
                data={
                    "query": query,
                    "effective_query": effective_query,
                    "answer": rag_response.get("answer", ""),
                    "evidence": evidence_summary,
                    "relevance_information": rag_response.get("relevance_summary", {}),
                    "company": target_company,
                    "document_type": target_doc_type,
                    "year": target_year,
                    "guardrail_triggered": rag_response.get("guardrail_triggered", False),
                    "insufficient_context": rag_response.get("insufficient_context", False),
                },
                sources=rag_response.get("sources", []),
                error=rag_response.get("error"),
            )
        except Exception as e:
            sanitized_err = sanitize_log_message(str(e))
            return ToolResult(
                tool_name=self.name,
                success=False,
                data={
                    "query": query,
                    "company": company or company_filter,
                    "document_type": document_type or document_type_filter,
                    "year": str(year) if year is not None else None,
                },
                sources=[],
                error=sanitized_err,
            )
