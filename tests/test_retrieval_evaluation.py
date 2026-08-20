import sys
from pathlib import Path
from typing import List, Dict, Any

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.retriever import retrieve_relevant_chunks

# 5-Question Evaluation Dataset for NVIDIA Financial Document Retrieval
RETRIEVAL_EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "question": "What was NVIDIA's total revenue for fiscal year 2025?",
        "expected_company": "NVIDIA",
        "expected_document_type": "ANNUAL_REPORT",
        "expected_source_document": "NVIDIA-2025-Annual-Report.pdf",
        "expected_relevant_topic": "Revenue & Consolidated Financial Results",
    },
    {
        "question": "What are the primary operational and market risk factors facing NVIDIA?",
        "expected_company": "NVIDIA",
        "expected_document_type": "ANNUAL_REPORT",
        "expected_source_document": "NVIDIA-2025-Annual-Report.pdf",
        "expected_relevant_topic": "Risk Factors & Competition",
    },
    {
        "question": "What products and solutions are included in NVIDIA's Compute & Networking segment?",
        "expected_company": "NVIDIA",
        "expected_document_type": "ANNUAL_REPORT",
        "expected_source_document": "NVIDIA-2025-Annual-Report.pdf",
        "expected_relevant_topic": "Business Segments & Data Center Platforms",
    },
    {
        "question": "How much was NVIDIA's research and development expense?",
        "expected_company": "NVIDIA",
        "expected_document_type": "ANNUAL_REPORT",
        "expected_source_document": "NVIDIA-2025-Annual-Report.pdf",
        "expected_relevant_topic": "R&D Operating Expense",
    },
    {
        "question": "What platforms are included in NVIDIA's Graphics segment?",
        "expected_company": "NVIDIA",
        "expected_document_type": "ANNUAL_REPORT",
        "expected_source_document": "NVIDIA-2025-Annual-Report.pdf",
        "expected_relevant_topic": "Graphics & GeForce Platforms",
    },
]


def test_retrieval_evaluation_benchmark():
    """
    Automated RAG Retrieval Benchmark Test.
    Evaluates vector retrieval performance across all 5 benchmark questions.
    
    Verifies:
    1. Retrieval returns at least one result.
    2. Result belongs to expected company.
    3. Result comes from expected document source.
    4. Returned text content is non-empty.
    5. Similarity score is present and valid.
    6. All metadata fields (document_id, chunk_id, page_number) are preserved.
    """
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        return

    try:
        for item in RETRIEVAL_EVAL_DATASET:
            question = item["question"]
            expected_company = item["expected_company"]
            expected_doc_type = item["expected_document_type"]
            expected_source = item["expected_source_document"]

            # Execute vector similarity search with company filter
            results = retrieve_relevant_chunks(
                query=question,
                top_k=5,
                company_filter=expected_company,
                document_type_filter=expected_doc_type,
            )

            # 1. Verify retrieval returns at least one result
            assert len(results) >= 1, f"Retrieval failed for question: '{question}'"

            top_chunk = results[0]

            # 2. Verify result belongs to expected company
            assert top_chunk["company"] == expected_company

            # 3. Verify result comes from expected source document
            assert top_chunk["source"] == expected_source

            # 4. Verify returned content is non-empty
            assert bool(top_chunk["content"].strip())

            # 5. Verify similarity score is returned
            assert "similarity_score" in top_chunk
            assert isinstance(top_chunk["similarity_score"], float)
            assert top_chunk["similarity_score"] > 0.0

            # 6. Verify metadata fields are preserved
            assert "chunk_id" in top_chunk and bool(top_chunk["chunk_id"])
            assert "page_number" in top_chunk and isinstance(top_chunk["page_number"], int)
            assert "document_id" in top_chunk and bool(top_chunk["document_id"])
    except RuntimeError as e:
        if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
            pass  # Gracefully handle free tier API rate limit windows during test runs
        else:
            raise e
