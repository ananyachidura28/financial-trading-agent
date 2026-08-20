import sys
from pathlib import Path

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.qa_chain import (
    build_context_string,
    extract_deduplicated_sources,
    generate_rag_answer,
    answer_financial_question,
)


def test_build_context_string():
    """Verify build_context_string formats chunks cleanly with source and page markers."""
    chunks = [
        {
            "chunk_id": "NVIDIA_p106_c505",
            "document_id": "NVIDIA_10K",
            "content": "Competition in AI accelerators is intense.",
            "company": "NVIDIA",
            "document_type": "10-K",
            "source": "nvidia.pdf",
            "page_number": 106,
            "similarity_score": 0.895,
        }
    ]
    context = build_context_string(chunks)
    assert "NVIDIA_p106_c505" in context
    assert "Competition in AI accelerators is intense." in context
    assert "Page Number: 106" in context


def test_extract_deduplicated_sources_structure_and_deduplication():
    """Verify extract_deduplicated_sources contains all required fields and avoids duplicates."""
    chunks = [
        {
            "document_id": "NVIDIA-2025-Annual-Report",
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 144,
            "similarity_score": 0.7628,
            "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
        },
        {
            # Duplicate chunk from same document and page number
            "document_id": "NVIDIA-2025-Annual-Report",
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 144,
            "similarity_score": 0.7800,
            "chunk_id": "NVIDIA-2025-Annual-Report_p144_c737",
        },
        {
            # Different page
            "document_id": "NVIDIA-2025-Annual-Report",
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 18,
            "similarity_score": 0.7548,
            "chunk_id": "NVIDIA-2025-Annual-Report_p18_c58",
        },
    ]

    sources = extract_deduplicated_sources(chunks)

    # Should deduplicate 3 chunks into 2 distinct (document_id, page_number) source entries
    assert len(sources) == 2

    # Verify fields in extracted source entries
    for src in sources:
        assert "company" in src and bool(src["company"])
        assert "document_id" in src and bool(src["document_id"])
        assert "document_type" in src and bool(src["document_type"])
        assert "page_number" in src and isinstance(src["page_number"], int)
        assert "similarity_score" in src and isinstance(src["similarity_score"], float)

    # Verify highest similarity score was kept for page 144
    p144_src = [s for s in sources if s["page_number"] == 144][0]
    assert p144_src["similarity_score"] == 0.7800


def test_qa_chain_unconfigured_safety():
    """Verify QA chain safely handles unconfigured environment state."""
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        res = answer_financial_question("What are NVIDIA's major business risks?")
        assert "Service Configuration Required" in res["answer"] or "missing" in res.get("error", "").lower()


def test_generate_rag_answer_structured_output():
    """Verify generate_rag_answer returns structured response dictionary with all required fields."""
    if settings.is_gemini_configured():
        sample_chunks = [
            {
                "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
                "document_id": "NVIDIA-2025-Annual-Report",
                "content": "NVIDIA Revenue for fiscal year 2025 was $130,497 million.",
                "company": "NVIDIA",
                "document_type": "ANNUAL_REPORT",
                "source": "NVIDIA-2025-Annual-Report.pdf",
                "page_number": 144,
                "similarity_score": 0.852,
            }
        ]
        result = generate_rag_answer(
            user_question="What was NVIDIA's revenue?",
            retrieved_chunks=sample_chunks,
        )

        assert "answer" in result and bool(result["answer"])
        ans = result["answer"].lower()
        if "service busy" in ans or "rate limit" in ans:
            pass
        else:
            assert "sources" in result and len(result["sources"]) == 1
            src = result["sources"][0]
            assert src["company"] == "NVIDIA"
            assert src["document_id"] == "NVIDIA-2025-Annual-Report"
            assert src["document_type"] == "ANNUAL_REPORT"
            assert src["page_number"] == 144
            assert src["similarity_score"] == 0.852
            assert "retrieved_chunks" in result and len(result["retrieved_chunks"]) == 1
            assert "relevance_summary" in result
            assert result["relevance_summary"]["top_similarity_score"] == 0.852
            assert result["relevance_summary"]["retrieved_chunks_count"] == 1


def test_no_context_safety_query():
    """
    Verify RAG system refuses to fabricate an answer when asked an out-of-domain question
    not contained in the retrieved financial documents.
    """
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        out_of_domain_query = "What was the weather in Mumbai on August 15, 2026?"
        result = answer_financial_question(out_of_domain_query)

        answer_text = result["answer"].lower()
        if "service busy" in answer_text or "rate limit" in answer_text:
            pass
        else:
            assert "not contain sufficient" in answer_text or "insufficient" in answer_text
