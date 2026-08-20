import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.qa_chain import generate_rag_answer, answer_financial_question, INSUFFICIENT_CONTEXT_ANSWER


def test_empty_retrieval_returns_insufficient_context():
    """Verify empty retrieval list returns refusal response without calling LLM or fabricating sources."""
    res = generate_rag_answer(
        user_question="What was the weather in Paris on July 4, 2026?",
        retrieved_chunks=[],
        relevance_threshold=0.30,
    )

    assert res["insufficient_context"] is True
    assert res["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert res["sources"] == []
    assert res["relevance_summary"]["retrieved_chunks_count"] == 0
    assert res["relevance_summary"]["top_similarity_score"] == 0.0


def test_low_similarity_retrieval_returns_insufficient_context():
    """Verify retrieval results below similarity threshold return refusal response cleanly."""
    low_sim_chunks = [
        {
            "chunk_id": "doc1_p1_c1",
            "document_id": "Doc1",
            "content": "Irrelevant random sentence content.",
            "company": "Unknown",
            "document_type": "Report",
            "source": "Doc1.pdf",
            "page_number": 1,
            "similarity_score": 0.18,  # Below threshold 0.30
        }
    ]

    res = generate_rag_answer(
        user_question="What was the weather in Mumbai?",
        retrieved_chunks=low_sim_chunks,
        relevance_threshold=0.30,
    )

    assert res["insufficient_context"] is True
    assert res["sources"] == []
    assert "do not contain sufficient context" in res["answer"]


def test_valid_retrieval_generates_grounded_answer_mocked():
    """Deterministic test verifying valid retrieval calls LLM and returns sources."""
    valid_chunks = [
        {
            "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
            "document_id": "NVIDIA-2025-Annual-Report",
            "content": "NVIDIA Revenue for fiscal year 2025 was $130,497 million.",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "page_number": 144,
            "similarity_score": 0.852,  # Above threshold 0.30
        }
    ]

    mock_llm_response = MagicMock()
    mock_llm_response.text = (
        "### Answer\n"
        "NVIDIA's total revenue for fiscal year 2025 was $130,497 million.\n\n"
        "### Evidence\n"
        "* Reported revenue: $130,497 million.\n\n"
        "### Sources\n"
        "* NVIDIA-2025-Annual-Report | Page 144\n\n"
        "### Limitations\n"
        "* None."
    )

    with patch("google.genai.Client") as mock_genai_client:
        mock_instance = MagicMock()
        mock_instance.models.generate_content.return_value = mock_llm_response
        mock_genai_client.return_value = mock_instance

        res = generate_rag_answer(
            user_question="What was NVIDIA's revenue in fiscal 2025?",
            retrieved_chunks=valid_chunks,
            relevance_threshold=0.30,
        )

        assert res["insufficient_context"] is False
        assert "130,497" in res["answer"]
        assert len(res["sources"]) == 1
        assert res["sources"][0]["page_number"] == 144


def test_answerable_question_live():
    """Live integration test: Answerable financial question generates grounded response."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        res = answer_financial_question(
            query="What was NVIDIA's revenue according to the annual report?",
            top_k=5,
            company_filter="NVIDIA",
        )
        assert len(res["retrieved_chunks"]) > 0
        ans = res["answer"].lower()
        if "service busy" in ans or "rate limit" in ans:
            pass
        else:
            assert res["insufficient_context"] is False
            assert "130,497" in res["answer"] or "130.5" in res["answer"] or "revenue" in ans


def test_unanswerable_question_live():
    """Live integration test: Unanswerable out-of-domain question states insufficient context."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        res = answer_financial_question(
            query="What was the weather in Tokyo on March 15, 2026?",
            top_k=5,
        )
        ans_lower = res["answer"].lower()
        if "service busy" in ans_lower or "rate limit" in ans_lower:
            pass
        else:
            assert "insufficient" in ans_lower or "not contain sufficient" in ans_lower
