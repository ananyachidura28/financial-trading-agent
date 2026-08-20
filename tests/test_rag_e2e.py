import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.qa_chain import answer_financial_question


def test_e2e_mocked_rag_pipeline_flow():
    """
    Deterministic E2E Unit Test (Mocked Gemini + Mocked Supabase).
    Verifies full question -> embedding -> retrieval -> prompt -> answer -> sources pipeline.
    """
    mock_retrieved_chunks = [
        {
            "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
            "document_id": "NVIDIA-2025-Annual-Report",
            "content": "NVIDIA Revenue for fiscal year 2025 was $130,497 million, an increase of 114%.",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "page_number": 144,
            "similarity_score": 0.852,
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

    with patch("backend.app.rag.qa_chain.retrieve_relevant_chunks", return_value=mock_retrieved_chunks):
        with patch("google.genai.Client") as mock_genai_client:
            mock_instance = MagicMock()
            mock_instance.models.generate_content.return_value = mock_llm_response
            mock_genai_client.return_value = mock_instance

            # Execute full pipeline
            res = answer_financial_question("What was NVIDIA's revenue in fiscal 2025?")

            # 1. Valid question retrieves relevant chunks
            assert len(res["retrieved_chunks"]) == 1

            # 2. Retrieved chunks contain valid metadata
            chunk = res["retrieved_chunks"][0]
            assert chunk["document_id"] == "NVIDIA-2025-Annual-Report"
            assert chunk["company"] == "NVIDIA"
            assert chunk["document_type"] == "ANNUAL_REPORT"

            # 3. Answer is generated from context
            assert "130,497" in res["answer"]

            # 4 & 5. Sources and page numbers are preserved
            assert len(res["sources"]) == 1
            src = res["sources"][0]
            assert src["page_number"] == 144
            assert src["company"] == "NVIDIA"

            # 8. No API credentials appear in output
            if settings.GEMINI_API_KEY:
                assert settings.GEMINI_API_KEY not in str(res)
            if settings.SUPABASE_KEY:
                assert settings.SUPABASE_KEY not in str(res)


def test_e2e_guardrail_interception():
    """Verify E2E financial recommendation queries are intercepted cleanly by guardrails."""
    res = answer_financial_question("Should I buy NVIDIA stock?")
    assert res["guardrail_triggered"] is True
    assert "cannot provide personalized investment advice" in res["answer"]
    assert len(res["sources"]) == 0
    assert len(res["retrieved_chunks"]) == 0


def test_e2e_no_context_handling_mocked():
    """Verify E2E handles missing/irrelevant context gracefully without fabrication."""
    mock_llm_response = MagicMock()
    mock_llm_response.text = (
        "### Answer\n"
        "The available retrieved documents do not contain sufficient context to answer this question."
    )

    with patch("backend.app.rag.qa_chain.retrieve_relevant_chunks", return_value=[]):
        with patch("google.genai.Client") as mock_genai_client:
            mock_instance = MagicMock()
            mock_instance.models.generate_content.return_value = mock_llm_response
            mock_genai_client.return_value = mock_instance

            res = answer_financial_question("What was the weather in Mumbai on August 15, 2026?")
            ans_lower = res["answer"].lower()
            assert "insufficient" in ans_lower or "not contain sufficient" in ans_lower


def test_e2e_live_integration():
    """Live E2E integration test against real Supabase vector database and Gemini API."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        res = answer_financial_question(
            query="What was NVIDIA's revenue according to the annual report?",
            top_k=5,
            company_filter="NVIDIA",
        )

        # 1. Valid question retrieves chunks
        assert len(res["retrieved_chunks"]) > 0

        # 2. Chunks contain valid metadata
        for c in res["retrieved_chunks"]:
            assert c["company"] == "NVIDIA"

        # 3. Answer generated from context or rate limit handled gracefully
        ans = res["answer"].lower()
        if "service busy" in ans or "rate limit" in ans:
            pass
        else:
            assert "130,497" in res["answer"] or "130.5" in res["answer"] or "revenue" in ans

            # 4 & 5. Sources and page numbers preserved
            assert len(res["sources"]) > 0
            for src in res["sources"]:
                assert "page_number" in src

        # 8. No API credentials appear in output
        res_str = str(res)
        if settings.GEMINI_API_KEY:
            assert settings.GEMINI_API_KEY not in res_str
        if settings.SUPABASE_KEY:
            assert settings.SUPABASE_KEY not in res_str
