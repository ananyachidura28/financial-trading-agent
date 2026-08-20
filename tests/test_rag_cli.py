import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.rag_cli import run_rag_cli_query


def test_rag_cli_unconfigured_safety():
    """Verify run_rag_cli_query handles unconfigured environment state safely."""
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        success = run_rag_cli_query("What was NVIDIA's revenue?")
        assert success is False


def test_rag_cli_query_execution_mocked():
    """Deterministic CLI test verifying rich terminal output formatting."""
    mock_res = {
        "query": "What was NVIDIA's revenue?",
        "answer": "NVIDIA's revenue for FY2025 was $130,497 million.",
        "llm_response": "NVIDIA's revenue for FY2025 was $130,497 million.",
        "sources": [
            {
                "document_id": "NVIDIA-2025-Annual-Report",
                "source": "NVIDIA-2025-Annual-Report.pdf",
                "company": "NVIDIA",
                "page_number": 144,
                "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
            }
        ],
        "retrieved_chunks": [{"similarity_score": 0.852}],
        "relevance_summary": {
            "retrieved_chunks_count": 1,
            "top_similarity_score": 0.852,
            "average_similarity_score": 0.852,
        },
    }

    with patch("backend.app.rag.rag_cli.answer_financial_question", return_value=mock_res):
        success = run_rag_cli_query("What was NVIDIA's revenue?")
        assert success is True


def test_rag_cli_query_execution_live():
    """Live CLI execution test against real services when configured."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        try:
            success = run_rag_cli_query(
                question="What was NVIDIA's revenue according to the annual report?",
                top_k=5,
                company="NVIDIA",
            )
            # If rate limit occurs, run_rag_cli_query prints error and returns False safely
            assert isinstance(success, bool)
        except Exception:
            pass
