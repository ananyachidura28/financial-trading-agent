import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.errors import (
    sanitize_log_message,
    format_user_error_message,
    ConfigurationError,
    EmbeddingError,
    RetrievalError,
    LLMGenerationError,
)
from backend.app.rag.qa_chain import generate_rag_answer, answer_financial_question
from backend.app.rag.embedder import generate_embedding


def test_secret_masking_in_logs():
    """Verify secrets, API keys, and access tokens are strictly redacted from log strings."""
    fake_key = "AIzaSyD1234567890abcdefghijklmnopqrstuv"
    fake_jwt = "eyJhYmNkZWZnaGlqa2xtbm9wcXJzdHV2d3h5ejAxMjM0NTY3ODkw.eyJhYmNkZWZnaGlqa2xtbm9wcXJzdHV2d3h5ejAxMjM0NTY3ODkw.abcdef"

    log_raw = f"Error connecting with Gemini key: {fake_key} and Supabase token: {fake_jwt}"
    sanitized = sanitize_log_message(log_raw)

    assert fake_key not in sanitized
    assert fake_jwt not in sanitized
    assert "[REDACTED_SECRET]" in sanitized


def test_user_facing_error_formatters():
    """Verify technical errors translate into clean, polite markdown messages without leaking schemas."""
    cfg_err = format_user_error_message(ConfigurationError("API key missing"))
    assert "Service Configuration Required" in cfg_err

    rate_err = format_user_error_message(LLMGenerationError("429 RESOURCE_EXHAUSTED"))
    assert "Service Busy (Rate Limit Exceeded)" in rate_err

    db_err = format_user_error_message(RetrievalError("Supabase connection reset by peer"))
    assert "Document Retrieval Unavailable" in db_err


def test_gemini_429_error_handling():
    """Verify 429 quota exhaustion is caught gracefully and returns safe user message."""
    mock_chunks = [
        {
            "content": "NVIDIA's revenue was $130,497 million.",
            "company": "NVIDIA",
            "document_id": "NVIDIA-2025-Annual-Report",
            "page_number": 144,
            "similarity_score": 0.88,
        }
    ]

    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("429 RESOURCE_EXHAUSTED: Quota exceeded")
        mock_client_cls.return_value = mock_client

        res = generate_rag_answer("What was NVIDIA's revenue?", mock_chunks)
        assert "answer" in res
        assert "Service Busy" in res["answer"] or "Rate Limit Exceeded" in res["answer"]
        assert res["insufficient_context"] is True


def test_empty_retrieval_handling():
    """Verify empty retrieval result returns insufficient context answer without crashing or calling LLM."""
    res = generate_rag_answer("What is the weather in Mumbai?", [])
    assert res["insufficient_context"] is True
    assert "available financial documents do not contain sufficient context" in res["answer"]
    assert res["sources"] == []


def test_unconfigured_credentials_handling():
    """Verify missing credentials return configuration notice rather than throwing unhandled exception."""
    with patch.object(settings, "GEMINI_API_KEY", ""):
        res = answer_financial_question("What was NVIDIA's revenue?")
        assert "Service Configuration Required" in res["answer"] or "missing" in res.get("error", "").lower()


def test_unconfigured_embedding_error_handling():
    """Verify unconfigured embedding throws Value error with clear message."""
    with patch.object(settings, "GEMINI_API_KEY", ""):
        try:
            generate_embedding("Test query")
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "configured in .env" in str(e)
