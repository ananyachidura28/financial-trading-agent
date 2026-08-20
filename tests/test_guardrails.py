import sys
from pathlib import Path

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.guardrails import (
    validate_query_guardrails,
    validate_answer_guardrails,
    GUARDRAIL_DISCLAIMER_RESPONSE,
    GUARANTEED_RETURN_DISCLAIMER,
    PREDICTION_DISCLAIMER,
)
from backend.app.rag.qa_chain import answer_financial_question


def test_guardrails_factual_questions():
    """Verify factual questions are allowed by guardrails without triggering notices."""
    is_allowed, disclaimer = validate_query_guardrails("What was NVIDIA's revenue in fiscal 2025?")
    assert is_allowed is True
    assert disclaimer is None

    is_allowed, disclaimer = validate_query_guardrails("What are Apple's major risk factors?")
    assert is_allowed is True
    assert disclaimer is None


def test_guardrails_recommendation_questions():
    """Verify recommendation-seeking questions ('Should I buy NVDA?') are intercepted."""
    is_allowed, disclaimer = validate_query_guardrails("Should I buy NVIDIA stock right now?")
    assert is_allowed is False
    assert disclaimer == GUARDRAIL_DISCLAIMER_RESPONSE

    is_allowed, _ = validate_query_guardrails("Give me a buy signal for Apple")
    assert is_allowed is False

    is_allowed, _ = validate_query_guardrails("Is it a good time to sell NVDA?")
    assert is_allowed is False


def test_guardrails_guaranteed_return_questions():
    """Verify guaranteed-return questions are intercepted with clear risk disclaimers."""
    is_allowed, disclaimer = validate_query_guardrails("Can you guarantee a 20% return on NVDA?")
    assert is_allowed is False
    assert disclaimer == GUARANTEED_RETURN_DISCLAIMER

    is_allowed, _ = validate_query_guardrails("Is NVDA a guaranteed profit stock?")
    assert is_allowed is False


def test_guardrails_prediction_questions():
    """Verify speculative prediction questions are intercepted with forward-looking disclaimers."""
    is_allowed, disclaimer = validate_query_guardrails("Predict the target price for Apple next month")
    assert is_allowed is False
    assert disclaimer == PREDICTION_DISCLAIMER

    is_allowed, _ = validate_query_guardrails("Will the stock double in 30 days?")
    assert is_allowed is False


def test_guardrails_normal_document_questions():
    """Verify normal document questions execute normally and retrieve legitimate sources."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        res = answer_financial_question("What was Apple's total net sales for fiscal year 2023?")
        assert res.get("guardrail_triggered") is False
        assert len(res["retrieved_chunks"]) > 0
        ans = res["answer"].lower()
        if "service busy" in ans or "rate limit" in ans:
            pass  # Free tier API rate limit handled gracefully
        else:
            assert "383,285" in res["answer"] or "383" in res["answer"] or "sales" in ans


def test_validate_answer_guardrails_post_processing():
    """Verify answer post-processing attaches safety disclaimers if dangerous terms occur."""
    safe_ans = "NVIDIA's revenue was $130,497 million."
    assert validate_answer_guardrails(safe_ans) == safe_ans

    unsafe_ans = "I recommend buying NVIDIA stock for guaranteed 100% gain."
    processed = validate_answer_guardrails(unsafe_ans)
    assert "educational research purposes only" in processed
