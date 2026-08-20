import sys
from pathlib import Path

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.router import classify_question, route_question, QuestionCategory


def test_router_document_rag_category():
    """Verify router correctly classifies DOCUMENT_RAG queries (at least 3 test questions)."""
    q1 = "What was NVIDIA's revenue according to the annual report?"
    q2 = "What are Apple's major risk factors described in its 10-K filing?"
    q3 = "How much was NVIDIA's R&D operating expense in fiscal 2025?"
    q4 = "What segment financial statements are in Apple's balance sheet?"

    for q in [q1, q2, q3, q4]:
        cat, conf = classify_question(q)
        assert cat == QuestionCategory.DOCUMENT_RAG, f"Failed for query: '{q}' (got {cat})"
        assert conf >= 0.80


def test_router_market_data_category():
    """Verify router correctly classifies MARKET_DATA queries (at least 3 test questions)."""
    q1 = "What is NVIDIA's current stock price right now?"
    q2 = "What is Apple's real-time P/E ratio and trading volume?"
    q3 = "What is the 50-day moving average and RSI for NVDA ticker?"

    for q in [q1, q2, q3]:
        cat, conf = classify_question(q)
        assert cat == QuestionCategory.MARKET_DATA, f"Failed for query: '{q}' (got {cat})"
        assert conf >= 0.80


def test_router_news_category():
    """Verify router correctly classifies NEWS queries (at least 3 test questions)."""
    q1 = "What is the latest breaking news about Apple today?"
    q2 = "Show me recent press releases and CEO statements for NVIDIA."
    q3 = "What happened this week in market news regarding tech stocks?"

    for q in [q1, q2, q3]:
        cat, conf = classify_question(q)
        assert cat == QuestionCategory.NEWS, f"Failed for query: '{q}' (got {cat})"
        assert conf >= 0.80


def test_router_general_category():
    """Verify router correctly classifies GENERAL queries (at least 3 test questions)."""
    q1 = "What is the capital city of France?"
    q2 = "How do you calculate compound interest formula?"
    q3 = "Hello, what can you help me with?"

    for q in [q1, q2, q3]:
        cat, conf = classify_question(q)
        assert cat == QuestionCategory.GENERAL, f"Failed for query: '{q}' (got {cat})"
        assert conf >= 0.70


def test_router_ambiguous_question_handling():
    """Verify router handles ambiguous or edge-case questions safely."""
    q_ambiguous = "Tell me about tech companies"
    res = route_question(q_ambiguous)

    assert "category" in res
    assert "confidence" in res
    assert res["category"] in [c.value for c in QuestionCategory]
    assert res["confidence"] > 0.0

    # Empty query safety
    empty_res = route_question("")
    assert empty_res["category"] == QuestionCategory.GENERAL.value
    assert empty_res["confidence"] == 1.0
