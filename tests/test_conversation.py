import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.conversation import (
    ConversationSession,
    reformulate_query,
    rule_based_reformulate,
    answer_conversational_question,
)


def test_conversation_session_sliding_window():
    """Verify ConversationSession stores only recent context and enforces sliding window max_history limit."""
    session = ConversationSession(max_history=4)
    session.add_message("user", "Q1")
    session.add_message("assistant", "A1")
    session.add_message("user", "Q2")
    session.add_message("assistant", "A2")
    session.add_message("user", "Q3")
    session.add_message("assistant", "A3")

    assert len(session.history) == 4
    assert session.history[0] == {"role": "user", "content": "Q2"}
    assert session.history[-1] == {"role": "assistant", "content": "A3"}


def test_independent_question_reformulation_unchanged():
    """Verify independent questions remain unchanged without altering original intent."""
    history = [
        {"role": "user", "content": "What was NVIDIA's revenue?"},
        {"role": "assistant", "content": "NVIDIA's revenue was $130,497 million."},
    ]
    independent_q = "What was Apple's total net sales for fiscal 2023?"
    ref = reformulate_query(independent_q, history)

    # Independent query mentioning different entity should not be corrupted by history
    assert "Apple" in ref or ref == independent_q


def test_follow_up_question_reformulation():
    """Verify ambiguous follow-up questions are converted into standalone queries containing entity names."""
    history = [
        {"role": "user", "content": "What was NVIDIA's total revenue for fiscal 2025?"},
        {"role": "assistant", "content": "NVIDIA's revenue was $130,497 million."},
    ]
    follow_up_q = "How much did it increase?"

    ref = rule_based_reformulate(follow_up_q, history)
    assert "NVIDIA" in ref
    assert "revenue" in ref.lower() or "increase" in ref.lower()


def test_conversational_rag_follow_up_flow_mocked():
    """Deterministic unit test verifying 2-turn follow-up flow does not expose internal query processing."""
    session = ConversationSession()

    mock_rag_res1 = {
        "query": "What was NVIDIA's revenue?",
        "answer": "NVIDIA's revenue for fiscal year 2025 was $130,497 million.",
        "llm_response": "NVIDIA's revenue for fiscal year 2025 was $130,497 million.",
        "sources": [{"company": "NVIDIA", "document_id": "NVIDIA-2025-Annual-Report", "page_number": 144}],
        "retrieved_chunks": [{"similarity_score": 0.85}],
        "relevance_summary": {"retrieved_chunks_count": 1},
    }

    mock_rag_res2 = {
        "query": "How much did NVIDIA's revenue increase?",
        "answer": "NVIDIA's revenue increased 114% year-over-year.",
        "llm_response": "NVIDIA's revenue increased 114% year-over-year.",
        "sources": [{"company": "NVIDIA", "document_id": "NVIDIA-2025-Annual-Report", "page_number": 144}],
        "retrieved_chunks": [{"similarity_score": 0.88}],
        "relevance_summary": {"retrieved_chunks_count": 1},
    }

    with patch("backend.app.rag.conversation.answer_financial_question") as mock_answer:
        mock_answer.side_effect = [mock_rag_res1, mock_rag_res2]

        # Turn 1
        res1 = answer_conversational_question(session, "What was NVIDIA's revenue?")
        assert res1["original_question"] == "What was NVIDIA's revenue?"
        assert len(session.history) == 2

        # Turn 2 (Follow-up)
        res2 = answer_conversational_question(session, "How much did it increase?")
        assert res2["original_question"] == "How much did it increase?"
        assert "NVIDIA" in res2["standalone_query"]
        assert len(session.history) == 4

        # Verify user-facing answer does not leak debug strings
        assert "How much did it increase?" not in res2["answer"]
        assert "114%" in res2["answer"]


def test_conversational_rag_live():
    """Live integration test: Complete 2-turn conversational query flow."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        session = ConversationSession()

        try:
            # Turn 1
            res1 = answer_conversational_question(session, "What was NVIDIA's revenue?")
            assert len(res1["retrieved_chunks"]) > 0
            assert len(session.history) == 2

            # Turn 2 (Follow-up)
            res2 = answer_conversational_question(session, "How much did it increase?")
            assert "standalone_query" in res2
            assert "NVIDIA" in res2["standalone_query"] or "revenue" in res2["standalone_query"].lower()
            assert len(res2["retrieved_chunks"]) > 0
            assert len(session.history) == 4
        except RuntimeError as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                pass
            else:
                raise e
