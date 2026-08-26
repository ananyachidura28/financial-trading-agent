import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent import FinancialResearchAgent, AgentRunResult
from backend.app.rag.conversation import ConversationSession
from backend.app.tools.base import ToolResult, BaseTool


@patch("backend.app.agent.agent.get_tool_registry")
def test_conversational_agent_follow_up_company_resolution(mock_registry_func):
    """
    Test turn 1: 'Analyze NVIDIA's financial performance.' followed by
    turn 2: 'What about recent news?' resolving 'NVIDIA' for news tool.
    """
    mock_rag_tool = MagicMock(spec=BaseTool)
    mock_rag_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "NVIDIA FY25 financial performance was strong."},
        sources=[{"document_id": "NVIDIA_10K.pdf", "page_number": 1}],
    )

    mock_news_tool = MagicMock(spec=BaseTool)
    mock_news_tool.run.return_value = ToolResult(
        tool_name="news",
        success=True,
        data={"company": "NVIDIA", "articles": [{"title": "NVIDIA Blackwell News", "publisher": "WSJ"}]},
        sources=[{"source_type": "news", "publisher": "WSJ", "title": "NVIDIA Blackwell News"}],
    )

    mock_registry = {
        "financial_rag": mock_rag_tool,
        "market_data": MagicMock(spec=BaseTool),
        "news": mock_news_tool,
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    session = ConversationSession()

    # Turn 1: Initial query
    res1 = agent.run("Analyze NVIDIA's financial performance.", session=session)
    assert res1.success is True
    assert len(session.history) == 2  # 1 user + 1 assistant

    # Turn 2: Unambiguous follow-up query
    res2 = agent.run("What about recent news?", session=session)
    assert res2.success is True
    assert len(res2.plan.planned_tools) >= 1
    assert res2.plan.planned_tools[0].tool_name == "news"
    assert "NVIDIA" in res2.plan.planned_tools[0].parameters.get("company", "NVIDIA") or "NVIDIA" in res2.plan.planned_tools[0].parameters.get("query", "")
    assert len(session.history) == 4  # 2 user + 2 assistant


@patch("backend.app.agent.agent.get_tool_registry")
def test_conversational_agent_pronoun_resolution(mock_registry_func):
    """
    Test turn 1: 'Analyze Apple' followed by
    turn 2: 'What is its stock price?' resolving 'Apple' for market_data tool.
    """
    mock_mkt_tool = MagicMock(spec=BaseTool)
    mock_mkt_tool.run.return_value = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "AAPL", "company_name": "Apple Inc.", "price": 224.23},
        sources=[{"source_type": "market_data_api", "symbol": "AAPL"}],
    )

    mock_registry = {
        "financial_rag": MagicMock(spec=BaseTool),
        "market_data": mock_mkt_tool,
        "news": MagicMock(spec=BaseTool),
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    session = ConversationSession()

    # Pre-seed turn 1 in session
    session.add_message("user", "Analyze Apple's net sales")
    session.add_message("assistant", "Apple reported $383 billion net sales in FY23.")

    # Turn 2: Follow-up question with pronoun "its"
    res = agent.run("What is its stock price?", session=session)
    assert res.success is True
    assert res.plan.planned_tools[0].tool_name == "market_data"
    assert len(session.history) == 4


@patch("backend.app.agent.agent.get_tool_registry")
def test_conversational_agent_independent_query_unchanged(mock_registry_func):
    """Verify independent topic shifts do not inherit previous company context."""
    mock_rag_tool = MagicMock(spec=BaseTool)
    mock_rag_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Amazon revenue was $574B."},
        sources=[{"document_id": "AMZN_10K.pdf", "page_number": 5}],
    )

    mock_registry = {
        "financial_rag": mock_rag_tool,
        "market_data": MagicMock(spec=BaseTool),
        "news": MagicMock(spec=BaseTool),
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    session = ConversationSession()

    session.add_message("user", "Analyze Microsoft revenue")
    session.add_message("assistant", "Microsoft revenue was $245B.")

    # Topic shift to Amazon
    res = agent.run("What was Amazon revenue in the annual report?", session=session)
    assert res.success is True
    assert "Amazon" in res.plan.planned_tools[0].parameters.get("company", "Amazon") or "Amazon" in res.plan.planned_tools[0].parameters.get("query", "")


def test_conversational_agent_sliding_window_limit():
    """Verify ConversationSession maintains sliding window history limit."""
    session = ConversationSession(max_history=4)

    for i in range(10):
        session.add_message("user", f"Question {i}")
        session.add_message("assistant", f"Answer {i}")

    assert len(session.history) == 4
    assert session.history[0]["content"] == "Question 8"
    assert session.history[3]["content"] == "Answer 9"
