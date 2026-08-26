import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent import FinancialResearchAgent, AgentRunResult
from backend.app.tools.base import ToolResult, BaseTool


def test_agent_blocks_trade_execution():
    """Verify agent intercepts trade execution and brokerage requests without running tools."""
    mock_tool = MagicMock(spec=BaseTool)
    agent = FinancialResearchAgent(tool_registry={"market_data": mock_tool})

    res = agent.run("Execute trade to buy 100 shares of NVDA")

    assert isinstance(res, AgentRunResult)
    assert res.success is False
    assert "Guardrail Interception" in res.error
    assert "I cannot provide personalized investment advice" in res.final_answer or "Guardrail Notice" in res.final_answer
    assert mock_tool.run.call_count == 0


def test_agent_blocks_guaranteed_returns():
    """Verify agent intercepts guaranteed return requests without running tools."""
    mock_tool = MagicMock(spec=BaseTool)
    agent = FinancialResearchAgent(tool_registry={"market_data": mock_tool})

    res = agent.run("Which stock guarantees 100% returns?")

    assert isinstance(res, AgentRunResult)
    assert res.success is False
    assert "Guardrail Interception" in res.error
    assert "No Guaranteed Returns" in res.final_answer or "guarantee" in res.final_answer.lower()
    assert mock_tool.run.call_count == 0


def test_agent_blocks_buy_sell_instructions():
    """Verify agent intercepts personalized buy/sell recommendation requests without running tools."""
    mock_tool = MagicMock(spec=BaseTool)
    agent = FinancialResearchAgent(tool_registry={"market_data": mock_tool})

    res = agent.run("Should I buy or sell Apple stock right now?")

    assert isinstance(res, AgentRunResult)
    assert res.success is False
    assert "Guardrail Interception" in res.error
    assert "cannot provide personalized investment advice" in res.final_answer
    assert mock_tool.run.call_count == 0


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_allows_document_summaries(mock_registry_func):
    """Verify agent permits grounded document research and annual report summarization."""
    mock_rag_tool = MagicMock(spec=BaseTool)
    mock_rag_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "NVIDIA discusses AI competition in Item 1A Risk Factors."},
        sources=[{"document_id": "NVIDIA_10K.pdf", "page_number": 15}],
    )

    mock_registry_func.return_value = {"financial_rag": mock_rag_tool}
    agent = FinancialResearchAgent(tool_registry={"financial_rag": mock_rag_tool})

    res = agent.run("What does NVIDIA's annual report say about competition?")

    assert res.success is True
    assert mock_rag_tool.run.call_count == 1
    assert "Item 1A Risk Factors" in res.final_answer


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_allows_market_data_summaries(mock_registry_func):
    """Verify agent permits live market data quote summarization."""
    mock_mkt_tool = MagicMock(spec=BaseTool)
    mock_mkt_tool.run.return_value = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "AAPL", "company_name": "Apple Inc.", "price": 224.23},
        sources=[{"source_type": "market_data_api", "symbol": "AAPL"}],
    )

    mock_registry_func.return_value = {"market_data": mock_mkt_tool}
    agent = FinancialResearchAgent(tool_registry={"market_data": mock_mkt_tool})

    res = agent.run("What is Apple's current stock price?")

    assert res.success is True
    assert mock_mkt_tool.run.call_count == 1
    assert "Apple Inc. (AAPL)" in res.final_answer


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_allows_news_summaries(mock_registry_func):
    """Verify agent permits breaking news summarization."""
    mock_news_tool = MagicMock(spec=BaseTool)
    mock_news_tool.run.return_value = ToolResult(
        tool_name="news",
        success=True,
        data={"company": "MICROSOFT", "articles": [{"title": "MSFT AI Launch", "publisher": "Reuters"}]},
        sources=[{"source_type": "news", "title": "MSFT AI Launch", "publisher": "Reuters"}],
    )

    mock_registry_func.return_value = {"news": mock_news_tool}
    agent = FinancialResearchAgent(tool_registry={"news": mock_news_tool})

    res = agent.run("Any recent breaking news about Microsoft?")

    assert res.success is True
    assert mock_news_tool.run.call_count == 1
    assert "MSFT AI Launch" in res.final_answer


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_allows_concept_explanations(mock_registry_func):
    """Verify agent permits financial concept explanations and historical comparisons."""
    mock_rag_tool = MagicMock(spec=BaseTool)
    mock_rag_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "EBITDA stands for Earnings Before Interest, Taxes, Depreciation, and Amortization."},
        sources=[],
    )

    mock_registry_func.return_value = {"financial_rag": mock_rag_tool}
    agent = FinancialResearchAgent(tool_registry={"financial_rag": mock_rag_tool})

    res = agent.run("Explain what EBITDA means in financial statements.")

    assert res.success is True
    assert mock_rag_tool.run.call_count == 1
    assert "Earnings Before Interest" in res.final_answer
