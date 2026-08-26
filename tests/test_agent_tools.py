import sys
from pathlib import Path
from unittest.mock import patch
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.tools import (
    ToolResult,
    BaseTool,
    FinancialRAGTool,
    MarketDataTool,
    NewsTool,
    get_tool_registry,
)


def test_tool_result_schema():
    """Verify ToolResult schema properties and default values."""
    res = ToolResult(
        tool_name="test_tool",
        success=True,
        data={"key": "value"},
        sources=[{"source_type": "test", "name": "source1"}],
    )
    
    assert res.tool_name == "test_tool"
    assert res.success is True
    assert res.data == {"key": "value"}
    assert len(res.sources) == 1
    assert res.sources[0]["name"] == "source1"
    assert res.timestamp is not None
    assert res.error is None

    # Test serialization to dict
    res_dict = res.model_dump()
    assert "tool_name" in res_dict
    assert "success" in res_dict
    assert "data" in res_dict
    assert "sources" in res_dict
    assert "timestamp" in res_dict
    assert "error" in res_dict


def test_tool_registry():
    """Verify registry returns standard tools mapping."""
    registry = get_tool_registry()
    assert "financial_rag" in registry
    assert "market_data" in registry
    assert "news" in registry

    assert isinstance(registry["financial_rag"], FinancialRAGTool)
    assert isinstance(registry["market_data"], MarketDataTool)
    assert isinstance(registry["news"], NewsTool)


@patch("backend.app.tools.financial_rag_tool.answer_financial_question")
def test_financial_rag_tool_explicit_inputs(mock_answer):
    """Verify FinancialRAGTool with explicit query, company, document_type, and year inputs."""
    mock_answer.return_value = {
        "query": "What was net revenue? (Fiscal Year 2025)",
        "answer": "NVIDIA FY2025 net revenue was $130.5 billion.",
        "sources": [
            {
                "company": "NVIDIA",
                "document_id": "NVIDIA_2025_Annual_Report.pdf",
                "document_type": "10-K",
                "page_number": 45,
                "similarity_score": 0.88,
                "chunk_id": "chunk_045",
            }
        ],
        "retrieved_chunks": [
            {
                "chunk_id": "chunk_045",
                "company": "NVIDIA",
                "document_id": "NVIDIA_2025_Annual_Report.pdf",
                "page_number": 45,
                "similarity_score": 0.88,
                "content": "Revenue for fiscal year 2025 reached $130.5 billion.",
            }
        ],
        "relevance_summary": {"retrieved_chunks_count": 1, "top_similarity_score": 0.88, "average_similarity_score": 0.88},
        "guardrail_triggered": False,
        "insufficient_context": False,
        "error": None,
    }

    tool = FinancialRAGTool()
    res = tool.run(
        query="What was net revenue?",
        company="NVIDIA",
        document_type="10-K",
        year=2025,
    )

    assert isinstance(res, ToolResult)
    assert res.tool_name == "financial_rag"
    assert res.success is True
    assert res.data["company"] == "NVIDIA"
    assert res.data["document_type"] == "10-K"
    assert res.data["year"] == "2025"
    assert len(res.data["evidence"]) == 1
    assert res.data["evidence"][0]["chunk_id"] == "chunk_045"
    assert len(res.sources) == 1
    assert res.sources[0]["document_id"] == "NVIDIA_2025_Annual_Report.pdf"

    # Verify underlying pipeline called with hybrid retrieval and explicit filters
    mock_answer.assert_called_once_with(
        query="What was net revenue? (Fiscal Year 2025)",
        top_k=5,
        company_filter="NVIDIA",
        document_type_filter="10-K",
        relevance_threshold=0.25,
        retrieval_mode="hybrid",
    )


@patch("backend.app.tools.financial_rag_tool.answer_financial_question")
def test_financial_rag_tool_no_results_handling(mock_answer):
    """Verify FinancialRAGTool handles no-result or low-relevance cases gracefully."""
    mock_answer.return_value = {
        "query": "What is Microsoft Azure FY24 revenue?",
        "answer": "The available financial documents do not contain sufficient context to answer this question accurately.",
        "sources": [],
        "retrieved_chunks": [],
        "relevance_summary": {"retrieved_chunks_count": 0, "top_similarity_score": 0.0, "average_similarity_score": 0.0},
        "guardrail_triggered": False,
        "insufficient_context": True,
        "error": None,
    }

    tool = FinancialRAGTool()
    res = tool.run(query="What is Microsoft Azure FY24 revenue?", company="Microsoft")

    assert isinstance(res, ToolResult)
    assert res.tool_name == "financial_rag"
    assert res.success is True
    assert res.data["insufficient_context"] is True
    assert len(res.sources) == 0
    assert len(res.data["evidence"]) == 0
    assert res.error is None


@patch("backend.app.tools.financial_rag_tool.answer_financial_question")
def test_financial_rag_tool_error_handling(mock_answer):
    """Verify FinancialRAGTool catches exceptions cleanly."""
    mock_answer.side_effect = RuntimeError("Database connection timeout")

    tool = FinancialRAGTool()
    res = tool.run(query="What was Apple revenue?")

    assert isinstance(res, ToolResult)
    assert res.tool_name == "financial_rag"
    assert res.success is False
    assert res.error is not None
    assert "Database connection timeout" in res.error


def test_market_data_tool_success():
    """Verify MarketDataTool retrieves stock quotes for known tickers."""
    tool = MarketDataTool()
    assert tool.name == "market_data"

    res = tool.run(query="What is NVDA stock price?")
    assert isinstance(res, ToolResult)
    assert res.tool_name == "market_data"
    assert res.success is True
    assert res.data["symbol"] == "NVDA"
    assert "NVIDIA" in res.data["company_name"]
    assert res.data["price"] > 0
    assert len(res.sources) == 1
    assert res.sources[0]["symbol"] == "NVDA"
    assert res.error is None


def test_market_data_tool_unknown_ticker():
    """Verify MarketDataTool returns failure result for invalid tickers."""
    tool = MarketDataTool()
    res = tool.run(query="What is UNKNOWN_XYZ stock price?")

    assert isinstance(res, ToolResult)
    assert res.tool_name == "market_data"
    assert res.success is False
    assert res.error is not None
    assert "Unable to identify a valid stock ticker" in res.error or "No market data" in res.error


def test_news_tool_success():
    """Verify NewsTool retrieves headlines for matching company."""
    tool = NewsTool()
    assert tool.name == "news"

    res = tool.run(query="What is the latest news for Apple?")
    assert isinstance(res, ToolResult)
    assert res.tool_name == "news"
    assert res.success is True
    assert res.data["company"] in ("APPLE", "AAPL")
    assert res.data["article_count"] > 0
    assert len(res.sources) > 0
    assert res.error is None


def test_news_tool_empty_match():
    """Verify NewsTool handles unmatched company query gracefully."""
    tool = NewsTool()
    res = tool.run(query="What is the general market headline?")

    assert isinstance(res, ToolResult)
    assert res.tool_name == "news"
    assert res.success is True
    assert res.data["article_count"] == 0
    assert res.error is None


def test_tools_independently_testable():
    """Verify tools can be run independently without shared state."""
    rag_tool = FinancialRAGTool()
    market_tool = MarketDataTool()
    news_tool = NewsTool()

    res_market = market_tool.run("AAPL price")
    res_news = news_tool.run("NVIDIA headlines")

    assert res_market.tool_name == "market_data"
    assert res_news.tool_name == "news"
    assert res_market.tool_name != res_news.tool_name
