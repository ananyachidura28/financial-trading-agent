import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent import FinancialResearchAgent, AgentRunResult, AgentPerformanceMetrics
from backend.app.tools.base import BaseTool, ToolResult


@patch("backend.app.agent.agent.get_tool_registry")
def test_multi_tool_request_performance_audit(mock_registry_func):
    """
    Audit a complete multi-tool research request measuring LLM calls, embedding calls,
    external API calls, retrieval ops, tool calls, context size, and execution time safely.
    """
    # 1. Mock Tools
    mock_rag = MagicMock(spec=BaseTool)
    mock_rag.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "NVIDIA reported FY25 revenue of $130.5 billion, representing 122% YoY growth."},
        sources=[{"document_id": "NVIDIA_10K_2025.pdf", "page_number": 45}],
    )

    mock_mkt = MagicMock(spec=BaseTool)
    mock_mkt.run.return_value = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "NVDA", "company_name": "NVIDIA Corporation", "price": 128.50, "market_cap": "$3.15T"},
        sources=[{"source_type": "market_data_api", "symbol": "NVDA"}],
    )

    mock_news = MagicMock(spec=BaseTool)
    mock_news.run.return_value = ToolResult(
        tool_name="news",
        success=True,
        data={"company": "NVIDIA", "articles": [{"title": "Blackwell Chip Demand Surges", "publisher": "Reuters"}]},
        sources=[{"source_type": "news_article", "title": "Blackwell Chip Demand Surges", "publisher": "Reuters"}],
    )

    mock_registry = {
        "financial_rag": mock_rag,
        "market_data": mock_mkt,
        "news": mock_news,
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    query = "Give me a research summary using financial documents, market information, and recent news for NVIDIA."

    # 2. Run multi-tool request
    result = agent.run(query)

    assert isinstance(result, AgentRunResult)
    assert result.success is True
    assert result.metrics is not None
    metrics = result.metrics

    # 3. Verify Audited Resource Counts
    assert isinstance(metrics, AgentPerformanceMetrics)
    assert metrics.tool_calls_count == 3
    assert metrics.llm_calls_count >= 2  # 1 Planner + 1 Synthesis/RAG
    assert metrics.embedding_calls_count >= 1  # 1 RAG query embedding
    assert metrics.external_api_calls_count == 2  # Finnhub + NewsAPI
    assert metrics.retrieval_operations_count == 1  # RAG vector+keyword search
    assert metrics.approximate_context_size_chars > 0
    assert metrics.execution_time_ms > 0.0

    # 4. Verify Tool Breakdown
    assert metrics.tool_breakdown["financial_rag"] == 1
    assert metrics.tool_breakdown["market_data"] == 1
    assert metrics.tool_breakdown["news"] == 1

    # 5. Verify Zero Secrets or Tokens Logged in Safe Metric Dictionary
    safe_dict = metrics.to_safe_dict()
    safe_str = str(safe_dict).lower()

    assert "api_key" not in safe_str
    assert "secret" not in safe_str
    assert "password" not in safe_str
    assert "gemini_api_key" not in safe_str
