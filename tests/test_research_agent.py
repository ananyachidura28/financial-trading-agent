import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent import (
    AgentState,
    AgentRunResult,
    FinancialResearchAgent,
    ResearchPlan,
    PlannedToolCall,
)
from backend.app.tools.base import ToolResult, BaseTool


def test_agent_run_result_schema():
    """Verify AgentRunResult and AgentState schema structure and serialization."""
    plan = ResearchPlan(
        query="What is NVDA price?",
        objective="Fetch NVDA quote",
        planned_tools=[
            PlannedToolCall(
                tool_name="market_data",
                purpose="Fetch quote",
                parameters={"query": "NVDA price", "symbol": "NVDA"},
            )
        ],
    )
    obs = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "NVDA", "price": 128.50},
        sources=[{"source_type": "market", "symbol": "NVDA"}],
    )
    result = AgentRunResult(
        query="What is NVDA price?",
        final_answer="NVDA price is $128.50",
        plan=plan,
        observations=[obs],
        sources=[{"source_type": "market", "symbol": "NVDA"}],
        iterations_used=1,
        success=True,
    )

    assert result.query == "What is NVDA price?"
    assert result.iterations_used == 1
    assert result.success is True
    assert len(result.observations) == 1
    assert result.observations[0].tool_name == "market_data"

    # Test serialization to dict
    res_dict = result.model_dump()
    assert "final_answer" in res_dict
    assert "plan" in res_dict
    assert "observations" in res_dict


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_single_tool_execution(mock_registry_func):
    """Test FinancialResearchAgent executing a single-tool RAG research question."""
    mock_rag_tool = MagicMock(spec=BaseTool)
    mock_rag_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={
            "query": "What was NVIDIA FY25 revenue?",
            "answer": "NVIDIA FY25 revenue reached $130.5 billion.",
            "relevance_summary": {"retrieved_chunks_count": 3, "top_similarity_score": 0.85},
            "guardrail_triggered": False,
            "insufficient_context": False,
        },
        sources=[{"company": "NVIDIA", "document_id": "NVIDIA_2025_AR.pdf", "page_number": 45}],
    )

    mock_registry = {
        "financial_rag": mock_rag_tool,
        "market_data": MagicMock(spec=BaseTool),
        "news": MagicMock(spec=BaseTool),
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    res = agent.run("What was NVIDIA FY25 revenue?")

    assert isinstance(res, AgentRunResult)
    assert res.success is True
    assert res.iterations_used == 1
    assert "NVIDIA FY25 revenue reached $130.5 billion" in res.final_answer
    assert len(res.sources) == 1
    assert res.sources[0]["document_id"] == "NVIDIA_2025_AR.pdf"


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_market_data_execution(mock_registry_func):
    """Test FinancialResearchAgent executing a market data question."""
    mock_mkt_tool = MagicMock(spec=BaseTool)
    mock_mkt_tool.run.return_value = ToolResult(
        tool_name="market_data",
        success=True,
        data={
            "symbol": "AAPL",
            "company_name": "Apple Inc.",
            "price": 224.23,
            "currency": "USD",
            "change": 1.50,
            "percent_change": 0.67,
            "market_cap": "$3.42T",
            "provider": "Mock Market Feed",
        },
        sources=[{"source_type": "market_data_api", "symbol": "AAPL"}],
    )

    mock_registry = {
        "financial_rag": MagicMock(spec=BaseTool),
        "market_data": mock_mkt_tool,
        "news": MagicMock(spec=BaseTool),
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    res = agent.run("What is Apple's current stock price?")

    assert isinstance(res, AgentRunResult)
    assert res.success is True
    assert res.iterations_used == 1
    assert "Apple Inc. (AAPL)" in res.final_answer
    assert "$224.23" in res.final_answer
    assert res.verification_report is not None
    assert res.verification_report.is_fully_supported is True
    assert len(res.sources) == 1


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_multi_tool_execution(mock_registry_func):
    """Test FinancialResearchAgent executing a multi-tool comprehensive research request."""
    mock_rag_tool = MagicMock(spec=BaseTool)
    mock_rag_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Apple reported record FY23 Services net sales.", "insufficient_context": False},
        sources=[{"document_id": "AAPL_10K_2023.pdf", "page_number": 12}],
    )

    mock_mkt_tool = MagicMock(spec=BaseTool)
    mock_mkt_tool.run.return_value = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "AAPL", "company_name": "Apple Inc.", "price": 224.23, "currency": "USD"},
        sources=[{"source_type": "market_data_api", "symbol": "AAPL"}],
    )

    mock_news_tool = MagicMock(spec=BaseTool)
    mock_news_tool.run.return_value = ToolResult(
        tool_name="news",
        success=True,
        data={
            "company": "APPLE",
            "articles": [{"title": "Apple Services Surge", "publisher": "WSJ", "url": "https://example.com/art1"}],
        },
        sources=[{"source_type": "news_article", "title": "Apple Services Surge", "publisher": "WSJ"}],
    )

    mock_registry = {
        "financial_rag": mock_rag_tool,
        "market_data": mock_mkt_tool,
        "news": mock_news_tool,
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    res = agent.run("Give me a research summary using financial documents, market information, and recent news.")

    assert isinstance(res, AgentRunResult)
    assert res.success is True
    assert res.iterations_used == 3
    assert len(res.observations) == 3
    assert len(res.evidence) == 3
    assert "Apple reported record FY23 Services net sales" in res.final_answer
    assert "$224.23" in res.final_answer
    assert "Apple Services Surge" in res.final_answer
    assert len(res.sources) == 3


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_max_iterations_capping(mock_registry_func):
    """Verify FinancialResearchAgent enforces max_iterations limit and stops execution."""
    mock_tool = MagicMock(spec=BaseTool)
    mock_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Partial answer"},
        sources=[],
    )

    mock_registry = {
        "financial_rag": mock_tool,
        "market_data": mock_tool,
        "news": mock_tool,
    }
    mock_registry_func.return_value = mock_registry

    # Cap iterations at 1
    agent = FinancialResearchAgent(max_iterations=1, tool_registry=mock_registry)
    res = agent.run("Give me a research summary using financial documents, market information, and recent news.")

    assert isinstance(res, AgentRunResult)
    assert res.iterations_used == 1
    assert len(res.observations) == 1


@patch("backend.app.agent.agent.get_tool_registry")
def test_agent_tool_failure_graceful_handling(mock_registry_func):
    """Verify FinancialResearchAgent handles tool failures gracefully without crashing."""
    mock_failing_tool = MagicMock(spec=BaseTool)
    mock_failing_tool.run.return_value = ToolResult(
        tool_name="financial_rag",
        success=False,
        data={"query": "What is Microsoft revenue?"},
        sources=[],
        error="Database query connection failure",
    )

    mock_registry = {
        "financial_rag": mock_failing_tool,
        "market_data": MagicMock(spec=BaseTool),
        "news": MagicMock(spec=BaseTool),
    }
    mock_registry_func.return_value = mock_registry

    agent = FinancialResearchAgent(tool_registry=mock_registry)
    res = agent.run("What was Microsoft FY24 revenue?")

    assert isinstance(res, AgentRunResult)
    assert res.iterations_used == 1
    assert len(res.observations) == 1
    assert res.observations[0].success is False
    assert "Database query connection failure" in res.observations[0].error
    # Final answer should not fabricate fake revenue numbers
    assert "Executive Summary" in res.final_answer


def test_agent_state_isolation():
    """Verify ResearchAgentState maintains isolated iteration and result state per execution."""
    plan1 = ResearchPlan(query="Q1", objective="Obj1", planned_tools=[])
    plan2 = ResearchPlan(query="Q2", objective="Obj2", planned_tools=[])

    state1 = AgentState(original_question="Q1", normalized_question="Q1", research_plan=plan1, max_iterations=3)
    state2 = AgentState(original_question="Q2", normalized_question="Q2", research_plan=plan2, max_iterations=5)

    state1.iterations += 1
    state1.executed_tools.append("tool1")

    assert state1.iterations == 1
    assert state2.iterations == 0
    assert len(state1.executed_tools) == 1
    assert len(state2.executed_tools) == 0
