import sys
from pathlib import Path
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent import (
    PlannedToolCall,
    ResearchPlan,
    ResearchPlanner,
)


def test_research_plan_schema_validation():
    """Verify Pydantic schema structure and serialization for ResearchPlan."""
    call = PlannedToolCall(
        tool_name="financial_rag",
        purpose="Retrieve revenue metrics",
        parameters={"query": "NVIDIA revenue", "company": "NVIDIA"},
    )
    plan = ResearchPlan(
        query="What was NVIDIA FY25 revenue?",
        objective="Retrieve FY25 revenue from annual report.",
        planned_tools=[call],
    )

    assert plan.query == "What was NVIDIA FY25 revenue?"
    assert len(plan.planned_tools) == 1
    assert plan.planned_tools[0].tool_name == "financial_rag"
    assert plan.planned_tools[0].parameters["company"] == "NVIDIA"

    # Test dict serialization
    plan_dict = plan.model_dump()
    assert "query" in plan_dict
    assert "objective" in plan_dict
    assert "planned_tools" in plan_dict
    assert plan_dict["planned_tools"][0]["tool_name"] == "financial_rag"


def test_single_tool_financial_rag_plan():
    """Verify single-tool plan for annual report filing questions."""
    planner = ResearchPlanner()
    plan = planner.create_plan("What does NVIDIA's annual report say about competition?")

    assert isinstance(plan, ResearchPlan)
    assert len(plan.planned_tools) == 1
    assert plan.planned_tools[0].tool_name == "financial_rag"
    assert "NVIDIA" in plan.planned_tools[0].parameters.get("company", "NVIDIA")


def test_single_tool_market_data_plan():
    """Verify single-tool plan for stock price questions."""
    planner = ResearchPlanner()
    plan = planner.create_plan("What is Apple's current stock price?")

    assert isinstance(plan, ResearchPlan)
    assert len(plan.planned_tools) == 1
    assert plan.planned_tools[0].tool_name == "market_data"
    assert "AAPL" in plan.planned_tools[0].parameters.get("symbol", "AAPL") or "Apple" in plan.planned_tools[0].parameters.get("query", "")


def test_single_tool_news_plan():
    """Verify single-tool plan for breaking news questions."""
    planner = ResearchPlanner()
    plan = planner.create_plan("Any recent breaking news about Microsoft?")

    assert isinstance(plan, ResearchPlan)
    assert len(plan.planned_tools) == 1
    assert plan.planned_tools[0].tool_name == "news"


def test_multi_tool_comprehensive_plan():
    """Verify multi-tool plan for comprehensive research questions."""
    planner = ResearchPlanner()
    plan = planner.create_plan("Give me a research summary using financial documents, market information, and recent news.")

    assert isinstance(plan, ResearchPlan)
    assert len(plan.planned_tools) == 3

    tool_names = [call.tool_name for call in plan.planned_tools]
    assert "financial_rag" in tool_names
    assert "market_data" in tool_names
    assert "news" in tool_names


def test_parameter_extraction_in_plan():
    """Verify target company and fiscal year extraction into tool parameters."""
    planner = ResearchPlanner()
    plan = planner.create_plan("What was Apple FY2023 net sales in the 10-K report?")

    assert len(plan.planned_tools) == 1
    call = plan.planned_tools[0]
    assert call.tool_name == "financial_rag"
    assert call.parameters.get("company") == "Apple"
    assert call.parameters.get("year") in ("2023", "FY2023")


def test_ambiguous_question_safe_handling():
    """Verify safe default plan formulation for ambiguous or empty queries."""
    planner = ResearchPlanner()
    
    # Ambiguous general question
    plan_general = planner.create_plan("Tell me about tech trends")
    assert isinstance(plan_general, ResearchPlan)
    assert len(plan_general.planned_tools) >= 1

    # Empty question
    plan_empty = planner.create_plan("")
    assert isinstance(plan_empty, ResearchPlan)
    assert len(plan_empty.planned_tools) == 0
