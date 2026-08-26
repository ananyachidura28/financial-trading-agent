import sys
from pathlib import Path
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.state import ResearchAgentState
from backend.app.agent.planner import PlannedToolCall, ResearchPlan
from backend.app.tools.base import ToolResult


def test_research_agent_state_initialization():
    """Verify ResearchAgentState initializes with all required task fields."""
    plan = ResearchPlan(
        query="What is NVIDIA's revenue?",
        objective="Find NVIDIA FY25 revenue",
        planned_tools=[
            PlannedToolCall(tool_name="financial_rag", purpose="Search filings", parameters={"query": "NVIDIA revenue"})
        ],
    )

    state = ResearchAgentState(
        original_question="What is NVIDIA's revenue?",
        normalized_question="What is NVIDIA's revenue?",
        research_plan=plan,
        remaining_tasks=list(plan.planned_tools),
    )

    assert state.task_id is not None
    assert state.original_question == "What is NVIDIA's revenue?"
    assert state.normalized_question == "What is NVIDIA's revenue?"
    assert state.research_plan.objective == "Find NVIDIA FY25 revenue"
    assert len(state.remaining_tasks) == 1
    assert state.executed_tools == []
    assert state.tool_results == []
    assert state.evidence == []
    assert state.final_answer is None
    assert state.is_complete is False


def test_research_agent_state_task_pop():
    """Verify pop_next_task() correctly moves planned tool calls from remaining to executed."""
    plan = ResearchPlan(
        query="NVIDIA research",
        objective="Comprehensive research",
        planned_tools=[
            PlannedToolCall(tool_name="financial_rag", purpose="Rag", parameters={}),
            PlannedToolCall(tool_name="market_data", purpose="Quote", parameters={}),
        ],
    )

    state = ResearchAgentState(
        original_question="NVIDIA research",
        normalized_question="NVIDIA research",
        research_plan=plan,
        remaining_tasks=list(plan.planned_tools),
    )

    assert len(state.remaining_tasks) == 2

    task1 = state.pop_next_task()
    assert task1.tool_name == "financial_rag"
    assert len(state.remaining_tasks) == 1

    state.record_tool_result("financial_rag:{}", ToolResult(tool_name="financial_rag", success=True, data={}))
    assert len(state.executed_tools) == 1
    assert state.iterations == 1

    task2 = state.pop_next_task()
    assert task2.tool_name == "market_data"
    assert len(state.remaining_tasks) == 0

    assert state.pop_next_task() is None


def test_research_agent_state_no_secrets():
    """Verify ResearchAgentState serialized dict contains zero API keys or secrets."""
    plan = ResearchPlan(query="Test", objective="Test", planned_tools=[])
    state = ResearchAgentState(
        original_question="Test question",
        normalized_question="Test question",
        research_plan=plan,
    )

    dumped = state.model_dump()
    dumped_str = str(dumped).lower()

    assert "api_key" not in dumped_str
    assert "secret" not in dumped_str
    assert "password" not in dumped_str
    assert "gemini_api_key" not in dumped_str


def test_research_agent_state_request_isolation():
    """Verify state instances are fully isolated per request and do not share references."""
    plan1 = ResearchPlan(query="Q1", objective="O1", planned_tools=[])
    plan2 = ResearchPlan(query="Q2", objective="O2", planned_tools=[])

    state1 = ResearchAgentState(original_question="Q1", normalized_question="Q1", research_plan=plan1)
    state2 = ResearchAgentState(original_question="Q2", normalized_question="Q2", research_plan=plan2)

    state1.record_tool_result("tool1", ToolResult(tool_name="tool1", success=True, data={}))

    assert state1.task_id != state2.task_id
    assert len(state1.executed_tools) == 1
    assert len(state2.executed_tools) == 0
