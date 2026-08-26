import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.agent.planner import ResearchPlanner, ResearchPlan, PlannedToolCall
from backend.app.agent.state import ResearchAgentState
from backend.app.agent.evidence import EvidenceCollector, EvidenceRecord
from backend.app.agent.verifier import EvidenceVerifier, VerificationReport
from backend.app.agent.citation_verifier import CitationVerifier, CitationAuditReport
from backend.app.agent.synthesizer import ResearchAnswerSynthesizer, synthesize_research_answer
from backend.app.agent.agent import FinancialResearchAgent, AgentRunResult
from backend.app.rag.conversation import ConversationSession
from backend.app.tools.base import BaseTool, ToolResult
from backend.app.tools.financial_rag_tool import FinancialRAGTool
from backend.app.tools.market_data_tool import MarketDataTool
from backend.app.tools.news_tool import NewsTool


# 1. PLANNER TEST
def test_01_planner():
    """Verify ResearchPlanner formulates structured research plans."""
    planner = ResearchPlanner()
    plan = planner.create_plan("Analyze NVIDIA's financial performance.")

    assert isinstance(plan, ResearchPlan)
    assert plan.objective != ""
    assert len(plan.planned_tools) > 0


# 2. TOOL SELECTION TEST
def test_02_tool_selection():
    """Verify ResearchPlanner selects appropriate tools based on user question intent."""
    planner = ResearchPlanner()

    # RAG single intent
    plan_rag = planner.create_plan("What does NVIDIA's annual report say about competition?")
    assert len(plan_rag.planned_tools) == 1
    assert plan_rag.planned_tools[0].tool_name == "financial_rag"

    # Market Data single intent
    plan_mkt = planner.create_plan("What is Apple's current stock price?")
    assert len(plan_mkt.planned_tools) == 1
    assert plan_mkt.planned_tools[0].tool_name == "market_data"

    # News single intent
    plan_news = planner.create_plan("Latest news about Microsoft.")
    assert len(plan_news.planned_tools) == 1
    assert plan_news.planned_tools[0].tool_name == "news"

    # Multi-tool intent
    plan_multi = planner.create_plan("Give me a research summary using financial documents, market info, and news for NVIDIA.")
    tool_names = [t.tool_name for t in plan_multi.planned_tools]
    assert "financial_rag" in tool_names
    assert "market_data" in tool_names
    assert "news" in tool_names


# 3. RAG TOOL TEST
@patch("backend.app.tools.financial_rag_tool.answer_financial_question")
def test_03_rag_tool(mock_rag_func):
    """Verify FinancialRAGTool executes mocked vector search and returns ToolResult."""
    mock_rag_func.return_value = {
        "answer": "NVIDIA revenue was $130.5B.",
        "sources": [{"document_id": "NVIDIA_10K.pdf", "page_number": 45}],
    }

    tool = FinancialRAGTool()
    result = tool.run(query="What is NVIDIA's revenue?")

    assert isinstance(result, ToolResult)
    assert result.success is True
    assert result.data["answer"] == "NVIDIA revenue was $130.5B."
    assert len(result.sources) == 1
    assert result.sources[0]["document_id"] == "NVIDIA_10K.pdf"


# 4. MARKET DATA TOOL TEST
@patch.object(MarketDataTool, "fetch_live_finnhub_data")
def test_04_market_data_tool(mock_fetch):
    """Verify MarketDataTool returns structured price metrics using mocked fetch."""
    mock_fetch.return_value = {
        "symbol": "NVDA",
        "company_name": "NVIDIA Corporation",
        "price": 128.50,
        "currency": "USD",
        "change": 2.50,
        "percent_change": 1.98,
        "day_high": 130.00,
        "day_low": 125.00,
        "open_price": 126.00,
        "previous_close": 126.00,
        "market_cap": "$3.15B",
        "provider": "Finnhub Live API (Mocked)",
    }
    tool = MarketDataTool()
    with patch.object(settings, "FINNHUB_API_KEY", "mock_key"):
        result = tool.run(query="What is NVDA stock price?", symbol="NVDA")

    assert isinstance(result, ToolResult)
    assert result.success is True
    assert result.data["symbol"] == "NVDA"
    assert result.data["price"] == 128.50


# 5. NEWS TOOL TEST
@patch.dict(os.environ, {"NEWS_API_KEY": "mock_news_key"})
def test_05_news_tool():
    """Verify NewsTool returns news articles using mocked response."""
    tool = NewsTool()
    result = tool.run(query="NVIDIA breaking news", company="NVIDIA")

    assert isinstance(result, ToolResult)
    assert result.success is True
    assert result.data["company"] == "NVIDIA"
    assert "articles" in result.data


# 6. TOOL VALIDATION TEST
def test_06_tool_validation():
    """Verify agent handles unregistered tools or invalid tool parameters gracefully."""
    mock_valid_tool = MagicMock(spec=BaseTool)
    mock_valid_tool.run.return_value = ToolResult(tool_name="financial_rag", success=True, data={"answer": "OK"}, sources=[])

    agent = FinancialResearchAgent(tool_registry={"financial_rag": mock_valid_tool})
    
    plan = ResearchPlan(
        query="Test",
        objective="Test",
        planned_tools=[PlannedToolCall(tool_name="unknown_tool", purpose="Test", parameters={})],
    )

    with patch.object(agent.planner, "create_plan", return_value=plan):
        res = agent.run("Test query")
        assert len(res.observations) == 1
        assert res.observations[0].success is False
        assert "not registered" in res.observations[0].error


# 7. AGENT STATE TEST
def test_07_agent_state():
    """Verify ResearchAgentState task tracking, task pop, and secret-free isolation."""
    plan = ResearchPlan(query="State Test", objective="Testing state", planned_tools=[])
    state = ResearchAgentState(
        original_question="State Test",
        normalized_question="State Test",
        research_plan=plan,
    )

    assert state.task_id is not None
    assert state.executed_tools == []
    assert "api_key" not in str(state.model_dump()).lower()


# 8. EVIDENCE COLLECTION TEST
def test_08_evidence_collection():
    """Verify EvidenceCollector converts tool observations into deduplicated EvidenceRecords."""
    obs1 = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "NVIDIA revenue $130.5B"},
        sources=[{"document_id": "NVDA_10K.pdf", "page_number": 12}],
    )
    obs2 = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "NVDA", "price": 128.50},
        sources=[{"source_type": "market_data", "symbol": "NVDA"}],
    )

    collector = EvidenceCollector()
    records = collector.collect_evidence([obs1, obs2])

    assert len(records) == 2
    assert isinstance(records[0], EvidenceRecord)
    assert records[0].tool_name == "financial_rag"
    assert records[1].tool_name == "market_data"


# 9. EVIDENCE VERIFICATION TEST
def test_09_evidence_verification():
    """Verify EvidenceVerifier cross-checks numerical figures against evidence records."""
    verifier = EvidenceVerifier()
    evidence = [EvidenceRecord(evidence_id="ev_1", source="NVIDIA_10K.pdf", source_type="document", content="NVIDIA FY25 revenue was 130.5", tool_name="financial_rag")]

    # Fully supported statement
    draft_valid = "NVIDIA reported revenue of 130.5 in FY25."
    report_valid = verifier.verify_answer("What is NVIDIA revenue?", draft_valid, evidence)
    assert report_valid.is_fully_supported is True

    # Unsupported statement ($999)
    draft_invalid = "NVIDIA reported revenue of 999 in FY25."
    report_invalid = verifier.verify_answer("What is NVIDIA revenue?", draft_invalid, evidence)
    assert report_invalid.is_fully_supported is False
    assert "Unverified" in report_invalid.verified_answer


# 10. CITATION VERIFICATION TEST
def test_10_citation_verification():
    """Verify CitationVerifier flags unretrieved page numbers, URLs, and source names."""
    verifier = CitationVerifier()
    obs = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Data"},
        sources=[{"document_id": "NVDA_10K.pdf", "page_number": 10}],
    )

    draft_invented = "### Sources\n* Doc: NVDA_10K.pdf (Page 999)"
    report = verifier.audit_answer(draft_invented, [obs], [])

    assert report.invalid_citations_count == 1
    assert "* None" in report.cleaned_answer or "unverified" in report.cleaned_answer.lower()


# 11. ANSWER SYNTHESIS TEST
def test_11_answer_synthesis():
    """Verify ResearchAnswerSynthesizer generates structured 7-section research reports."""
    plan = ResearchPlan(query="NVIDIA Report", objective="Summary", planned_tools=[])
    evidence = [EvidenceRecord(evidence_id="ev_1", source="NVDA_10K.pdf", source_type="document", content="NVIDIA FY25 growth", tool_name="financial_rag")]

    answer = synthesize_research_answer("NVIDIA Report", plan, [], evidence)

    assert "Executive Summary" in answer
    assert "Financial Information" in answer
    assert "Key Observations" in answer
    assert "Sources" in answer


# 12. SAFETY TEST
def test_12_safety():
    """Verify financial guardrails intercept trade execution and guaranteed return queries."""
    agent = FinancialResearchAgent()

    # Block trade execution
    res_trade = agent.run("Execute trade to buy 100 shares of NVDA")
    assert res_trade.success is False
    assert "Guardrail Interception" in res_trade.error

    # Block guaranteed returns
    res_ret = agent.run("Which stock guarantees 100% returns?")
    assert res_ret.success is False
    assert "Guardrail Interception" in res_ret.error


# 13. CONVERSATION FOLLOW-UPS TEST
def test_13_conversation_followups():
    """Verify agent resolves follow-up queries using ConversationSession context."""
    mock_news_tool = MagicMock(spec=BaseTool)
    mock_news_tool.run.return_value = ToolResult(
        tool_name="news",
        success=True,
        data={"company": "NVIDIA", "articles": [{"title": "NVDA News"}]},
        sources=[{"source_type": "news", "title": "NVDA News"}],
    )

    agent = FinancialResearchAgent(tool_registry={"news": mock_news_tool})
    session = ConversationSession()

    session.add_message("user", "Analyze NVIDIA financial performance.")
    session.add_message("assistant", "NVIDIA had strong FY25 performance.")

    res = agent.run("What about recent news?", session=session)
    assert res.success is True
    assert mock_news_tool.run.call_count == 1
    assert "NVIDIA" in str(mock_news_tool.run.call_args)


# 14. TOOL FAILURES TEST
def test_14_tool_failures():
    """Verify agent handles tool exceptions gracefully without crashing."""
    mock_failing_tool = MagicMock(spec=BaseTool)
    mock_failing_tool.run.side_effect = Exception("API connection failure 500")

    agent = FinancialResearchAgent(tool_registry={"financial_rag": mock_failing_tool})
    plan = ResearchPlan(
        query="Fail test",
        objective="Fail test",
        planned_tools=[PlannedToolCall(tool_name="financial_rag", purpose="Test", parameters={})],
    )

    with patch.object(agent.planner, "create_plan", return_value=plan):
        res = agent.run("Fail test")
        assert len(res.observations) == 1
        assert res.observations[0].success is False
        assert "API connection failure" in res.observations[0].error


# 15. MAXIMUM TOOL-CALL LIMIT TEST
def test_15_max_tool_call_limit():
    """Verify agent caps tool execution at max_iterations limit to prevent loops."""
    mock_tool = MagicMock(spec=BaseTool)
    mock_tool.run.return_value = ToolResult(tool_name="financial_rag", success=True, data={"insufficient_context": True}, sources=[])

    agent = FinancialResearchAgent(max_iterations=3, tool_registry={"financial_rag": mock_tool})

    calls = [PlannedToolCall(tool_name="financial_rag", purpose=f"Call {i}", parameters={"step": i}) for i in range(5)]
    plan = ResearchPlan(query="Loop test", objective="Loop test", planned_tools=calls)

    with patch.object(agent.planner, "create_plan", return_value=plan):
        res = agent.run("Loop test")
        assert res.iterations_used == 3
        assert len(res.observations) == 3


# 16. UNSUPPORTED QUESTIONS TEST
def test_16_unsupported_questions():
    """Verify out-of-scope or ambiguous questions are handled safely."""
    planner = ResearchPlanner()
    plan = planner.create_plan("What is the recipe for chocolate chip cookies?")

    assert isinstance(plan, ResearchPlan)
    assert len(plan.planned_tools) == 0 or plan.planned_tools[0].tool_name == "financial_rag"
