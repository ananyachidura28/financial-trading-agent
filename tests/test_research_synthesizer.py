import sys
from pathlib import Path
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.planner import ResearchPlan, PlannedToolCall
from backend.app.agent.synthesizer import ResearchAnswerSynthesizer
from backend.app.tools.base import ToolResult


def test_synthesizer_seven_sections_structure():
    """Verify ResearchAnswerSynthesizer includes all 7 recommended research report sections."""
    plan = ResearchPlan(
        query="Tell me about Apple",
        objective="Analyze Apple financials and market status.",
        planned_tools=[PlannedToolCall(tool_name="financial_rag", purpose="RAG", parameters={"query": "Apple"})],
    )
    obs = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Apple Services net sales increased in FY23."},
        sources=[{"document_id": "AAPL_10K.pdf", "page_number": 10}],
    )

    synthesizer = ResearchAnswerSynthesizer()
    report = synthesizer.synthesize("Tell me about Apple", plan, [obs])

    assert "### Executive Summary" in report
    assert "### Financial Information" in report
    assert "### Market Information" in report
    assert "### Recent News" in report
    assert "### Key Observations" in report
    assert "### Limitations & Uncertainty" in report
    assert "### Sources" in report


def test_synthesizer_unavailable_info_notes():
    """Verify synthesizer explicitly notes when specific information sources are unavailable."""
    plan = ResearchPlan(
        query="What is Apple stock price?",
        objective="Fetch quote",
        planned_tools=[PlannedToolCall(tool_name="market_data", purpose="Fetch quote", parameters={"symbol": "AAPL"})],
    )
    obs = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "AAPL", "company_name": "Apple Inc.", "price": 224.23},
        sources=[{"source_type": "market_data_api", "symbol": "AAPL"}],
    )

    synthesizer = ResearchAnswerSynthesizer()
    report = synthesizer.synthesize("What is Apple stock price?", plan, [obs])

    assert "Information unavailable: No grounded financial filings were retrieved" in report
    assert "Information unavailable: No breaking news articles were retrieved" in report
    assert "Apple Inc. (AAPL)" in report


def test_synthesizer_citation_preservation():
    """Verify source citations (document page numbers, tickers, news links) are preserved in Section 7."""
    plan = ResearchPlan(query="NVDA summary", objective="NVDA research", planned_tools=[])
    obs1 = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "NVDA FY25 revenue $130.5B"},
        sources=[{"document_id": "NVIDIA_10K.pdf", "page_number": 45}],
    )
    obs2 = ToolResult(
        tool_name="news",
        success=True,
        data={"company": "NVIDIA", "articles": [{"title": "Blackwell Surge", "publisher": "WSJ", "url": "https://example.com/art"}]},
        sources=[{"source_type": "news", "publisher": "WSJ", "title": "Blackwell Surge"}],
    )

    synthesizer = ResearchAnswerSynthesizer()
    report = synthesizer.synthesize("NVDA summary", plan, [obs1, obs2])

    assert "Doc: NVIDIA_10K.pdf (Page 45)" in report
    assert "News: WSJ - Blackwell Surge" in report


def test_synthesizer_financial_disclaimer_compliance():
    """Verify mandatory non-advisory financial disclaimer is present in Section 6."""
    plan = ResearchPlan(query="Should I buy MSFT?", objective="MSFT advice request", planned_tools=[])
    obs = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "MSFT", "price": 415.00},
        sources=[],
    )

    synthesizer = ResearchAnswerSynthesizer()
    report = synthesizer.synthesize("Should I buy MSFT?", plan, [obs])

    assert "does not constitute personalized buy/sell investment advice" in report
    assert "guaranteed investment outcomes" in report


def test_synthesizer_unconfigured_llm_fallback():
    """Verify synthesizer falls back to structured template when LLM is unconfigured."""
    plan = ResearchPlan(query="Test query", objective="Test objective", planned_tools=[])
    
    synthesizer = ResearchAnswerSynthesizer()
    report = synthesizer.synthesize("Test query", plan, [])

    assert "No research evidence collected." in report
    assert "### Limitations & Uncertainty" in report
