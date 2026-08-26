import sys
from pathlib import Path
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.citation_verifier import (
    CitationRecord,
    CitationAuditReport,
    CitationVerifier,
)
from backend.app.tools.base import ToolResult


def test_valid_citations_audit():
    """Verify CitationVerifier approves valid RAG, market data, and news citations."""
    obs_rag = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Revenue FY25 $130.5B"},
        sources=[{"document_id": "NVIDIA_10K_2025.pdf", "page_number": 45}],
    )
    obs_mkt = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "NVDA", "price": 128.50},
        sources=[{"source_type": "market_data_api", "symbol": "NVDA"}],
    )
    obs_news = ToolResult(
        tool_name="news",
        success=True,
        data={"company": "NVIDIA", "articles": [{"title": "Blackwell Surge", "publisher": "WSJ", "url": "https://wsj.com/blackwell"}]},
        sources=[{"source_type": "news_article", "publisher": "WSJ", "title": "Blackwell Surge"}],
    )

    verifier = CitationVerifier()
    draft = (
        "### Sources\n"
        "* Doc: NVIDIA_10K_2025.pdf (Page 45)\n"
        "* Market Feed: Finnhub (NVDA)\n"
        "* News: WSJ - Blackwell Surge ([Link](https://wsj.com/blackwell))"
    )

    report = verifier.audit_answer(draft, [obs_rag, obs_mkt, obs_news], [])

    assert isinstance(report, CitationAuditReport)
    assert report.total_citations == 3
    assert report.valid_citations_count == 3
    assert report.invalid_citations_count == 0
    assert "Doc: NVIDIA_10K_2025.pdf (Page 45)" in report.cleaned_answer
    assert "Market Feed: Finnhub (NVDA)" in report.cleaned_answer


def test_invented_page_number_removal():
    """Verify CitationVerifier flags invented PDF page numbers."""
    obs_rag = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Revenue FY25 $130.5B"},
        sources=[{"document_id": "NVIDIA_10K_2025.pdf", "page_number": 45}],
    )

    verifier = CitationVerifier()
    draft = (
        "### Sources\n"
        "* Doc: NVIDIA_10K_2025.pdf (Page 999)"  # Invented page number 999
    )

    report = verifier.audit_answer(draft, [obs_rag], [])

    assert report.invalid_citations_count == 1
    assert report.audited_citations[0].is_valid is False
    assert "* None" in report.cleaned_answer
    assert "Page number '999' was not present" in report.audited_citations[0].reason


def test_invented_url_removal():
    """Verify CitationVerifier flags invented web URLs."""
    obs_news = ToolResult(
        tool_name="news",
        success=True,
        data={"company": "NVIDIA", "articles": [{"title": "Blackwell Surge", "publisher": "WSJ", "url": "https://wsj.com/blackwell"}]},
        sources=[],
    )

    verifier = CitationVerifier()
    draft = (
        "### Sources\n"
        "* News: WSJ - Blackwell Surge ([Link](https://fake-scam-url.com/fake))"  # Invented URL
    )

    report = verifier.audit_answer(draft, [obs_news], [])

    assert report.invalid_citations_count == 1
    assert "News article URL 'https://fake-scam-url.com/fake' was not returned" in report.audited_citations[0].reason


def test_invented_source_name_removal():
    """Verify CitationVerifier flags unretrieved document names or tickers."""
    obs_mkt = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "AAPL", "price": 224.23},
        sources=[],
    )

    verifier = CitationVerifier()
    draft = (
        "### Sources\n"
        "* Market Feed: Finnhub (TSLA)"  # TSLA was not retrieved
    )

    report = verifier.audit_answer(draft, [obs_mkt], [])

    assert report.invalid_citations_count == 1
    assert "Ticker symbol 'TSLA' was not retrieved" in report.audited_citations[0].reason


def test_citation_formatting_preservation():
    """Verify valid Markdown list citation formatting is preserved intact."""
    obs_rag = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={"answer": "Apple net sales"},
        sources=[{"document_id": "AAPL_10K.pdf", "page_number": 12}],
    )

    verifier = CitationVerifier()
    draft = (
        "### Sources\n"
        "* Doc: AAPL_10K.pdf (Page 12)\n"
    )

    report = verifier.audit_answer(draft, [obs_rag], [])

    assert "* Doc: AAPL_10K.pdf (Page 12)" in report.cleaned_answer
