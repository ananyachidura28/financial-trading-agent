import sys
from pathlib import Path
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.evidence import EvidenceRecord, EvidenceCollector
from backend.app.tools.base import ToolResult


def test_evidence_record_schema():
    """Verify EvidenceRecord schema structure and default values."""
    rec = EvidenceRecord(
        evidence_id="ev_001",
        tool_name="financial_rag",
        source_type="sec_filing",
        source="NVIDIA_2025_AR.pdf",
        content="Revenue reached $130.5 billion.",
        timestamp="2025-02-15T12:00:00Z",
        page_number=45,
        url="https://example.com/sec/nvidia-2025",
        similarity_score=0.88,
        company="NVIDIA",
    )

    assert rec.evidence_id == "ev_001"
    assert rec.tool_name == "financial_rag"
    assert rec.source_type == "sec_filing"
    assert rec.source == "NVIDIA_2025_AR.pdf"
    assert rec.page_number == 45
    assert rec.similarity_score == 0.88

    rec_dict = rec.model_dump()
    assert "evidence_id" in rec_dict
    assert "source_type" in rec_dict
    assert "content" in rec_dict


def test_rag_tool_result_conversion():
    """Verify converting Financial RAG tool result into EvidenceRecords."""
    obs = ToolResult(
        tool_name="financial_rag",
        success=True,
        data={
            "query": "What was NVIDIA FY25 revenue?",
            "answer": "NVIDIA FY25 revenue was $130.5B.",
            "evidence": [
                {
                    "chunk_id": "chunk_045",
                    "company": "NVIDIA",
                    "document_id": "NVIDIA_2025_Annual_Report.pdf",
                    "page_number": 45,
                    "similarity_score": 0.88,
                    "content_snippet": "Revenue for fiscal year 2025 reached $130.5 billion.",
                }
            ],
            "relevance_summary": {"retrieved_chunks_count": 1},
        },
        sources=[{"company": "NVIDIA", "document_id": "NVIDIA_2025_Annual_Report.pdf", "page_number": 45}],
    )

    collector = EvidenceCollector()
    records = collector.convert_tool_result(obs)

    assert len(records) == 1
    rec = records[0]
    assert rec.tool_name == "financial_rag"
    assert rec.source_type == "sec_filing"
    assert rec.source == "NVIDIA_2025_Annual_Report.pdf"
    assert rec.page_number == 45
    assert rec.similarity_score == 0.88
    assert rec.company == "NVIDIA"
    assert "130.5 billion" in rec.content


def test_market_data_tool_result_conversion():
    """Verify converting Market Data tool result into EvidenceRecords."""
    obs = ToolResult(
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
            "provider": "Finnhub Stock API",
        },
        sources=[{"source_type": "market_data_api", "provider": "Finnhub Stock API", "symbol": "AAPL"}],
    )

    collector = EvidenceCollector()
    records = collector.convert_tool_result(obs)

    assert len(records) == 1
    rec = records[0]
    assert rec.tool_name == "market_data"
    assert rec.source_type == "market_feed"
    assert rec.source == "AAPL"
    assert rec.company == "Apple Inc."
    assert rec.content["price"] == 224.23
    assert rec.page_number is None
    assert rec.url is None


def test_news_tool_result_conversion():
    """Verify converting News tool result into EvidenceRecords."""
    obs = ToolResult(
        tool_name="news",
        success=True,
        data={
            "company": "NVIDIA",
            "articles": [
                {
                    "title": "NVIDIA Blackwell Demand Surges",
                    "summary": "Data center AI chips demand reaches unprecedented levels.",
                    "publisher": "Financial Times",
                    "published_at": "2025-02-15T10:00:00Z",
                    "url": "https://example.com/news/nvidia-surges",
                }
            ],
        },
        sources=[{"source_type": "news_article", "title": "NVIDIA Blackwell Demand Surges", "publisher": "Financial Times"}],
    )

    collector = EvidenceCollector()
    records = collector.convert_tool_result(obs)

    assert len(records) == 1
    rec = records[0]
    assert rec.tool_name == "news"
    assert rec.source_type == "news_article"
    assert rec.source == "Financial Times"
    assert rec.url == "https://example.com/news/nvidia-surges"
    assert rec.timestamp == "2025-02-15T10:00:00Z"
    assert rec.content["title"] == "NVIDIA Blackwell Demand Surges"


def test_evidence_deduplication():
    """Verify EvidenceCollector deduplicates identical observations."""
    obs1 = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "NVDA", "price": 128.50, "company_name": "NVIDIA"},
        sources=[],
    )
    obs2 = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "NVDA", "price": 128.50, "company_name": "NVIDIA"},
        sources=[],
    )

    collector = EvidenceCollector()
    all_records = collector.collect_evidence([obs1, obs2])

    assert len(all_records) == 1


def test_no_fabricated_metadata():
    """Verify missing metadata fields remain None without fabrication."""
    obs = ToolResult(
        tool_name="market_data",
        success=True,
        data={"symbol": "MSFT", "price": 415.75},
        sources=[],
    )

    collector = EvidenceCollector()
    records = collector.convert_tool_result(obs)

    assert len(records) == 1
    rec = records[0]
    assert rec.page_number is None
    assert rec.url is None
    assert rec.similarity_score is None
