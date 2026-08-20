import sys
from pathlib import Path

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.query_analyzer import analyze_query
from backend.app.rag.router import route_question


def test_query_analyzer_nvidia_revenue():
    """Verify query analyzer extracts company, fiscal year, and financial metric correctly."""
    analysis = analyze_query("What was NVIDIA's FY2024 revenue?")

    assert analysis["company"] == "NVIDIA"
    assert analysis["fiscal_year"] == "FY2024"
    assert analysis["financial_metric"] == "revenue"
    assert "revenue" in analysis["important_keywords"]
    assert "nvidia" in analysis["important_keywords"]


def test_query_analyzer_nvidia_risks():
    """Verify query analyzer identifies company and risk topic correctly."""
    analysis = analyze_query("What risks does NVIDIA mention?")

    assert analysis["company"] == "NVIDIA"
    assert analysis["topic"] == "risk_factors"
    assert "risks" in analysis["important_keywords"]


def test_query_analyzer_apple_10k_net_sales():
    """Verify query analyzer extracts Apple, net sales (revenue), fiscal 2023, and 10-K filing type."""
    analysis = analyze_query("What was Apple's total net sales for fiscal year 2023 according to its 10-K filing?")

    assert analysis["company"] == "Apple"
    assert analysis["financial_metric"] == "revenue"
    assert analysis["fiscal_year"] == "FY2023"
    assert analysis["document_type"] == "10-K"


def test_query_analyzer_rnd_expense():
    """Verify query analyzer extracts R&D expense metric and FY2025."""
    analysis = analyze_query("How much was NVIDIA's research and development (R&D) expense in fiscal year 2025?")

    assert analysis["company"] == "NVIDIA"
    assert analysis["financial_metric"] == "rnd_expense"
    assert analysis["fiscal_year"] == "FY2025"


def test_query_analyzer_segment_breakdown():
    """Verify query analyzer extracts segment breakdown topic."""
    analysis = analyze_query("What segment information and regional net sales breakdown are disclosed in Apple's 10-K filings?")

    assert analysis["company"] == "Apple"
    assert analysis["topic"] == "segment_breakdown"
    assert analysis["document_type"] == "10-K"


def test_router_integration_includes_query_analysis():
    """Verify route_question includes query_analysis payload without breaking router contract."""
    res = route_question("What was NVIDIA's FY2025 revenue?")

    assert "query_analysis" in res
    assert res["query_analysis"]["company"] == "NVIDIA"
    assert res["query_analysis"]["financial_metric"] == "revenue"
    assert res["query_analysis"]["fiscal_year"] == "FY2025"
    assert res["category"] == "DOCUMENT_RAG"
