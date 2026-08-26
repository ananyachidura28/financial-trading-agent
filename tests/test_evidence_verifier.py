import sys
from pathlib import Path
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.evidence import EvidenceRecord
from backend.app.agent.verifier import (
    ClaimVerification,
    VerificationReport,
    EvidenceVerifier,
)


def test_fully_supported_answer():
    """Verify EvidenceVerifier returns 1.0 support score for fully supported answer."""
    ev = EvidenceRecord(
        evidence_id="ev_1",
        tool_name="financial_rag",
        source_type="sec_filing",
        source="NVIDIA_2025_AR.pdf",
        content="Revenue for fiscal year 2025 reached $130.5 billion.",
        page_number=45,
    )

    verifier = EvidenceVerifier()
    draft = "NVIDIA reported revenue of $130.5 billion in FY25."

    report = verifier.verify_answer("What was revenue?", draft, [ev])

    assert isinstance(report, VerificationReport)
    assert report.is_fully_supported is True
    assert report.support_score == 1.0
    assert len(report.unsupported_claims) == 0
    assert "Unverified" not in report.verified_answer


def test_partially_supported_answer():
    """Verify EvidenceVerifier flags unsupported lines in partially supported answer."""
    ev = EvidenceRecord(
        evidence_id="ev_1",
        tool_name="market_data",
        source_type="market_feed",
        source="AAPL",
        content={"symbol": "AAPL", "price": 224.23},
    )

    verifier = EvidenceVerifier()
    draft = (
        "Apple Inc. stock price is $224.23.\n"
        "Apple net income reached $999.99 billion."  # Unsupported claim
    )

    report = verifier.verify_answer("What is Apple status?", draft, [ev])

    assert isinstance(report, VerificationReport)
    assert report.is_fully_supported is False
    assert 0.0 < report.support_score < 1.0
    assert len(report.unsupported_claims) == 1
    assert "999.99 billion" in report.unsupported_claims[0]
    assert "Note: Unverified against collected evidence" in report.verified_answer


def test_unsupported_claim():
    """Verify EvidenceVerifier identifies unbacked numerical claim."""
    ev = EvidenceRecord(
        evidence_id="ev_1",
        tool_name="news",
        source_type="news_article",
        source="WSJ",
        content={"title": "Microsoft Launches Copilot", "summary": "New AI release."},
    )

    verifier = EvidenceVerifier()
    draft = "Microsoft stock price hit $950.00 today."  # Unsupported stock price

    report = verifier.verify_answer("Microsoft news", draft, [ev])

    assert isinstance(report, VerificationReport)
    assert report.is_fully_supported is False
    assert report.support_score == 0.0
    assert len(report.unsupported_claims) == 1
    assert "Unverified" in report.verified_answer


def test_missing_evidence():
    """Verify EvidenceVerifier handles empty evidence gracefully without fabricating support."""
    verifier = EvidenceVerifier()
    draft = "NVIDIA net sales reached $130.5 billion."

    report = verifier.verify_answer("NVIDIA sales", draft, [])

    assert isinstance(report, VerificationReport)
    assert report.is_fully_supported is False
    assert report.support_score == 0.0
    assert len(report.claims) == 1
    assert report.claims[0].is_supported is False
    assert "No evidence records collected" in report.claims[0].unsupported_reason
