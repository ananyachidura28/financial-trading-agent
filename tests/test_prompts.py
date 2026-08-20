import sys
from pathlib import Path

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.prompts import (
    FINANCIAL_RAG_SYSTEM_PROMPT,
    format_source_metadata,
    build_financial_rag_prompt,
)


def test_system_prompt_compliance_directives():
    """Verify system prompt contains all 10 required compliance rules and section headers."""
    assert "CONTEXT-ONLY GROUNDING" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "NO HALLUCINATIONS" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "INSUFFICIENT CONTEXT" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "CATEGORIZE INFORMATION CLEARLY" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "NO INVESTMENT ADVICE" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "NO TRADING SIGNALS" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "### Answer" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "### Evidence" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "### Sources" in FINANCIAL_RAG_SYSTEM_PROMPT
    assert "### Limitations" in FINANCIAL_RAG_SYSTEM_PROMPT


def test_build_financial_rag_prompt_generic():
    """Verify prompt builder formats user question, metadata, and context cleanly without company hard-coding."""
    user_q = "What were Apple's net sales in fiscal 2023?"
    retrieved_ctx = "Total net sales were $383,285 million in fiscal 2023."
    metadata = [
        {
            "document_id": "AAPL_10K_2023",
            "source": "AAPL_10K_2023.pdf",
            "company": "AAPL",
            "document_type": "10-K",
            "page_number": 2,
            "chunk_id": "AAPL_10K_2023_p2_c1",
        }
    ]

    prompt_data = build_financial_rag_prompt(user_q, retrieved_ctx, metadata)

    assert "system_instruction" in prompt_data
    assert "user_prompt" in prompt_data

    user_p = prompt_data["user_prompt"]
    assert "What were Apple's net sales in fiscal 2023?" in user_p
    assert "Total net sales were $383,285 million in fiscal 2023." in user_p
    assert "AAPL_10K_2023.pdf" in user_p
    assert "Page: 2" in user_p
    assert "=== RETRIEVED DOCUMENT CONTEXT ===" in user_p
    assert "=== END RETRIEVED CONTEXT ===" in user_p


def test_format_source_metadata():
    """Verify metadata list formatting produces clean numbered lines."""
    metadata = [
        {
            "document_id": "NVDA_2025",
            "source": "nvda.pdf",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 18,
            "chunk_id": "NVDA_p18_c58",
        }
    ]
    formatted = format_source_metadata(metadata)
    assert "[1] Document ID: NVDA_2025" in formatted
    assert "Source File: nvda.pdf" in formatted
    assert "Company: NVIDIA" in formatted
