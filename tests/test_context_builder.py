import sys
from pathlib import Path

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.context_builder import (
    select_optimal_context_chunks,
    build_optimized_context_payload,
)


def test_context_builder_too_many_chunks():
    """Verify context builder trims candidate list down to max_context_chunks boundary."""
    raw_chunks = [
        {
            "chunk_id": f"chunk_{i}",
            "document_id": "NVIDIA_10K",
            "company": "NVIDIA",
            "document_type": "10-K",
            "page_number": i,
            "content": f"Content paragraph for chunk number {i}",
            "similarity_score": round(0.90 - (i * 0.05), 4),
            "source": "nvidia.pdf",
        }
        for i in range(1, 10)
    ]

    selected = select_optimal_context_chunks(raw_chunks, max_context_chunks=3)
    assert len(selected) == 3
    assert selected[0]["chunk_id"] == "chunk_1"
    assert selected[1]["chunk_id"] == "chunk_2"
    assert selected[2]["chunk_id"] == "chunk_3"


def test_context_builder_duplicate_chunks():
    """Verify context builder filters out duplicate chunks while retaining the highest similarity score."""
    duplicate_chunks = [
        {
            "chunk_id": "chunk_dup_1",
            "document_id": "AAPL_10K",
            "company": "Apple",
            "document_type": "10-K",
            "page_number": 14,
            "content": "Apple total net sales for FY2023 was $383,285 million.",
            "similarity_score": 0.7500,
            "source": "aapl.pdf",
        },
        {
            "chunk_id": "chunk_dup_1",  # Same chunk ID with higher score
            "document_id": "AAPL_10K",
            "company": "Apple",
            "document_type": "10-K",
            "page_number": 14,
            "content": "Apple total net sales for FY2023 was $383,285 million.",
            "similarity_score": 0.8800,
            "source": "aapl.pdf",
        },
        {
            "chunk_id": "chunk_unique_2",
            "document_id": "AAPL_10K",
            "company": "Apple",
            "document_type": "10-K",
            "page_number": 15,
            "content": "Services revenue reached $85,200 million.",
            "similarity_score": 0.8200,
            "source": "aapl.pdf",
        },
    ]

    selected = select_optimal_context_chunks(duplicate_chunks, max_context_chunks=5)
    assert len(selected) == 2
    # The duplicate should be merged keeping highest score 0.8800
    chunk_dup = [c for c in selected if c["chunk_id"] == "chunk_dup_1"][0]
    assert chunk_dup["similarity_score"] == 0.8800


def test_context_builder_insufficient_context():
    """Verify context builder returns empty list when all candidate chunks are below min_relevance_threshold."""
    low_quality_chunks = [
        {
            "chunk_id": "c1",
            "document_id": "Doc1",
            "company": "Unknown",
            "document_type": "Report",
            "page_number": 1,
            "content": "Irrelevant noise content.",
            "similarity_score": 0.12,  # Below threshold 0.25
            "source": "doc1.pdf",
        },
        {
            "chunk_id": "c2",
            "document_id": "Doc2",
            "company": "Unknown",
            "document_type": "Report",
            "page_number": 2,
            "content": "Another irrelevant paragraph.",
            "similarity_score": 0.19,  # Below threshold 0.25
            "source": "doc2.pdf",
        },
    ]

    selected = select_optimal_context_chunks(low_quality_chunks, min_relevance_threshold=0.25)
    assert len(selected) == 0

    payload = build_optimized_context_payload(low_quality_chunks, min_relevance_threshold=0.25)
    assert payload["selected_count"] == 0
    assert payload["is_sufficient"] is False
    assert payload["selected_chunks"] == []


def test_context_builder_multi_chunk_answers():
    """Verify context builder preserves multiple distinct chunks for complex multi-chunk queries."""
    multi_chunks = [
        {
            "chunk_id": "nvda_p1",
            "document_id": "NVIDIA_10K",
            "company": "NVIDIA",
            "document_type": "10-K",
            "page_number": 1,
            "content": "NVIDIA FY25 revenue reached $130,497 million.",
            "similarity_score": 0.8500,
            "source": "nvda.pdf",
        },
        {
            "chunk_id": "aapl_p5",
            "document_id": "AAPL_10K",
            "company": "Apple",
            "document_type": "10-K",
            "page_number": 5,
            "content": "Apple FY23 net sales reached $383,285 million.",
            "similarity_score": 0.8200,
            "source": "aapl.pdf",
        },
    ]

    selected = select_optimal_context_chunks(multi_chunks, max_context_chunks=5)
    assert len(selected) == 2

    payload = build_optimized_context_payload(multi_chunks, max_context_chunks=5)
    assert payload["selected_count"] == 2
    assert payload["is_sufficient"] is True
    assert "NVIDIA_10K" in payload["formatted_context"]
    assert "AAPL_10K" in payload["formatted_context"]


def test_context_builder_source_metadata_preservation():
    """Verify context builder preserves 100% of required source metadata fields."""
    sample_chunk = {
        "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
        "document_id": "NVIDIA-2025-Annual-Report",
        "company": "NVIDIA",
        "document_type": "ANNUAL_REPORT",
        "page_number": 144,
        "content": "Compute & Networking revenue grew 132%.",
        "similarity_score": 0.8920,
        "source": "NVIDIA-2025-Annual-Report.pdf",
    }

    selected = select_optimal_context_chunks([sample_chunk])
    assert len(selected) == 1
    c = selected[0]

    assert c["document_id"] == "NVIDIA-2025-Annual-Report"
    assert c["company"] == "NVIDIA"
    assert c["document_type"] == "ANNUAL_REPORT"
    assert c["page_number"] == 144
    assert c["chunk_id"] == "NVIDIA-2025-Annual-Report_p144_c736"
    assert c["content"] == "Compute & Networking revenue grew 132%."
    assert c["similarity_score"] == 0.8920
    assert c["source"] == "NVIDIA-2025-Annual-Report.pdf"
