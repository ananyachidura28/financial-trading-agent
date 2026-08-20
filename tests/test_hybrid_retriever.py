import sys
from pathlib import Path

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.hybrid_retriever import (
    combine_hybrid_results,
    retrieve_hybrid_chunks,
)


def test_combine_hybrid_results_empty():
    """Verify empty input lists return empty results."""
    assert combine_hybrid_results([], []) == []


def test_combine_hybrid_results_vector_only():
    """Verify hybrid search handles vector-only results cleanly."""
    vector_chunks = [
        {
            "chunk_id": "doc1_p1_c1",
            "document_id": "Doc1",
            "company": "NVIDIA",
            "document_type": "10-K",
            "page_number": 1,
            "content": "NVIDIA FY25 revenue was $130,497 million.",
            "similarity_score": 0.8500,
            "source": "doc1.pdf",
        }
    ]

    res = combine_hybrid_results(vector_chunks, [], vector_weight=0.7, keyword_weight=0.3)
    assert len(res) == 1
    assert res[0]["chunk_id"] == "doc1_p1_c1"
    assert res[0]["vector_score"] == 0.8500
    assert res[0]["keyword_score"] == 0.0


def test_combine_hybrid_results_keyword_only():
    """Verify hybrid search handles keyword-only results cleanly."""
    keyword_chunks = [
        {
            "chunk_id": "doc2_p5_c2",
            "document_id": "Doc2",
            "company": "Apple",
            "document_type": "10-K",
            "page_number": 5,
            "content": "Apple net sales for fiscal 2023 was $383,285 million.",
            "similarity_score": 0.7500,
            "source": "doc2.pdf",
        }
    ]

    res = combine_hybrid_results([], keyword_chunks, vector_weight=0.7, keyword_weight=0.3)
    assert len(res) == 1
    assert res[0]["chunk_id"] == "doc2_p5_c2"
    assert res[0]["vector_score"] == 0.0
    assert res[0]["keyword_score"] == 0.7500


def test_combine_hybrid_results_deduplication_and_weighting():
    """Verify hybrid search deduplicates identical chunks and combines weighted scores."""
    vector_chunks = [
        {
            "chunk_id": "doc1_p144_c1",
            "document_id": "NVIDIA-2025",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 144,
            "content": "NVIDIA Revenue for fiscal year 2025 was $130,497 million.",
            "similarity_score": 0.8000,
            "source": "nvda.pdf",
        }
    ]

    keyword_chunks = [
        {
            "chunk_id": "doc1_p144_c1",  # Same chunk in keyword results
            "document_id": "NVIDIA-2025",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 144,
            "content": "NVIDIA Revenue for fiscal year 2025 was $130,497 million.",
            "similarity_score": 0.6000,
            "source": "nvda.pdf",
        }
    ]

    res = combine_hybrid_results(
        vector_chunks=vector_chunks,
        keyword_chunks=keyword_chunks,
        vector_weight=0.7,
        keyword_weight=0.3,
        top_k=5,
    )

    # Should deduplicate into 1 result
    assert len(res) == 1
    chunk = res[0]
    assert chunk["chunk_id"] == "doc1_p144_c1"
    assert chunk["vector_score"] == 0.8000
    assert chunk["keyword_score"] == 0.6000
    # Expected weighted score: (0.7 * 0.8000) + (0.3 * 0.6000) = 0.56 + 0.18 = 0.7400
    assert chunk["similarity_score"] == 0.7400


def test_retrieve_hybrid_chunks_live_integration():
    """Live integration test: Hybrid retrieval against real Supabase database and Gemini API."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        chunks = retrieve_hybrid_chunks("NVIDIA revenue fiscal 2025", top_k=5, company_filter="NVIDIA")

        assert len(chunks) > 0
        for c in chunks:
            assert c["company"] == "NVIDIA"
            assert "similarity_score" in c
            assert "vector_score" in c
            assert "keyword_score" in c
            assert "content" in c
