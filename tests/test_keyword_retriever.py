import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.keyword_retriever import (
    retrieve_keyword_chunks,
    calculate_text_relevance_score,
)


def test_calculate_text_relevance_score():
    """Verify relevance score calculation accurately reflects keyword match ratio."""
    content = "NVIDIA total revenue for fiscal year 2025 was $130,497 million."
    score = calculate_text_relevance_score(content, ["nvidia", "revenue", "2025"])
    assert score > 0.50

    no_match_score = calculate_text_relevance_score(content, ["apple", "iphone", "weather"])
    assert no_match_score <= 0.10


def test_retrieve_keyword_chunks_empty_query():
    """Verify empty query returns empty list immediately."""
    assert retrieve_keyword_chunks("") == []
    assert retrieve_keyword_chunks("   ") == []


def test_retrieve_keyword_chunks_mocked_schema_preservation():
    """Verify keyword retrieval preserves exact metadata schema matching vector retrieval."""
    mock_db_row = {
        "id": 101,
        "document_id": "NVIDIA-2025-Annual-Report",
        "company": "NVIDIA",
        "document_type": "ANNUAL_REPORT",
        "source": "NVIDIA-2025-Annual-Report.pdf",
        "page_number": 144,
        "content": "NVIDIA Revenue for fiscal year 2025 was $130,497 million.",
        "metadata": {"chunk_id": "NVIDIA-2025-Annual-Report_p144_c736"},
        "similarity": 0.8500,
    }

    mock_client = MagicMock()
    mock_rpc = MagicMock()
    mock_rpc.execute.return_value = MagicMock(data=[mock_db_row])
    mock_client.rpc.return_value = mock_rpc

    with patch("backend.app.rag.keyword_retriever.get_supabase_client", return_value=mock_client):
        chunks = retrieve_keyword_chunks("NVIDIA revenue 2025", top_k=1)

        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk["document_id"] == "NVIDIA-2025-Annual-Report"
        assert chunk["company"] == "NVIDIA"
        assert chunk["document_type"] == "ANNUAL_REPORT"
        assert chunk["page_number"] == 144
        assert chunk["chunk_id"] == "NVIDIA-2025-Annual-Report_p144_c736"
        assert chunk["source"] == "NVIDIA-2025-Annual-Report.pdf"
        assert "content" in chunk and bool(chunk["content"])
        assert "similarity_score" in chunk and isinstance(chunk["similarity_score"], float)


def test_retrieve_keyword_chunks_live_integration():
    """Live integration test: Keyword retrieval against real Supabase database."""
    if settings.is_supabase_configured():
        chunks = retrieve_keyword_chunks("NVIDIA revenue", top_k=3, company_filter="NVIDIA")
        assert len(chunks) > 0
        for c in chunks:
            assert c["company"] == "NVIDIA"
            assert "content" in c
            assert "similarity_score" in c
            assert c["similarity_score"] > 0.0
