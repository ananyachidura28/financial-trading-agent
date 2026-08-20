import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.config.settings import settings
from backend.app.rag.retriever import retrieve_relevant_chunks

client = TestClient(app)


def test_retriever_unconfigured_safety():
    """Verify retriever handles unconfigured environment state safely."""
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        try:
            retrieve_relevant_chunks("What are NVIDIA's major business risks?", top_k=5)
        except ValueError as err:
            assert "must be configured in .env" in str(err)


def test_empty_retrieval():
    """Verify empty query string returns empty list immediately."""
    res = retrieve_relevant_chunks("", top_k=5)
    assert res == []

    res_spaces = retrieve_relevant_chunks("   ", top_k=5)
    assert res_spaces == []


def test_search_endpoint_unconfigured():
    """Verify POST /api/v1/search returns 503 Service Unavailable when credentials are missing."""
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        response = client.post("/api/v1/search", json={"query": "What are NVIDIA's business risks?", "top_k": 5})
        assert response.status_code == 503
        assert "requires GEMINI_API_KEY and Supabase credentials" in response.json()["detail"]


def test_unit_relevant_retrieval_and_metadata_preservation():
    """Deterministic unit test verifying metadata preservation and deterministic ordering."""
    mock_rpc_response = MagicMock()
    mock_rpc_response.data = [
        {
            "id": 1,
            "document_id": "NVIDIA-2025-Annual-Report",
            "content": "NVIDIA revenue for fiscal year 2025 was $130,497 million.",
            "similarity": 0.852,
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 144,
            "metadata": {"chunk_id": "NVIDIA-2025-Annual-Report_p144_c736"},
        },
        {
            "id": 2,
            "document_id": "NVIDIA-2025-Annual-Report",
            "content": "Compute & Networking revenue increased 133%.",
            "similarity": 0.791,
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 145,
            "metadata": {"chunk_id": "NVIDIA-2025-Annual-Report_p145_c737"},
        },
    ]

    with patch("backend.app.rag.retriever.generate_embedding", return_value=[0.1] * 768):
        with patch("backend.app.rag.retriever.get_supabase_client") as mock_supabase:
            mock_client = MagicMock()
            mock_client.rpc.return_value.execute.return_value = mock_rpc_response
            mock_supabase.return_value = mock_client

            results = retrieve_relevant_chunks(
                query="What was NVIDIA's revenue?",
                top_k=5,
                company_filter="NVIDIA",
            )

            assert len(results) == 2
            # Verify Metadata Preservation
            for chunk in results:
                assert "document_id" in chunk
                assert "company" in chunk
                assert "document_type" in chunk
                assert "page_number" in chunk
                assert "chunk_id" in chunk
                assert "content" in chunk
                assert "similarity_score" in chunk
                assert "source" in chunk

            assert results[0]["chunk_id"] == "NVIDIA-2025-Annual-Report_p144_c736"
            assert results[0]["similarity_score"] == 0.852
            assert results[1]["similarity_score"] == 0.791


def test_unit_similarity_threshold_filtering():
    """Deterministic unit test verifying similarity_threshold filtering."""
    mock_rpc_response = MagicMock()
    mock_rpc_response.data = [
        {
            "id": 1,
            "document_id": "Doc1",
            "content": "High similarity chunk.",
            "similarity": 0.82,
            "company": "NVDA",
            "document_type": "10-K",
            "page_number": 1,
        },
        {
            "id": 2,
            "document_id": "Doc2",
            "content": "Low similarity chunk.",
            "similarity": 0.45,
            "company": "NVDA",
            "document_type": "10-K",
            "page_number": 2,
        },
    ]

    with patch("backend.app.rag.retriever.generate_embedding", return_value=[0.1] * 768):
        with patch("backend.app.rag.retriever.get_supabase_client") as mock_supabase:
            mock_client = MagicMock()
            mock_client.rpc.return_value.execute.return_value = mock_rpc_response
            mock_supabase.return_value = mock_client

            # With similarity_threshold = 0.7, low similarity chunk (0.45) is filtered out
            results = retrieve_relevant_chunks(
                query="Test query",
                top_k=5,
                similarity_threshold=0.7,
            )

            assert len(results) == 1
            assert results[0]["similarity_score"] == 0.82


def test_unit_irrelevant_retrieval_returns_empty():
    """Deterministic unit test verifying zero retrieved chunks returned cleanly."""
    mock_rpc_response = MagicMock()
    mock_rpc_response.data = []

    with patch("backend.app.rag.retriever.generate_embedding", return_value=[0.1] * 768):
        with patch("backend.app.rag.retriever.get_supabase_client") as mock_supabase:
            mock_client = MagicMock()
            mock_client.rpc.return_value.execute.return_value = mock_rpc_response
            mock_supabase.return_value = mock_client

            results = retrieve_relevant_chunks(
                query="Irrelevant non-existent term query",
                top_k=5,
                similarity_threshold=0.9,
            )

            assert results == []


def test_metadata_filtering_nvidia_and_doc_type():
    """Integration test: Metadata filtering with company='NVIDIA' and document_type='ANNUAL_REPORT'."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        try:
            results = retrieve_relevant_chunks(
                query="What was NVIDIA's revenue?",
                top_k=5,
                company_filter="NVIDIA",
                document_type_filter="ANNUAL_REPORT",
            )
            assert len(results) > 0
            for chunk in results:
                assert chunk["company"] == "NVIDIA"
                assert chunk["document_type"] == "ANNUAL_REPORT"
                assert "document_id" in chunk
                assert "page_number" in chunk
                assert "chunk_id" in chunk
                assert "content" in chunk
                assert "similarity_score" in chunk
        except RuntimeError as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                pass
            else:
                raise e


def test_metadata_filtering_aapl_10k():
    """Integration test: Metadata filtering for company='AAPL' and document_type='10-K'."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        try:
            results = retrieve_relevant_chunks(
                query="Apple net sales",
                top_k=5,
                company_filter="AAPL",
                document_type_filter="10-K",
            )
            assert len(results) > 0
            for chunk in results:
                assert chunk["company"] == "AAPL"
                assert chunk["document_type"] == "10-K"
        except RuntimeError as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                pass
            else:
                raise e
