import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.qa_chain import generate_rag_answer, extract_deduplicated_sources, answer_financial_question


def test_extract_deduplicated_sources_metadata_fields():
    """Verify extract_deduplicated_sources includes company, document_id, document_type, page_number, chunk_id."""
    sample_chunks = [
        {
            "document_id": "NVIDIA-2025-Annual-Report",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 144,
            "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "similarity_score": 0.852,
            "content": "Sample content text.",
        },
        {
            "document_id": "AAPL-10K-2023",
            "company": "AAPL",
            "document_type": "10-K",
            "page_number": 32,
            "chunk_id": "AAPL-10K-2023_p32_c102",
            "source": "AAPL_10K_2023.pdf",
            "similarity_score": 0.791,
            "content": "Apple sample content text.",
        },
    ]

    sources = extract_deduplicated_sources(sample_chunks)
    assert len(sources) == 2

    for src in sources:
        assert "company" in src and src["company"] in ["NVIDIA", "AAPL"]
        assert "document_id" in src and src["document_id"] in ["NVIDIA-2025-Annual-Report", "AAPL-10K-2023"]
        assert "document_type" in src and src["document_type"] in ["ANNUAL_REPORT", "10-K"]
        assert "page_number" in src and src["page_number"] in [144, 32]
        assert "chunk_id" in src and src["chunk_id"] in ["NVIDIA-2025-Annual-Report_p144_c736", "AAPL-10K-2023_p32_c102"]


def test_citations_correspond_to_retrieved_chunks():
    """Verify all returned sources correspond strictly to actual retrieved chunks without fabrication."""
    retrieved_chunks = [
        {
            "document_id": "NVIDIA-2025-Annual-Report",
            "company": "NVIDIA",
            "document_type": "ANNUAL_REPORT",
            "page_number": 144,
            "chunk_id": "NVIDIA-2025-Annual-Report_p144_c736",
            "source": "NVIDIA-2025-Annual-Report.pdf",
            "similarity_score": 0.852,
            "content": "NVIDIA Revenue for fiscal year 2025 was $130,497 million.",
        }
    ]

    mock_llm_response = MagicMock()
    mock_llm_response.text = (
        "### Answer\n"
        "NVIDIA's total revenue for fiscal year 2025 was $130,497 million.\n\n"
        "### Evidence\n"
        "* Reported revenue: $130,497 million.\n\n"
        "### Sources\n"
        "* Document ID: NVIDIA-2025-Annual-Report | Page 144 | Chunk ID: NVIDIA-2025-Annual-Report_p144_c736\n\n"
        "### Limitations\n"
        "* None."
    )

    with patch("google.genai.Client") as mock_genai_client:
        mock_instance = MagicMock()
        mock_instance.models.generate_content.return_value = mock_llm_response
        mock_genai_client.return_value = mock_instance

        res = generate_rag_answer(
            user_question="What was NVIDIA's revenue?",
            retrieved_chunks=retrieved_chunks,
        )

        # 1. Sources list must match retrieved chunks
        assert len(res["sources"]) == 1
        src = res["sources"][0]

        # 2. Verify all 5 required metadata fields match chunk
        assert src["company"] == retrieved_chunks[0]["company"]
        assert src["document_id"] == retrieved_chunks[0]["document_id"]
        assert src["document_type"] == retrieved_chunks[0]["document_type"]
        assert src["page_number"] == retrieved_chunks[0]["page_number"]
        assert src["chunk_id"] == retrieved_chunks[0]["chunk_id"]


def test_live_source_attribution_matches_chunks():
    """Live test: Verify actual RAG output sources correspond to retrieved chunk metadata."""
    if settings.is_gemini_configured() and settings.is_supabase_configured():
        try:
            res = answer_financial_question(
                query="What was NVIDIA's revenue according to the annual report?",
                top_k=5,
                company_filter="NVIDIA",
            )

            chunk_lookup = {
                (c["document_id"], c["page_number"]): c for c in res["retrieved_chunks"]
            }

            for source in res["sources"]:
                key = (source["document_id"], source["page_number"])
                assert key in chunk_lookup, f"Source {key} not found in retrieved_chunks!"
                chunk = chunk_lookup[key]

                assert source["company"] == chunk["company"]
                assert source["document_type"] == chunk["document_type"]
                assert source["page_number"] == chunk["page_number"]
                assert "chunk_id" in source
        except RuntimeError as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                pass
            else:
                raise e
