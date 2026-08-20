import sys
from pathlib import Path

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.pdf_loader import clean_text
from backend.app.rag.chunker import chunk_pages
from backend.app.rag.ingest import infer_metadata_from_filename


def test_clean_text():
    """Test text cleaning function removes extra whitespace and newlines."""
    raw = "  Apple   Inc.\n\nFinancial  Report\t 2023  "
    cleaned = clean_text(raw)
    assert cleaned == "Apple Inc. Financial Report 2023"


def test_chunker_basic():
    """Test chunker splits pages into chunks with metadata."""
    pages = [
        {"page_number": 1, "text": "A" * 2500},
        {"page_number": 2, "text": "B" * 1500},
    ]
    chunks = chunk_pages(
        pages=pages,
        document_id="TEST_DOC",
        company="TEST_CO",
        document_type="10-K",
        source="test.pdf",
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert len(chunks) > 0
    for chunk in chunks:
        assert "chunk_id" in chunk
        assert chunk["document_id"] == "TEST_DOC"
        assert chunk["company"] == "TEST_CO"
        assert chunk["document_type"] == "10-K"
        assert chunk["source"] == "test.pdf"
        assert chunk["page_number"] in [1, 2]
        assert len(chunk["content"]) <= 1000


def test_infer_metadata_from_filename():
    """Test filename metadata extraction helper."""
    meta = infer_metadata_from_filename("AAPL_10K_2023.pdf")
    assert meta["document_id"] == "AAPL_10K_2023"
    assert meta["company"] == "AAPL"
    assert meta["document_type"] == "10-K"

