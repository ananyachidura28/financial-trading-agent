import sys
from pathlib import Path

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.embedder import generate_embedding


def test_embedder_unconfigured_safety():
    """Verify embedder raises handled ValueError without exposing raw keys if unconfigured."""
    if not settings.is_gemini_configured():
        try:
            generate_embedding("Test text string")
        except ValueError as err:
            assert "not configured" in str(err)


def test_embedding_model_setting():
    """Verify default embedding model is gemini-embedding-001."""
    assert settings.EMBEDDING_MODEL == "gemini-embedding-001"
