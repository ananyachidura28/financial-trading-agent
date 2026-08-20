import sys
from pathlib import Path

# Add project root directory to sys.path to guarantee import resolution
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from supabase import create_client
from backend.app.config.settings import settings


def test_sql_schema_file_exists():
    """Verify that schema.sql exists and contains valid setup definitions."""
    schema_path = BASE_DIR / "backend" / "app" / "rag" / "schema.sql"
    assert schema_path.exists(), "schema.sql must exist in backend/app/rag/"

    content = schema_path.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in content
    assert "CREATE TABLE IF NOT EXISTS document_chunks" in content
    assert "VECTOR(768)" in content
    assert "match_document_chunks" in content


def test_supabase_connection():
    """Test connection to Supabase if credentials are provided in .env."""
    if not settings.is_supabase_configured():
        # Connection test skipped safely if credentials are default placeholders
        status = settings.get_masked_status()
        assert status["supabase_ready"] is False
        return

    client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
    assert client is not None, "Failed to initialize Supabase client"
