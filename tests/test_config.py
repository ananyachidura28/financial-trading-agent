import sys
from pathlib import Path

# Add project root directory to sys.path to guarantee import resolution
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from google import genai
from supabase import create_client
from backend.app.config.settings import settings


def test_env_in_gitignore():
    """Verify .env is strictly included in .gitignore to prevent accidental commits."""
    gitignore_path = BASE_DIR / ".gitignore"
    assert gitignore_path.exists(), ".gitignore file must exist"

    content = gitignore_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in content.splitlines()]

    assert ".env" in lines, ".env must be explicitly listed in .gitignore"


def test_settings_masking():
    """Verify that get_masked_status() masks keys and does not leak raw secret values."""
    status = settings.get_masked_status()

    assert "GEMINI_API_KEY" in status
    assert "SUPABASE_URL" in status
    assert "SUPABASE_KEY" in status

    # Ensure raw secret values are never present in masked status output
    if settings.GEMINI_API_KEY:
        assert settings.GEMINI_API_KEY not in status["GEMINI_API_KEY"]
    if settings.SUPABASE_KEY:
        assert settings.SUPABASE_KEY not in status["SUPABASE_KEY"]


def test_gemini_client_initialization():
    """Test Gemini client initialization without exposing the API key."""
    if not settings.is_gemini_configured():
        # Configuration is missing or placeholder; verify state is caught safely
        status = settings.get_masked_status()
        assert status["gemini_ready"] is False
        return

    try:
        # Initialize Google GenAI client safely using configured key
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        assert client is not None
    except Exception as e:
        # Catch any connection/auth errors without logging raw key
        error_msg = str(e)
        assert settings.GEMINI_API_KEY not in error_msg, "Error message leaked raw GEMINI_API_KEY"


def test_supabase_client_initialization():
    """Test Supabase client initialization without exposing credentials."""
    if not settings.is_supabase_configured():
        # Configuration is missing or placeholder; verify state is caught safely
        status = settings.get_masked_status()
        assert status["supabase_ready"] is False
        return

    try:
        client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
        assert client is not None
    except Exception as e:
        error_msg = str(e)
        assert settings.SUPABASE_KEY not in error_msg, "Error message leaked raw SUPABASE_KEY"
