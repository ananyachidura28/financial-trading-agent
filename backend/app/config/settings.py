from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Root directory of the repository
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent

PLACEHOLDER_GEMINI_KEY = "your_gemini_api_key_here"
PLACEHOLDER_SUPABASE_URL = "https://your-supabase-project-id.supabase.co"
PLACEHOLDER_SUPABASE_KEY = "your_supabase_anon_or_service_key_here"
PLACEHOLDER_FINNHUB_KEY = "your_finnhub_api_key_here"


class Settings(BaseSettings):
    """Application settings loaded dynamically from environment variables or .env file."""

    # Application settings
    PROJECT_NAME: str = "Financial Assistant API"
    VERSION: str = "0.1.0"

    # API Keys & Credentials (loaded safely from environment or .env file)
    GEMINI_API_KEY: str = ""
    SUPABASE_URL: str = ""
    SUPABASE_KEY: str = ""
    FINNHUB_API_KEY: str = ""
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    LLM_MODEL: str = "gemini-3.6-flash"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def is_gemini_configured(self) -> bool:
        """Check if Gemini API key is provided and is not a default placeholder."""
        key = self.GEMINI_API_KEY.strip()
        return bool(key) and key != PLACEHOLDER_GEMINI_KEY

    def is_supabase_configured(self) -> bool:
        """Check if Supabase URL and Key are provided and are not placeholders."""
        url = self.SUPABASE_URL.strip()
        key = self.SUPABASE_KEY.strip()
        return (
            bool(url)
            and bool(key)
            and url != PLACEHOLDER_SUPABASE_URL
            and key != PLACEHOLDER_SUPABASE_KEY
        )

    def is_finnhub_configured(self) -> bool:
        """Check if Finnhub API key is provided and is not a default placeholder."""
        key = self.FINNHUB_API_KEY.strip()
        return bool(key) and key != PLACEHOLDER_FINNHUB_KEY

    def get_masked_status(self) -> dict:
        """Returns configuration status without leaking secret values."""
        def mask(val: str, placeholder: str) -> str:
            cleaned = val.strip()
            if not cleaned:
                return "MISSING (empty)"
            if cleaned == placeholder:
                return "MISSING (placeholder default)"
            return f"CONFIGURED (length={len(cleaned)})"

        return {
            "GEMINI_API_KEY": mask(self.GEMINI_API_KEY, PLACEHOLDER_GEMINI_KEY),
            "SUPABASE_URL": mask(self.SUPABASE_URL, PLACEHOLDER_SUPABASE_URL),
            "SUPABASE_KEY": mask(self.SUPABASE_KEY, PLACEHOLDER_SUPABASE_KEY),
            "FINNHUB_API_KEY": mask(self.FINNHUB_API_KEY, PLACEHOLDER_FINNHUB_KEY),
            "gemini_ready": self.is_gemini_configured(),
            "supabase_ready": self.is_supabase_configured(),
            "finnhub_ready": self.is_finnhub_configured(),
        }


settings = Settings()
