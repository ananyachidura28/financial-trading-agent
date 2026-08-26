import re
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings

logger = logging.getLogger("financial_rag.errors")

# Custom RAG Exception Hierarchy

class FinancialRAGError(Exception):
    """Base exception class for Financial RAG application."""
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(FinancialRAGError):
    """Raised when environment variables or API keys are missing/invalid."""
    pass


class EmbeddingError(FinancialRAGError):
    """Raised when vector embedding generation fails."""
    pass


class RetrievalError(FinancialRAGError):
    """Raised when Supabase vector search or database queries fail."""
    pass


class LLMGenerationError(FinancialRAGError):
    """Raised when Gemini LLM generation fails or hits rate limits."""
    pass


# Secret Sanitization and Log Scrubbing

SECRET_PATTERNS = [
    r"AIzaSy[A-Za-z0-9_\-]{33}",  # Gemini / Google API Key pattern
    r"eyJh[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}",  # JWT Supabase Key pattern
    r"sbp_[a-f0-9]{40}",  # Supabase Service role key pattern
]


def sanitize_log_message(message: str) -> str:
    """
    Scrub sensitive credentials, secrets, and API keys from log messages.
    """
    if not message:
        return ""

    sanitized = str(message)

    # Redact actual loaded keys from settings if present
    if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.strip():
        sanitized = sanitized.replace(settings.GEMINI_API_KEY.strip(), "[REDACTED_GEMINI_KEY]")

    if settings.SUPABASE_KEY and settings.SUPABASE_KEY.strip():
        sanitized = sanitized.replace(settings.SUPABASE_KEY.strip(), "[REDACTED_SUPABASE_KEY]")

    if settings.FINNHUB_API_KEY and settings.FINNHUB_API_KEY.strip():
        sanitized = sanitized.replace(settings.FINNHUB_API_KEY.strip(), "[REDACTED_FINNHUB_KEY]")

    # Redact regex matched secrets
    for pattern in SECRET_PATTERNS:
        sanitized = re.sub(pattern, "[REDACTED_SECRET]", sanitized)

    return sanitized


def log_sanitized_error(logger_instance: logging.Logger, error: Exception, context: str = ""):
    """Log error message safely without exposing credentials."""
    safe_msg = sanitize_log_message(str(error))
    prefix = f"[{context}] " if context else ""
    logger_instance.error(f"{prefix}{safe_msg}")


# User-Facing Error Message Formatter

def format_user_error_message(err: Exception) -> str:
    """
    Format user-facing error message without exposing database schemas, secret keys, or stack traces.
    """
    err_str = str(err)

    if isinstance(err, ConfigurationError) or "configured in .env" in err_str:
        return (
            "### Service Configuration Required\n\n"
            "The financial research service is missing valid API credentials. "
            "Please check environment variables in `.env`."
        )

    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
        return (
            "### Service Busy (Rate Limit Exceeded)\n\n"
            "The AI research service is currently experiencing high demand. "
            "Please wait a few seconds and try your request again."
        )

    if isinstance(err, RetrievalError) or "Supabase" in err_str:
        return (
            "### Document Retrieval Unavailable\n\n"
            "Unable to query the document vector index. "
            "Please verify database connection status and try again."
        )

    if isinstance(err, EmbeddingError):
        return (
            "### Query Embedding Failed\n\n"
            "Unable to generate vector representation for the query. "
            "Please try rephrasing your search question."
        )

    # General Safe Fallback Error
    return (
        "### Temporary Service Error\n\n"
        "An unexpected error occurred while processing your request. "
        "The system administrator has been notified. Please try again later."
    )
