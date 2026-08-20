import sys
import time
from pathlib import Path
from typing import List, Optional
from google import genai
from google.genai import types
from backend.app.config.settings import settings

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def generate_embedding(text: str, model: str = None) -> Optional[List[float]]:
    """
    Generate a 768-dimensional vector embedding for text using Google Gemini API.
    
    Requirements:
    - Uses GEMINI_API_KEY loaded from environment/settings.
    - Never hardcodes or leaks API keys in error messages or logs.
    - Uses configurable Gemini embedding model (default: gemini-embedding-001 with 768 output dimensions).
    """
    if not settings.is_gemini_configured():
        raise ValueError("Gemini API key is not configured in .env file.")

    if not model:
        model = settings.EMBEDDING_MODEL

    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    config = types.EmbedContentConfig(output_dimensionality=768)

    for attempt in range(3):
        try:
            response = client.models.embed_content(
                model=model,
                contents=text,
                config=config,
            )
            if response and response.embeddings and len(response.embeddings) > 0:
                return list(response.embeddings[0].values)
            return None
        except Exception as e:
            err_str = str(e)
            if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 2:
                time.sleep(5)  # Wait for free tier quota window reset
                continue
            error_msg = err_str
            if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY in error_msg:
                error_msg = error_msg.replace(settings.GEMINI_API_KEY, "[REDACTED]")
            raise RuntimeError(f"Gemini embedding request failed: {error_msg}") from None

    return None
