import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from supabase import create_client, Client
from backend.app.config.settings import settings

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def get_supabase_client() -> Client:
    """Initialize and return Supabase client using settings."""
    if not settings.is_supabase_configured():
        raise ValueError("Supabase credentials (SUPABASE_URL, SUPABASE_KEY) are not configured in .env.")
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)


def is_chunk_already_stored(
    client: Client,
    document_id: str,
    page_number: int,
    content: str,
) -> bool:
    """
    Check if a chunk with matching document_id, page_number, and content is already stored in Supabase.
    Avoids unnecessary Gemini API embedding calls.
    """
    try:
        response = (
            client.table("document_chunks")
            .select("id")
            .eq("document_id", document_id)
            .eq("page_number", page_number)
            .eq("content", content)
            .execute()
        )
        return bool(response.data and len(response.data) > 0)
    except Exception:
        # If check fails, default to False to attempt storage safely
        return False


def save_chunk_to_vector_store(
    client: Client,
    chunk: Dict[str, Any],
    embedding: List[float],
) -> Dict[str, Any]:
    """
    Insert document chunk and its vector embedding into Supabase pgvector table `document_chunks`.
    Preserves all metadata.
    """
    payload = {
        "document_id": chunk["document_id"],
        "content": chunk["content"],
        "company": chunk.get("company", "Unknown"),
        "document_type": chunk.get("document_type", "Financial Report"),
        "source": chunk.get("source", ""),
        "page_number": chunk.get("page_number", 1),
        "metadata": {
            "chunk_id": chunk.get("chunk_id", ""),
        },
        "embedding": embedding,
    }

    try:
        response = client.table("document_chunks").insert(payload).execute()
        return response.data[0] if response.data else payload
    except Exception as e:
        error_msg = str(e)
        if settings.SUPABASE_KEY and settings.SUPABASE_KEY in error_msg:
            error_msg = error_msg.replace(settings.SUPABASE_KEY, "[REDACTED]")
        raise RuntimeError(f"Supabase pgvector insert failed: {error_msg}") from None
