import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.pdf_loader import extract_pages_from_pdf
from backend.app.rag.chunker import chunk_pages
from backend.app.rag.embedder import generate_embedding
from backend.app.rag.vector_store import (
    get_supabase_client,
    is_chunk_already_stored,
    save_chunk_to_vector_store,
)


def infer_metadata_from_filename(filename: str) -> Dict[str, str]:
    """Derive company name and document type hints from PDF filename."""
    stem = Path(filename).stem
    parts = [p for p in stem.replace('-', '_').split('_') if p]
    company = parts[0].upper() if parts else "UNKNOWN"

    doc_type = "FINANCIAL_REPORT"
    if len(parts) > 1:
        rest = "_".join(parts[1:]).upper()
        if "ANNUAL" in rest or "REPORT" in rest:
            doc_type = "ANNUAL_REPORT"
        elif "10K" in rest:
            doc_type = "10-K"
        elif "10Q" in rest:
            doc_type = "10-Q"
        else:
            doc_type = rest

    return {
        "document_id": stem,
        "company": company,
        "document_type": doc_type,
    }


def process_pdf_file(
    pdf_path: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    store_embeddings: bool = True,
    max_chunks: int = None,
) -> Dict[str, Any]:
    """
    Process a single PDF file:
    PDF -> Extract text -> Clean text -> Split into chunks -> Generate Gemini Embeddings -> Save to Supabase pgvector.
    """
    meta = infer_metadata_from_filename(pdf_path.name)
    pages = extract_pages_from_pdf(pdf_path)
    chunks = chunk_pages(
        pages=pages,
        document_id=meta["document_id"],
        company=meta["company"],
        document_type=meta["document_type"],
        source=pdf_path.name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if max_chunks and len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]

    chunks_processed = len(chunks)
    embeddings_generated = 0
    chunks_stored = 0
    chunks_failed = 0

    if store_embeddings and chunks:
        gemini_ready = settings.is_gemini_configured()
        supabase_ready = settings.is_supabase_configured()

        if not gemini_ready or not supabase_ready:
            print(f"  [Info] Embedding stage skipped for {pdf_path.name}: Gemini/Supabase credentials are not configured in .env.")
        else:
            try:
                client = get_supabase_client()
                print(f"  Generating embeddings & storing {chunks_processed} chunks in Supabase...")
                for chunk in chunks:
                    # Avoid generating embeddings for chunks already stored in Supabase
                    if is_chunk_already_stored(client, chunk["document_id"], chunk["page_number"], chunk["content"]):
                        chunks_stored += 1
                        continue

                    try:
                        emb = generate_embedding(chunk["content"])
                        if emb:
                            embeddings_generated += 1
                            save_chunk_to_vector_store(client, chunk, emb)
                            chunks_stored += 1
                        else:
                            chunks_failed += 1
                    except Exception as err:
                        print(f"  [Warning] Failed to embed/store chunk {chunk['chunk_id']}: {err}")
                        chunks_failed += 1
            except Exception as err:
                print(f"  [Warning] Vector store client initialization failed: {err}")

    return {
        "filename": pdf_path.name,
        "page_count": len(pages),
        "chunk_count": chunks_processed,
        "chunks": chunks,
        "chunks_processed": chunks_processed,
        "embeddings_generated": embeddings_generated,
        "chunks_stored": chunks_stored,
        "chunks_failed": chunks_failed,
    }


def ingest_documents(
    documents_dir: Path = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    store_embeddings: bool = True,
    max_chunks_per_doc: int = None,
) -> List[Dict[str, Any]]:
    """Ingest PDF documents, chunk text, generate embeddings, and store in Supabase pgvector."""
    if documents_dir is None:
        documents_dir = BASE_DIR / "data" / "documents"

    pdf_files = sorted(list(documents_dir.glob("*.pdf")) + list(documents_dir.glob("*.PDF")))
    results = []

    if not pdf_files:
        print(f"No PDF files found in {documents_dir}")
        return results

    total_chunks_processed = 0
    total_embeddings_generated = 0
    total_chunks_stored = 0
    total_chunks_failed = 0

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name} ...")
        res = process_pdf_file(
            pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            store_embeddings=store_embeddings,
            max_chunks=max_chunks_per_doc,
        )
        results.append(res)

        total_chunks_processed += res["chunks_processed"]
        total_embeddings_generated += res["embeddings_generated"]
        total_chunks_stored += res["chunks_stored"]
        total_chunks_failed += res["chunks_failed"]

        print(f"  Filename:             {res['filename']}")
        print(f"  Number of Pages:      {res['page_count']}")
        print(f"  Number of Chunks:     {res['chunk_count']}")
        print(f"  Embeddings Generated: {res['embeddings_generated']}")
        print(f"  Chunks Stored:        {res['chunks_stored']}")
        print(f"  Chunks Failed:        {res['chunks_failed']}")

        print("\n  --- First 3 Chunks Preview ---")
        if not res['chunks']:
            print("  (No text extracted or chunks created)")
        else:
            for idx, chunk in enumerate(res['chunks'][:3], start=1):
                preview_text = chunk['content'][:120] + "..." if len(chunk['content']) > 120 else chunk['content']
                print(f"  [Chunk {idx}] ID: {chunk['chunk_id']} | Page: {chunk['page_number']} | Company: {chunk['company']} | Type: {chunk['document_type']}")
                print(f"            Content: \"{preview_text}\"\n")

    print("==================================================")
    print("EMBEDDING STAGE SUMMARY REPORT:")
    print(f"  - number of chunks processed:   {total_chunks_processed}")
    print(f"  - number of embeddings generated: {total_embeddings_generated}")
    print(f"  - number stored:                 {total_chunks_stored}")
    print(f"  - number failed:                 {total_chunks_failed}")
    print("==================================================")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDF financial documents and generate vector embeddings.")
    parser.add_argument("--dir", type=str, default=str(BASE_DIR / "data" / "documents"), help="Path to documents directory")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in characters")
    parser.add_argument("--no-embed", action="store_true", help="Skip generating embeddings and storing in Supabase")
    parser.add_argument("--max-chunks", type=int, default=None, help="Limit maximum chunks per document")

    args = parser.parse_args()
    ingest_documents(
        documents_dir=Path(args.dir),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        store_embeddings=not args.no_embed,
        max_chunks_per_doc=args.max_chunks,
    )
