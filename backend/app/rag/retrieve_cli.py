import argparse
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.retriever import retrieve_relevant_chunks


def main():
    parser = argparse.ArgumentParser(description="Submit natural-language query to retrieve vector-matched document chunks.")
    parser.add_argument("query", type=str, help="Natural language query string")
    parser.add_argument("--top-k", type=int, default=5, help="Top K relevant chunks to retrieve (default: 5)")
    parser.add_argument("--company", type=str, default=None, help="Filter by company name")
    parser.add_argument("--doc-type", type=str, default=None, help="Filter by document type")

    args = parser.parse_args()

    print(f"\nSubmitting Query: \"{args.query}\"")
    print(f"Configured Top K: {args.top_k}")

    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        print("\n[Notice] Live vector retrieval requires GEMINI_API_KEY and Supabase credentials in .env.")
        print("Set your actual credentials in .env to perform live similarity search.\n")
        return

    try:
        results = retrieve_relevant_chunks(
            query=args.query,
            top_k=args.top_k,
            company_filter=args.company,
            document_type_filter=args.doc_type,
        )

        print(f"\nRetrieved {len(results)} chunks:\n")
        if not results:
            print("  (No matching chunks found)")
        else:
            for idx, item in enumerate(results, start=1):
                snippet = item['content'][:250] + "..." if len(item['content']) > 250 else item['content']
                print(f"--- Chunk {idx} (Similarity Score: {item['similarity_score']}) ---")
                print(f"  Document ID:   {item['document_id']}")
                print(f"  Company:       {item['company']}")
                print(f"  Doc Type:      {item['document_type']}")
                print(f"  Source File:   {item['source']}")
                print(f"  Page Number:   {item['page_number']}")
                print(f"  Chunk ID:      {item['chunk_id']}")
                print(f"  Content:       \"{snippet}\"\n")

    except Exception as e:
        print(f"\n[Error] Retrieval failed: {e}\n")


if __name__ == "__main__":
    main()
