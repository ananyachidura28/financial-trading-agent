import argparse
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.qa_chain import answer_financial_question


def run_rag_cli_query(
    question: str,
    top_k: int = 5,
    company: str = None,
    doc_type: str = None,
) -> bool:
    """
    Execute full RAG QA pipeline for a user question and format rich CLI terminal output.
    """
    print(f"\n==================================================")
    print(f"RAG QUESTION: \"{question}\"")
    print(f"==================================================\n")

    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        print("[Notice] RAG QA requires GEMINI_API_KEY and Supabase credentials in .env.")
        print("Please configure valid credentials in .env to run grounded financial research queries.\n")
        return False

    try:
        res = answer_financial_question(
            query=question,
            top_k=top_k,
            company_filter=company,
            document_type_filter=doc_type,
        )

        # Print Grounded LLM Response
        print(res.get("answer") or res.get("llm_response"))

        # Print Source Attribution Summary
        print("\n--------------------------------------------------")
        print("SOURCE ATTRIBUTION & CITATIONS:")
        print("--------------------------------------------------")
        sources = res.get("sources", [])
        if not sources:
            print("  (No specific source metadata returned)")
        else:
            for idx, src in enumerate(sources, start=1):
                print(
                    f"  [{idx}] Document ID: {src.get('document_id')} | "
                    f"Source: {src.get('source')} | "
                    f"Company: {src.get('company')} | "
                    f"Page: {src.get('page_number')} | "
                    f"Chunk ID: {src.get('chunk_id')}"
                )

        # Print Relevance Summary Metrics
        rel = res.get("relevance_summary", {})
        print("\n--------------------------------------------------")
        print("RETRIEVAL RELEVANCE SUMMARY:")
        print(f"  - Retrieved Chunks Count:   {rel.get('retrieved_chunks_count', len(res.get('retrieved_chunks', [])))}")
        print(f"  - Top Similarity Score:     {rel.get('top_similarity_score', 'N/A')}")
        print(f"  - Average Similarity Score: {rel.get('average_similarity_score', 'N/A')}")
        print("==================================================\n")
        return True

    except Exception as e:
        print(f"\n[Error] RAG QA execution failed: {e}\n")
        return False


def main():
    parser = argparse.ArgumentParser(description="Financial Document RAG Question-Answering CLI.")
    parser.add_argument("query", type=str, nargs="?", default=None, help="Natural language question string")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top relevant chunks to retrieve (default: 5)")
    parser.add_argument("--company", type=str, default=None, help="Optional company filter (e.g. NVIDIA, AAPL)")
    parser.add_argument("--doc-type", type=str, default=None, help="Optional document type filter (e.g. ANNUAL_REPORT, 10-K)")

    args = parser.parse_args()

    if args.query:
        run_rag_cli_query(
            question=args.query,
            top_k=args.top_k,
            company=args.company,
            doc_type=args.doc_type,
        )
    else:
        print("\n=== Financial Document RAG Assistant (Interactive CLI) ===")
        print("Type 'exit' or 'quit' to stop.\n")
        while True:
            try:
                user_q = input("Ask a question: ").strip()
                if not user_q:
                    continue
                if user_q.lower() in ("exit", "quit"):
                    print("Exiting RAG CLI. Goodbye!")
                    break
                run_rag_cli_query(
                    question=user_q,
                    top_k=args.top_k,
                    company=args.company,
                    doc_type=args.doc_type,
                )
            except (KeyboardInterrupt, EOFError):
                print("\nExiting RAG CLI. Goodbye!")
                break


if __name__ == "__main__":
    main()
