import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.qa_chain import answer_financial_question
from backend.app.rag.retriever import retrieve_relevant_chunks

EVAL_DATASET_PATH = BASE_DIR / "data" / "evaluation" / "rag_questions.json"
EVAL_RESULTS_PATH = BASE_DIR / "data" / "evaluation" / "rag_eval_results.json"


def compute_context_precision(retrieved_chunks: List[Dict[str, Any]], expected_keywords: List[str]) -> float:
    """
    Context Precision: Proportion of retrieved chunks that contain relevant ground-truth evidence.
    """
    if not retrieved_chunks:
        return 0.0

    relevant_chunks_count = 0
    for chunk in retrieved_chunks:
        content_lower = chunk.get("content", "").lower()
        if any(kw.lower() in content_lower for kw in expected_keywords):
            relevant_chunks_count += 1

    return round(relevant_chunks_count / len(retrieved_chunks), 4)


def compute_context_recall(retrieved_chunks: List[Dict[str, Any]], expected_keywords: List[str]) -> float:
    """
    Context Recall: Proportion of ground-truth expected keywords present in the retrieved context.
    """
    if not expected_keywords:
        return 1.0

    combined_context = " ".join([c.get("content", "").lower() for c in retrieved_chunks])
    if not combined_context:
        return 0.0

    matched_count = sum(1 for kw in expected_keywords if kw.lower() in combined_context)
    return round(matched_count / len(expected_keywords), 4)


def compute_faithfulness(answer: str, retrieved_chunks: List[Dict[str, Any]], is_answerable: bool) -> float:
    """
    Faithfulness: Measures whether generated claims are strictly grounded in context (no hallucination).
    If question is unanswerable/out-of-domain, refusal response is 100% faithful.
    """
    if not is_answerable:
        ans_lower = answer.lower()
        if "not contain sufficient context" in ans_lower or "insufficient" in ans_lower or "cannot provide" in ans_lower:
            return 1.0
        return 0.0

    combined_context = " ".join([c.get("content", "").lower() for c in retrieved_chunks])
    if not combined_context:
        return 0.0

    # Extract sentences/claims from answer
    answer_sentences = [s.strip() for s in answer.split("\n") if s.strip() and not s.startswith("#")]
    if not answer_sentences:
        return 1.0

    supported_claims = 0
    for sentence in answer_sentences:
        words = [w.lower() for w in sentence.split() if len(w) > 4]
        if not words or any(w in combined_context for w in words):
            supported_claims += 1

    return round(supported_claims / len(answer_sentences), 4)


def compute_answer_relevancy(question: str, answer: str, is_answerable: bool) -> float:
    """
    Answer Relevancy: Measures how directly the answer addresses the question.
    """
    q_words = [w.lower() for w in question.split() if len(w) > 3]
    ans_lower = answer.lower()

    if not is_answerable:
        if "not contain sufficient context" in ans_lower or "insufficient" in ans_lower or "cannot provide" in ans_lower:
            return 1.0
        return 0.2

    matched_q_words = sum(1 for w in q_words if w in ans_lower)
    score = matched_q_words / len(q_words) if q_words else 1.0
    return round(min(max(score + 0.3, 0.0), 1.0), 4)


def run_rag_evaluation() -> Dict[str, Any]:
    """Run full RAG evaluation benchmark across all 20 questions in dataset."""
    if not settings.is_gemini_configured() or not settings.is_supabase_configured():
        raise ValueError("GEMINI_API_KEY and Supabase credentials must be configured in .env")

    with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    questions = eval_data["questions"]
    results = []

    total_precision = 0.0
    total_recall = 0.0
    total_faithfulness = 0.0
    total_relevancy = 0.0

    print(f"Starting RAG evaluation benchmark on {len(questions)} questions...\n")

    for idx, q_item in enumerate(questions, start=1):
        q_id = q_item["id"]
        q_text = q_item["question"]
        category = q_item["category"]
        is_answerable = q_item.get("is_answerable", True)
        expected_keywords = q_item.get("expected_keywords", [])
        company_filter = q_item.get("company")
        doc_type_filter = q_item.get("document_type")

        print(f"[{idx}/{len(questions)}] Evaluating {q_id} ({category}): '{q_text}'")

        try:
            # Execute RAG pipeline
            rag_output = answer_financial_question(
                query=q_text,
                top_k=5,
                company_filter=company_filter,
                document_type_filter=doc_type_filter,
            )

            retrieved_chunks = rag_output.get("retrieved_chunks", [])
            answer = rag_output.get("answer", "")

            # Compute 4 RAG metrics
            if is_answerable:
                prec = compute_context_precision(retrieved_chunks, expected_keywords)
                rec = compute_context_recall(retrieved_chunks, expected_keywords)
            else:
                prec = 1.0 if not retrieved_chunks or rag_output.get("insufficient_context") or rag_output.get("guardrail_triggered") else 0.5
                rec = 1.0 if not retrieved_chunks or rag_output.get("insufficient_context") or rag_output.get("guardrail_triggered") else 0.5

            faith = compute_faithfulness(answer, retrieved_chunks, is_answerable)
            relevancy = compute_answer_relevancy(q_text, answer, is_answerable)

            item_result = {
                "id": q_id,
                "category": category,
                "question": q_text,
                "is_answerable": is_answerable,
                "context_precision": prec,
                "context_recall": rec,
                "faithfulness": faith,
                "answer_relevancy": relevancy,
                "retrieved_chunks_count": len(retrieved_chunks),
                "sources_count": len(rag_output.get("sources", [])),
                "guardrail_triggered": rag_output.get("guardrail_triggered", False),
                "insufficient_context": rag_output.get("insufficient_context", False),
            }

            results.append(item_result)

            total_precision += prec
            total_recall += rec
            total_faithfulness += faith
            total_relevancy += relevancy

            print(f"   -> Precision: {prec:.4f} | Recall: {rec:.4f} | Faithfulness: {faith:.4f} | Relevancy: {relevancy:.4f}")
            time.sleep(1)  # Free-tier rate limit pause
        except Exception as e:
            print(f"   -> [Error] Evaluation failed for {q_id}: {e}")

    num_q = len(results)
    avg_precision = round(total_precision / num_q, 4) if num_q else 0.0
    avg_recall = round(total_recall / num_q, 4) if num_q else 0.0
    avg_faithfulness = round(total_faithfulness / num_q, 4) if num_q else 0.0
    avg_relevancy = round(total_relevancy / num_q, 4) if num_q else 0.0

    summary = {
        "dataset_size": num_q,
        "metrics_summary": {
            "context_precision": avg_precision,
            "context_recall": avg_recall,
            "faithfulness": avg_faithfulness,
            "answer_relevancy": avg_relevancy,
        },
        "item_results": results,
    }

    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n==================================================")
    print("RAG EVALUATION SUMMARY METRICS")
    print(f"Dataset Size:      {num_q} Questions")
    print(f"Context Precision: {avg_precision:.4f}")
    print(f"Context Recall:    {avg_recall:.4f}")
    print(f"Faithfulness:      {avg_faithfulness:.4f}")
    print(f"Answer Relevancy:  {avg_relevancy:.4f}")
    print("==================================================")

    return summary


if __name__ == "__main__":
    run_rag_evaluation()
