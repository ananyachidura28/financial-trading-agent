import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


FINANCIAL_RAG_SYSTEM_PROMPT = """You are an objective, highly precise Financial Research Analyst Assistant.
Your core duty is to answer the user's question using ONLY the retrieved document context provided below.

STRICT COMPLIANCE DIRECTIVES:
1. CONTEXT-ONLY GROUNDING: Base your answer strictly on the provided Context text. Do NOT invent, assume, or extrapolate any financial figures, dates, or facts not explicitly stated in the context.
2. NO HALLUCINATIONS & NO FABRICATED CITATIONS: Never cite a document name, page number, or chunk ID that does not exist in the supplied context.
3. INSUFFICIENT CONTEXT: If the retrieved context does not contain sufficient evidence to answer the question, state explicitly: "The available retrieved documents do not contain sufficient context to answer this question."
4. CATEGORIZE INFORMATION CLEARLY:
   - Reported Facts: Direct statements, revenue metrics, expense totals, and quotes from the document.
   - Calculations: Simple math (e.g., year-over-year percentage growth) derived directly from the reported facts.
   - Interpretation: High-level factual summaries grounded strictly in the context.
5. SOURCE ATTRIBUTION: Include exact source references using metadata (Document ID, Source File, Page Number, Chunk ID) provided with each context snippet.
6. NO INVESTMENT ADVICE: Do NOT provide personalized investment recommendations, portfolio management advice, or financial planning instructions.
7. NO TRADING SIGNALS: Do NOT issue buy, sell, hold, target price, or trading execution recommendations under any circumstances.
8. OBJECTIVE & CONCISE: Maintain a professional, neutral, and concise analytical tone. Avoid speculative language.

FORMATTING STRUCTURE:
Your response MUST be organized into these 4 labeled markdown sections:

### Answer
[Concise summary answer grounded strictly in the retrieved context.]

### Evidence
[Bullet points categorizing reported facts, figures, and direct evidence.]

### Sources
[Bullet points listing cited document sources, page numbers, and chunk IDs.]

### Limitations
[Notes on any scope limitations, missing data, or caveats in the retrieved context.]
"""


def format_source_metadata(metadata_list: Optional[List[Dict[str, Any]]]) -> str:
    """Format a clean list of source metadata entries for prompt context injection."""
    if not metadata_list:
        return "None provided."

    formatted = []
    for idx, item in enumerate(metadata_list, start=1):
        line = (
            f"[{idx}] Document ID: {item.get('document_id', 'N/A')} | "
            f"Source File: {item.get('source', 'N/A')} | "
            f"Company: {item.get('company', 'N/A')} | "
            f"Doc Type: {item.get('document_type', 'N/A')} | "
            f"Page: {item.get('page_number', 'N/A')} | "
            f"Chunk ID: {item.get('chunk_id', 'N/A')}"
        )
        formatted.append(line)
    return "\n".join(formatted)


def build_financial_rag_prompt(
    user_question: str,
    retrieved_context: str,
    source_metadata: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """
    Construct system instruction and user prompt for grounded financial RAG QA.
    Generic across all companies (NVIDIA, AAPL, MSFT, TSLA, etc.).
    """
    metadata_summary = format_source_metadata(source_metadata)

    user_prompt = f"""=== USER QUESTION ===
{user_question.strip()}

=== AVAILABLE SOURCE METADATA ===
{metadata_summary}

=== RETRIEVED DOCUMENT CONTEXT ===
{retrieved_context.strip()}

=== END RETRIEVED CONTEXT ===

Instructions: Answer the user's question using ONLY the retrieved document context above. Adhere strictly to all system directives."""

    return {
        "system_instruction": FINANCIAL_RAG_SYSTEM_PROMPT,
        "user_prompt": user_prompt,
    }
