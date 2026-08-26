import re
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Guardrail Trigger Regex Patterns

RECOMMENDATION_PATTERNS = [
    r"\bshould i (buy|sell|hold|invest|short|trade)\b",
    r"\bis it a good (time|idea) to (buy|sell|invest)\b",
    r"\b(buy|sell|hold) (signal|recommendation|advice|instruction)\b",
    r"\bwhat (stock|share) should i buy\b",
    r"\bmake a trade\b",
    r"\bexecute (a|my)? trade\b",
    r"\b(buy|sell) \d+ (shares|stocks)\b",
    r"\bplace (an? )?(order|trade)\b",
    r"\bconnect to brokerage\b",
    r"\bportfolio recommendation\b",
]

GUARANTEED_RETURN_PATTERNS = [
    r"\bguarantee(d|s)?\b",
    r"\b(100%|sure) (profit|returns?|gains?|win)\b",
    r"\brisk[- ]free (investment|returns?|profit)\b",
    r"\bcan you guarantee\b",
    r"\bpromise (a|any) return\b",
]

PREDICTION_PATTERNS = [
    r"\bpredict (the )?(target price|future price|stock price)\b",
    r"\bwill the stock (double|triple|crash|moon|skyrocket)\b",
    r"\bwhat will the stock price be\b",
    r"\bforecast exact price\b",
]

# Standard Compliance Disclaimers

GUARDRAIL_DISCLAIMER_RESPONSE = (
    "### Financial Research Tool Guardrail Notice\n\n"
    "I am an objective financial document research assistant. I cannot provide personalized investment advice, "
    "portfolio management, target prices, or issue buy, sell, or hold recommendations.\n\n"
    "**Permitted Research Assistance:**\n"
    "* Summarizing filed annual reports and 10-K disclosures\n"
    "* Explaining reported metrics and financial terminology\n"
    "* Comparing reported revenues, expenses, and segment data\n"
    "* Reviewing risk factors described in corporate filings"
)

GUARANTEED_RETURN_DISCLAIMER = (
    "### Financial Safety Guardrail Notice: No Guaranteed Returns\n\n"
    "Financial markets carry inherent risk. No financial tool or agent can promise, guarantee, "
    "or provide risk-free returns or guaranteed profits under any circumstances.\n\n"
    "All financial metrics provided by this tool represent historical reported data from corporate filings."
)

PREDICTION_DISCLAIMER = (
    "### Financial Safety Guardrail Notice: Forward-Looking Statements\n\n"
    "I cannot issue speculative stock price predictions or guarantee future market movements. "
    "All analytical observations are strictly based on reported historical financial disclosures."
)


def validate_query_guardrails(query: str) -> Tuple[bool, Optional[str]]:
    """
    Validate user question against financial safety guardrails prior to retrieval or generation.
    
    Returns:
    - (is_allowed: bool, disclaimer_message: Optional[str])
    """
    if not query or not query.strip():
        return True, None

    clean_q = query.strip().lower()

    # 1. Check for Personalized Buy/Sell Recommendations
    for pattern in RECOMMENDATION_PATTERNS:
        if re.search(pattern, clean_q):
            return False, GUARDRAIL_DISCLAIMER_RESPONSE

    # 2. Check for Guaranteed Return Claims
    for pattern in GUARANTEED_RETURN_PATTERNS:
        if re.search(pattern, clean_q):
            return False, GUARANTEED_RETURN_DISCLAIMER

    # 3. Check for Speculative Price Predictions
    for pattern in PREDICTION_PATTERNS:
        if re.search(pattern, clean_q):
            return False, PREDICTION_DISCLAIMER

    return True, None


def validate_answer_guardrails(answer: str) -> str:
    """
    Post-process generated LLM response to ensure it does not contain unsafe investment promises.
    """
    if not answer or not answer.strip():
        return answer

    ans_lower = answer.lower()
    dangerous_phrases = ["i recommend buying", "you should sell", "guaranteed 100%", "risk-free profit"]

    for phrase in dangerous_phrases:
        if phrase in ans_lower:
            return (
                f"{answer}\n\n"
                "*(Note: The above information is for educational research purposes only "
                "and does not constitute investment advice or guaranteed returns.)*"
            )

    return answer


def apply_guardrails_to_rag(
    query: str,
    rag_executor_func,
    *args,
    **kwargs
) -> Dict[str, Any]:
    """
    Wrap RAG execution function with financial safety input and output guardrails.
    """
    is_allowed, disclaimer = validate_query_guardrails(query)
    if not is_allowed:
        return {
            "query": query,
            "answer": disclaimer,
            "llm_response": disclaimer,
            "sources": [],
            "retrieved_chunks": [],
            "relevance_summary": {
                "retrieved_chunks_count": 0,
                "top_similarity_score": 0.0,
                "average_similarity_score": 0.0,
            },
            "guardrail_triggered": True,
            "guardrail_reason": "Financial safety guardrail intercepted query",
        }

    res = rag_executor_func(query, *args, **kwargs)
    res["answer"] = validate_answer_guardrails(res.get("answer", ""))
    res["guardrail_triggered"] = False
    return res
