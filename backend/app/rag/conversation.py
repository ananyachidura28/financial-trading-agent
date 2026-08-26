import re
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.rag.qa_chain import answer_financial_question


class ConversationSession:
    """
    Lightweight in-memory conversation context session for RAG follow-up handling.
    Maintains a sliding window of recent user and assistant messages.
    """

    def __init__(self, max_history: int = 6):
        self.max_history = max_history
        self.history: List[Dict[str, str]] = []  # [{"role": "user"|"assistant", "content": str}]

    def add_message(self, role: str, content: str):
        """Append message to history and enforce sliding window length."""
        self.history.append({"role": role, "content": content.strip()})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def clear(self):
        """Clear conversation history."""
        self.history.clear()

    def format_history_for_prompt(self) -> str:
        """Format history list into text for query reformulation."""
        if not self.history:
            return "No previous conversation history."
        lines = []
        for msg in self.history:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)


REFORMULATE_PROMPT = """You are a precise Natural Language Query Reformulator for a Financial RAG system.
Given a Conversation History and a new Follow-up Question from the user, rewrite the follow-up question into a complete, standalone financial search query that contains all necessary entity names (e.g. company name, metrics) without needing the conversation history.

CRITICAL RULES:
1. If the question is already standalone, return it unchanged.
2. Resolve pronouns (e.g., "that", "it", "they", "its revenue") using the company name and entities from the conversation history.
3. Do NOT attempt to answer the question. Output ONLY the reformulated standalone search query.

Conversation History:
{history}

Follow-up Question: {question}

Standalone Search Query:"""


def rule_based_reformulate(question: str, history: List[Dict[str, str]]) -> str:
    """Deterministic rule-based fallback for follow-up question reformulation."""
    if not history or not question.strip():
        return question.strip()

    clean_q = question.strip()
    q_lower = clean_q.lower()

    # Find company name in recent history
    company_name = None
    for msg in reversed(history):
        content = msg["content"]
        if "nvidia" in content.lower() or "nvda" in content.lower():
            company_name = "NVIDIA"
            break
        elif "apple" in content.lower() or "aapl" in content.lower():
            company_name = "Apple"
            break

    # Find topic in recent history
    topic = None
    for msg in reversed(history):
        content = msg["content"].lower()
        if "revenue" in content:
            topic = "revenue"
            break
        elif "net sales" in content or "sales" in content:
            topic = "net sales"
            break
        elif "r&d" in content or "research" in content:
            topic = "R&D expense"
            break

    # Resolve follow-up ambiguous patterns
    if company_name:
        if "how much did it increase" in q_lower or "how much did it grow" in q_lower:
            topic_str = f" {topic}" if topic else ""
            return f"How much did {company_name}'s{topic_str} increase?"
        elif "how does that compare" in q_lower:
            topic_str = f" {topic}" if topic else ""
            return f"How does {company_name}'s{topic_str} compare with the previous year?"
        elif "what about its" in q_lower:
            replaced = re.sub(r"\bwhat about its\b", f"What is {company_name}'s", q_lower, flags=re.IGNORECASE)
            return replaced.capitalize()
        elif re.search(r"\bwhat about (recent )?news\b", q_lower) or q_lower in ("recent news", "news", "news updates"):
            return f"What is the recent news for {company_name}?"
        elif re.search(r"\bwhat about (its )?stock price\b", q_lower) or "stock price" in q_lower or "share price" in q_lower:
            return f"What is the current stock price for {company_name}?"
        elif re.search(r"\bwhat about (its )?financials\b", q_lower) or "financial performance" in q_lower:
            return f"Analyze {company_name}'s financial performance."

    return clean_q


def reformulate_query(
    question: str,
    history: List[Dict[str, str]],
    model: Optional[str] = None,
) -> str:
    """
    Reformulate follow-up user question into a standalone financial retrieval query.
    If history is empty, returns original question unchanged.
    """
    if not history or not question.strip():
        return question.strip()

    if not settings.is_gemini_configured():
        return rule_based_reformulate(question, history)

    target_model = model or settings.LLM_MODEL
    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    history_text = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in history])
    prompt = REFORMULATE_PROMPT.format(history=history_text, question=question)

    for attempt in range(3):
        try:
            config = types.GenerateContentConfig(temperature=0.0)
            res = client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=config,
            )
            if res and res.text:
                reformulated = res.text.strip()
                if reformulated.startswith('"') and reformulated.endswith('"'):
                    reformulated = reformulated[1:-1].strip()
                if reformulated:
                    return reformulated
        except Exception as e:
            err_str = str(e)
            if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 2:
                time.sleep(5)
                continue
            else:
                break

    return rule_based_reformulate(question, history)


def answer_conversational_question(
    session: ConversationSession,
    question: str,
    top_k: int = 5,
    company_filter: Optional[str] = None,
    document_type_filter: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute Conversational RAG QA:
    1. Reformulate follow-up question into standalone query using session history.
    2. Execute vector search & grounded Gemini answer via answer_financial_question().
    3. Update session history with user question and assistant answer.
    """
    # 1. Reformulate query if session has prior conversation
    standalone_query = reformulate_query(question, session.history, model=model)

    # 2. Execute vector search and grounded answer generation using standalone query
    result = answer_financial_question(
        query=standalone_query,
        top_k=top_k,
        company_filter=company_filter,
        document_type_filter=document_type_filter,
        model=model,
    )

    # Add query reformulation metadata to response
    result["original_question"] = question
    result["standalone_query"] = standalone_query

    # 3. Update session history
    session.add_message("user", question)
    session.add_message("assistant", result["answer"])

    return result
