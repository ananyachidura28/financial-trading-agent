import re
import sys
from enum import Enum
from pathlib import Path
from typing import Dict, Any, Tuple

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.query_analyzer import analyze_query


class QuestionCategory(str, Enum):
    DOCUMENT_RAG = "DOCUMENT_RAG"
    MARKET_DATA = "MARKET_DATA"
    NEWS = "NEWS"
    GENERAL = "GENERAL"


# Keyword & Pattern Definitions for Deterministic Intent Classification

MARKET_DATA_PATTERNS = [
    r"\b(stock price|share price|ticker|market cap|market capitalization)\b",
    r"\b(current price|real[- ]time price|live price|stock quote|stock value)\b",
    r"\b(trading volume|daily volume|p/e ratio|pe ratio|dividend yield)\b",
    r"\b(moving average|rsi|macd|bollinger bands|technical indicator)\b",
    r"\b(what is (nvda|aapl|msft|tsla|googl) trading at)\b",
    r"\b(stock rate|share rate)\b",
]

NEWS_PATTERNS = [
    r"\b(latest news|breaking news|recent headlines|press releases?)\b",
    r"\b(today's news|market news|recent announcements|in the news)\b",
    r"\b(ceo statements?|earnings release today|recent developments)\b",
    r"\b(what happened (today|this week|recently))\b",
]

DOCUMENT_RAG_PATTERNS = [
    r"\b(annual report|10-k|10k|10-q|10q|filing|financial statement)\b",
    r"\b(fiscal year|fy2025|fy2024|fy2023|reported revenue|net income)\b",
    r"\b(segment revenue|operating expense|r&d expense|risk factors)\b",
    r"\b(balance sheet|cash flow|gross margin|according to the report)\b",
    r"\b(what was (nvidia|apple|nvda|aapl)'s revenue)\b",
]


def classify_question(query: str) -> Tuple[QuestionCategory, float]:
    """
    Deterministically classify user query into one of 4 intent categories:
    - DOCUMENT_RAG
    - MARKET_DATA
    - NEWS
    - GENERAL
    
    Returns:
    - (category: QuestionCategory, confidence: float)
    """
    if not query or not query.strip():
        return QuestionCategory.GENERAL, 1.0

    clean_q = query.strip().lower()

    # 1. Market Data Intent Check
    for pattern in MARKET_DATA_PATTERNS:
        if re.search(pattern, clean_q):
            return QuestionCategory.MARKET_DATA, 0.95

    # 2. News Intent Check
    for pattern in NEWS_PATTERNS:
        if re.search(pattern, clean_q):
            return QuestionCategory.NEWS, 0.95

    # 3. Document RAG Intent Check
    for pattern in DOCUMENT_RAG_PATTERNS:
        if re.search(pattern, clean_q):
            return QuestionCategory.DOCUMENT_RAG, 0.95

    # 4. Strict Word-Boundary Keyword Score Analysis for Ambiguous Queries
    doc_keywords = ["revenue", "profit", "income", "expense", "report", "segment", "risk", "annual", "growth", "sec"]
    market_keywords = ["price", "quote", "trade", "volume", "ratio", "chart"]
    news_keywords = ["news", "headline", "article", "update", "announcement"]

    doc_score = sum(1 for kw in doc_keywords if re.search(rf"\b{kw}\b", clean_q))
    market_score = sum(1 for kw in market_keywords if re.search(rf"\b{kw}\b", clean_q))
    news_score = sum(1 for kw in news_keywords if re.search(rf"\b{kw}\b", clean_q))

    if doc_score > 0 and doc_score >= market_score and doc_score >= news_score:
        return QuestionCategory.DOCUMENT_RAG, 0.80

    if market_score > doc_score and market_score >= news_score:
        return QuestionCategory.MARKET_DATA, 0.80

    if news_score > doc_score and news_score > market_score:
        return QuestionCategory.NEWS, 0.80

    # 5. Default Fallback: Safe General Category
    return QuestionCategory.GENERAL, 0.70


def route_question(query: str) -> Dict[str, Any]:
    """
    Route user question to appropriate execution engine based on intent classification and query analysis.
    """
    category, confidence = classify_question(query)
    analysis = analyze_query(query)

    return {
        "query": query,
        "category": category.value,
        "confidence": confidence,
        "is_rag_eligible": category == QuestionCategory.DOCUMENT_RAG,
        "query_analysis": analysis,
    }
