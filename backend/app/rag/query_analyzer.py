import re
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# 1. Company Mapping Patterns
COMPANY_PATTERNS = {
    "NVIDIA": [r"\bnvidia\b", r"\bnvda\b"],
    "Apple": [r"\bapple\b", r"\baapl\b", r"\biphone\b", r"\bipad\b", r"\bmac\b"],
    "Microsoft": [r"\bmicrosoft\b", r"\bmsft\b", r"\bazure\b"],
    "Google": [r"\bgoogle\b", r"\balphabet\b", r"\bgoogl\b"],
    "Tesla": [r"\btesla\b", r"\btsla\b"],
}

# 2. Financial Metric Patterns
METRIC_PATTERNS = {
    "revenue": [r"\brevenue\b", r"\bnet sales\b", r"\btotal sales\b", r"\bsales\b", r"\btop line\b"],
    "net_income": [r"\bnet income\b", r"\bnet profit\b", r"\bearnings\b", r"\bnet earnings\b", r"\bbottom line\b"],
    "operating_income": [r"\boperating income\b", r"\boperating profit\b", r"\boperating margin\b"],
    "rnd_expense": [r"\bresearch and development\b", r"\br&d\b", r"\br and d\b", r"\br&d expense\b"],
    "gross_margin": [r"\bgross margin\b", r"\bgross profit\b"],
    "operating_expense": [r"\boperating expense\b", r"\bopex\b"],
}

# 3. Document Type Patterns
DOCUMENT_TYPE_PATTERNS = {
    "ANNUAL_REPORT": [r"\bannual report\b", r"\bannual filing\b"],
    "10-K": [r"\b10-k\b", r"\b10k\b", r"\bform 10-k\b"],
    "10-Q": [r"\b10-q\b", r"\b10q\b", r"\bform 10-q\b", r"\bquarterly report\b"],
}

# 4. Topic Patterns
TOPIC_PATTERNS = {
    "risk_factors": [r"\brisk factors?\b", r"\brisks?\b", r"\boperational risks?\b", r"\buncertainties\b"],
    "supply_chain": [r"\bsupply chain\b", r"\bmanufacturing\b", r"\bvendor concentration\b"],
    "segment_breakdown": [r"\bsegment\b", r"\bbusiness segment\b", r"\bregional breakdown\b", r"\bproduct lines?\b"],
    "competition": [r"\bcompetition\b", r"\bcompetitive landscape\b", r"\brivals?\b"],
    "foreign_exchange": [r"\bforeign exchange\b", r"\bforex\b", r"\bcurrency fluctuations?\b"],
    "macroeconomic": [r"\bmacroeconomic\b", r"\bglobal economic\b", r"\binflation\b"],
}

# Stopwords to filter out when extracting important keywords
ENGLISH_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",
    "what", "was", "were", "is", "are", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "doing", "would", "could", "did", "tell", "me", "give", "show", "according"
}


def extract_company(clean_q: str) -> Optional[str]:
    """Identify target company name from query text."""
    for company, patterns in COMPANY_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, clean_q):
                return company
    return None


def extract_financial_metric(clean_q: str) -> Optional[str]:
    """Identify target financial metric from query text."""
    for metric, patterns in METRIC_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, clean_q):
                return metric
    return None


def extract_fiscal_year(clean_q: str) -> Optional[str]:
    """Extract fiscal year or year mention (e.g., FY2025, FY25, fiscal 2023, 2025)."""
    # 1. Match FY2025, FY25, FY 2025
    fy_match = re.search(r"\bfy\s?(\d{2,4})\b", clean_q)
    if fy_match:
        yr = fy_match.group(1)
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"FY{yr}"

    # 2. Match 'fiscal 2025' or 'fiscal year 2025'
    fiscal_match = re.search(r"\bfiscal\s(?:year\s)?(\d{4})\b", clean_q)
    if fiscal_match:
        return f"FY{fiscal_match.group(1)}"

    # 3. Match standalone 4-digit years (e.g. 2023, 2024, 2025)
    year_match = re.search(r"\b(20\d{2})\b", clean_q)
    if year_match:
        return f"FY{year_match.group(1)}"

    return None


def extract_document_type(clean_q: str) -> Optional[str]:
    """Identify document filing type from query text."""
    for doc_type, patterns in DOCUMENT_TYPE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, clean_q):
                return doc_type
    return None


def extract_topic(clean_q: str) -> Optional[str]:
    """Identify financial or operational research topic from query text."""
    for topic, patterns in TOPIC_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, clean_q):
                return topic
    return None


def extract_important_keywords(clean_q: str) -> List[str]:
    """Extract clean, meaningful domain terms excluding common English stopwords."""
    words = re.findall(r"\b[a-zA-Z0-9\-\$&%]{2,}\b", clean_q)
    keywords = []
    for w in words:
        w_lower = w.lower()
        if w_lower not in ENGLISH_STOPWORDS and len(w_lower) > 1:
            if w_lower not in keywords:
                keywords.append(w_lower)
    return keywords


def analyze_query(query: str) -> Dict[str, Any]:
    """
    Lightweight, deterministic query analysis layer.
    Extracts key retrieval metadata (company, financial_metric, fiscal_year, document_type, topic, keywords)
    without making expensive or paid LLM API calls.
    """
    if not query or not query.strip():
        return {
            "raw_query": query,
            "company": None,
            "financial_metric": None,
            "fiscal_year": None,
            "document_type": None,
            "topic": None,
            "important_keywords": [],
        }

    clean_q = query.strip().lower()

    company = extract_company(clean_q)
    financial_metric = extract_financial_metric(clean_q)
    fiscal_year = extract_fiscal_year(clean_q)
    document_type = extract_document_type(clean_q)
    topic = extract_topic(clean_q)
    keywords = extract_important_keywords(clean_q)

    return {
        "raw_query": query,
        "company": company,
        "financial_metric": financial_metric,
        "fiscal_year": fiscal_year,
        "document_type": document_type,
        "topic": topic,
        "important_keywords": keywords,
    }
