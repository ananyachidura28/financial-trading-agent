import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import httpx

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.tools.base import BaseTool, ToolResult
from backend.app.rag.errors import sanitize_log_message


# Ticker map for common company names
KNOWN_NEWS_TICKERS = {
    "NVIDIA": "NVDA",
    "NVDA": "NVDA",
    "APPLE": "AAPL",
    "AAPL": "AAPL",
    "MICROSOFT": "MSFT",
    "MSFT": "MSFT",
    "GOOGLE": "GOOGL",
    "GOOGL": "GOOGL",
    "TESLA": "TSLA",
    "TSLA": "TSLA",
}

# Fallback mock baseline news dataset for unconfigured testing environment
MOCK_NEWS_DATABASE: Dict[str, List[Dict[str, Any]]] = {
    "NVIDIA": [
        {
            "title": "NVIDIA Reports Record Q4 Revenue Driven by High AI Chip Demand",
            "summary": "NVIDIA posted record quarterly revenue propelled by Data Center Blackwell AI GPU demand.",
            "publisher": "Financial Times",
            "published_at": "2025-02-15T14:30:00Z",
            "url": "https://example.com/news/nvidia-q4-record-revenue",
            "category": "company",
        },
        {
            "title": "NVIDIA Announces Expansion of Compute & Networking Ecosystem",
            "summary": "NVIDIA expands its enterprise spectrum networking and CUDA software ecosystem partnerships.",
            "publisher": "Bloomberg",
            "published_at": "2025-02-10T11:00:00Z",
            "url": "https://example.com/news/nvidia-compute-expansion",
            "category": "company",
        },
    ],
    "APPLE": [
        {
            "title": "Apple Services Revenue Reaches All-Time High in FY2023",
            "summary": "Apple announced milestone revenue growth in App Store, iCloud, and Apple Pay services.",
            "publisher": "Wall Street Journal",
            "published_at": "2023-11-02T16:00:00Z",
            "url": "https://example.com/news/apple-services-all-time-high",
            "category": "company",
        },
        {
            "title": "Apple Unveils New Products Lineup and Supply Chain Risk Disclosures",
            "summary": "Apple outlines global economic factors and foreign exchange risks in annual report filing.",
            "publisher": "Reuters",
            "published_at": "2023-11-01T09:15:00Z",
            "url": "https://example.com/news/apple-annual-filing-disclosures",
            "category": "company",
        },
    ],
}


class NewsTool(BaseTool):
    """
    Provider-independent research tool for retrieving company news, press releases, and headlines.
    Integrates with Finnhub News API when configured, with fallback to local mock data.
    """
    name: str = "news"
    description: str = (
        "Search financial news, press releases, CEO statements, and market headlines "
        "for a specified company, ticker symbol, or date range."
    )

    def extract_company_or_ticker(self, query: str) -> Optional[str]:
        """Extract company name or ticker symbol from user query."""
        clean_q = query.upper()

        for key, ticker in KNOWN_NEWS_TICKERS.items():
            if re.search(rf"\b{re.escape(key)}\b", clean_q):
                return ticker

        # Check explicit uppercase 2-5 letter ticker format
        match = re.search(r"\b([A-Z]{2,5})\b", clean_q)
        if match:
            potential_ticker = match.group(1)
            if potential_ticker in KNOWN_NEWS_TICKERS or potential_ticker in MOCK_NEWS_DATABASE:
                return potential_ticker

        return None

    def fetch_live_finnhub_news(
        self,
        symbol: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        timeout: float = 5.0,
        max_articles: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Fetch company news from Finnhub API for requested ticker and date range.
        """
        api_key = settings.FINNHUB_API_KEY.strip()
        base_url = "https://finnhub.io/api/v1"

        # Default date range to last 30 days if unspecified
        now = datetime.now(timezone.utc)
        default_to = now.strftime("%Y-%m-%d")
        default_from = (now - timedelta(days=30)).strftime("%Y-%m-%d")

        start_date = from_date or default_from
        end_date = to_date or default_to

        news_url = f"{base_url}/company-news?symbol={symbol}&from={start_date}&to={end_date}&token={api_key}"

        with httpx.Client(timeout=timeout) as client:
            resp = client.get(news_url)

            if resp.status_code == 429:
                raise RuntimeError("Finnhub API rate limit exceeded (HTTP 429). Please wait before retrying.")
            if resp.status_code in (401, 403):
                raise RuntimeError("Finnhub API authentication failed. Please check your FINNHUB_API_KEY.")
            if resp.status_code != 200:
                raise RuntimeError(f"Finnhub API returned HTTP status {resp.status_code}.")

            articles_raw = resp.json()

            if not isinstance(articles_raw, list):
                return []

            parsed_articles = []
            for art in articles_raw[:max_articles]:
                timestamp_val = art.get("datetime")
                pub_time = (
                    datetime.fromtimestamp(timestamp_val, tz=timezone.utc).isoformat()
                    if timestamp_val
                    else None
                )

                parsed_articles.append(
                    {
                        "title": art.get("headline", ""),
                        "summary": art.get("summary", ""),
                        "publisher": art.get("source", "Unknown"),
                        "published_at": pub_time,
                        "url": art.get("url", ""),
                        "category": art.get("category", "company"),
                        "symbol": symbol,
                    }
                )

            return parsed_articles

    def run(
        self,
        query: str,
        company: Optional[str] = None,
        ticker: Optional[str] = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        topic: Optional[str] = None,
        timeout: float = 5.0,
        max_articles: int = 5,
        **kwargs: Any,
    ) -> ToolResult:
        """
        Execute news lookup for requested company, ticker symbol, or general topic query.
        """
        try:
            target_symbol = (
                ticker
                or company
                or kwargs.get("company_name")
                or self.extract_company_or_ticker(query)
            )

            if not target_symbol:
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    data={
                        "query": query,
                        "company": "General Market",
                        "article_count": 0,
                        "articles": [],
                        "note": "No specific target company or ticker identified in query.",
                    },
                    sources=[],
                    error=None,
                )

            # Standardize symbol lookup
            lookup_key = target_symbol.upper()
            resolved_ticker = KNOWN_NEWS_TICKERS.get(lookup_key, lookup_key)

            # Execute live API lookup if Finnhub is configured
            if settings.is_finnhub_configured():
                try:
                    live_articles = self.fetch_live_finnhub_news(
                        symbol=resolved_ticker,
                        from_date=from_date,
                        to_date=to_date,
                        timeout=timeout,
                        max_articles=max_articles,
                    )

                    sources = [
                        {
                            "source_type": "news_article",
                            "title": art["title"],
                            "publisher": art["publisher"],
                            "url": art["url"],
                            "published_at": art["published_at"],
                        }
                        for art in live_articles
                        if art.get("title")
                    ]

                    return ToolResult(
                        tool_name=self.name,
                        success=True,
                        data={
                            "query": query,
                            "company": target_symbol,
                            "ticker": resolved_ticker,
                            "from_date": from_date,
                            "to_date": to_date,
                            "topic": topic,
                            "article_count": len(live_articles),
                            "articles": live_articles,
                            "provider": "Finnhub Live News API",
                        },
                        sources=sources,
                        error=None,
                    )
                except (RuntimeError, ValueError) as err:
                    sanitized_err = sanitize_log_message(str(err))
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        data={"query": query, "company": target_symbol},
                        sources=[],
                        error=sanitized_err,
                    )

            # Fallback to local mock baseline data when API key is unconfigured
            mock_key = "NVIDIA" if resolved_ticker == "NVDA" else ("APPLE" if resolved_ticker == "AAPL" else target_symbol)
            if mock_key in MOCK_NEWS_DATABASE:
                mock_articles = MOCK_NEWS_DATABASE[mock_key][:max_articles]
                sources = [
                    {
                        "source_type": "news_article_mock",
                        "title": art["title"],
                        "publisher": art["publisher"],
                        "url": art["url"],
                    }
                    for art in mock_articles
                ]
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    data={
                        "query": query,
                        "company": target_symbol,
                        "ticker": resolved_ticker,
                        "from_date": from_date,
                        "to_date": to_date,
                        "topic": topic,
                        "article_count": len(mock_articles),
                        "articles": mock_articles,
                        "provider": "Mock Baseline (Finnhub Unconfigured)",
                    },
                    sources=sources,
                    error=None,
                )

            return ToolResult(
                tool_name=self.name,
                success=True,
                data={
                    "query": query,
                    "company": target_symbol,
                    "ticker": resolved_ticker,
                    "article_count": 0,
                    "articles": [],
                    "note": f"No recent news articles found for target company '{target_symbol}'.",
                },
                sources=[],
                error=None,
            )
        except httpx.TimeoutException:
            return ToolResult(
                tool_name=self.name,
                success=False,
                data={"query": query},
                sources=[],
                error=f"News API request timed out after {timeout} seconds.",
            )
        except Exception as e:
            sanitized_err = sanitize_log_message(str(e))
            return ToolResult(
                tool_name=self.name,
                success=False,
                data={"query": query},
                sources=[],
                error=f"News API request failed: {sanitized_err}",
            )
