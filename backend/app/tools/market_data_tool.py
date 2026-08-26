import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional
import httpx

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.tools.base import BaseTool, ToolResult
from backend.app.rag.errors import sanitize_log_message


# Ticker map for common financial entities
KNOWN_TICKERS = {
    "NVIDIA": "NVDA",
    "NVDA": "NVDA",
    "APPLE": "AAPL",
    "AAPL": "AAPL",
    "MICROSOFT": "MSFT",
    "MSFT": "MSFT",
    "GOOGLE": "GOOGL",
    "GOOGL": "GOOGL",
    "ALPHABET": "GOOGL",
    "TESLA": "TSLA",
    "TSLA": "TSLA",
}

# Fallback baseline market data for unconfigured testing environment
MOCK_MARKET_DATABASE: Dict[str, Dict[str, Any]] = {
    "NVDA": {
        "symbol": "NVDA",
        "company_name": "NVIDIA Corporation",
        "price": 128.50,
        "currency": "USD",
        "change": 2.45,
        "percent_change": 1.94,
        "day_high": 130.10,
        "day_low": 126.80,
        "open_price": 127.20,
        "previous_close": 126.05,
        "market_cap": "3.15T",
        "pe_ratio": 45.2,
        "volume": "42.5M",
        "provider": "Mock Baseline (Finnhub Unconfigured)",
    },
    "AAPL": {
        "symbol": "AAPL",
        "company_name": "Apple Inc.",
        "price": 224.23,
        "currency": "USD",
        "change": -1.15,
        "percent_change": -0.51,
        "day_high": 226.50,
        "day_low": 223.10,
        "open_price": 225.80,
        "previous_close": 225.38,
        "market_cap": "3.42T",
        "pe_ratio": 33.8,
        "volume": "48.1M",
        "provider": "Mock Baseline (Finnhub Unconfigured)",
    },
    "MSFT": {
        "symbol": "MSFT",
        "company_name": "Microsoft Corporation",
        "price": 415.75,
        "currency": "USD",
        "change": 3.80,
        "percent_change": 0.92,
        "day_high": 418.20,
        "day_low": 412.50,
        "open_price": 413.00,
        "previous_close": 411.95,
        "market_cap": "3.09T",
        "pe_ratio": 35.1,
        "volume": "18.9M",
        "provider": "Mock Baseline (Finnhub Unconfigured)",
    },
}


class MarketDataTool(BaseTool):
    """
    Provider-independent research tool for stock prices, quotes, and market metrics.
    Integrates with Finnhub Stock API when configured, with fallback to local mock data.
    """
    name: str = "market_data"
    description: str = (
        "Retrieve market data, real-time stock quote, daily change, high/low prices, "
        "market cap, and metrics for a specified ticker symbol or company."
    )

    def extract_symbol(self, query: str) -> Optional[str]:
        """Extract stock ticker symbol or company name from user query."""
        clean_q = query.upper()
        
        # Check direct ticker/company map
        for key, ticker in KNOWN_TICKERS.items():
            if re.search(rf"\b{re.escape(key)}\b", clean_q):
                return ticker

        # Check explicit uppercase 2-5 letter ticker format
        match = re.search(r"\b([A-Z]{2,5})\b", clean_q)
        if match:
            potential_ticker = match.group(1)
            if potential_ticker in KNOWN_TICKERS or potential_ticker in MOCK_MARKET_DATABASE:
                return potential_ticker

        return None

    def fetch_live_finnhub_data(self, symbol: str, timeout: float = 5.0) -> Dict[str, Any]:
        """
        Fetch real-time stock quote and company profile from Finnhub API.
        Handles HTTP timeouts, rate limits (429), and response formatting.
        """
        api_key = settings.FINNHUB_API_KEY.strip()
        base_url = "https://finnhub.io/api/v1"

        quote_url = f"{base_url}/quote?symbol={symbol}&token={api_key}"
        profile_url = f"{base_url}/stock/profile2?symbol={symbol}&token={api_key}"

        with httpx.Client(timeout=timeout) as client:
            # 1. Fetch stock quote
            quote_resp = client.get(quote_url)
            
            if quote_resp.status_code == 429:
                raise RuntimeError("Finnhub API rate limit exceeded (HTTP 429). Please wait before retrying.")
            if quote_resp.status_code in (401, 403):
                raise RuntimeError("Finnhub API authentication failed. Please check your FINNHUB_API_KEY.")
            if quote_resp.status_code != 200:
                raise RuntimeError(f"Finnhub API returned HTTP status {quote_resp.status_code}.")

            quote_json = quote_resp.json()

            # Verify valid quote data returned
            price = quote_json.get("c", 0.0)
            if price == 0 and quote_json.get("pc", 0) == 0:
                raise ValueError(f"No active stock quote data found for symbol '{symbol}'.")

            # 2. Fetch company profile
            profile_name = symbol
            market_cap = "N/A"
            currency = "USD"

            try:
                prof_resp = client.get(profile_url)
                if prof_resp.status_code == 200:
                    prof_json = prof_resp.json()
                    profile_name = prof_json.get("name", symbol)
                    cap_val = prof_json.get("marketCapitalization")
                    if cap_val:
                        market_cap = f"${cap_val:,.2f}M" if cap_val < 1000 else f"${cap_val / 1000:,.2f}B"
                    currency = prof_json.get("currency", "USD")
            except Exception:
                pass  # Gracefully fall back to quote data if profile lookup fails

            return {
                "symbol": symbol,
                "company_name": profile_name,
                "price": round(price, 2),
                "currency": currency,
                "change": round(quote_json.get("d", 0.0), 2),
                "percent_change": round(quote_json.get("dp", 0.0), 2),
                "day_high": round(quote_json.get("h", 0.0), 2),
                "day_low": round(quote_json.get("l", 0.0), 2),
                "open_price": round(quote_json.get("o", 0.0), 2),
                "previous_close": round(quote_json.get("pc", 0.0), 2),
                "market_cap": market_cap,
                "provider": "Finnhub Live API",
            }

    def run(
        self,
        query: str,
        symbol: Optional[str] = None,
        data_type: Optional[str] = None,
        timeout: float = 5.0,
        **kwargs: Any,
    ) -> ToolResult:
        """
        Execute market data retrieval for requested symbol or query string.
        """
        try:
            target_symbol = symbol or kwargs.get("ticker") or self.extract_symbol(query)

            if not target_symbol:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    data={"query": query},
                    sources=[],
                    error="Unable to identify a valid stock ticker or company symbol in query.",
                )

            target_symbol = target_symbol.upper()

            # Execute live API lookup if Finnhub is configured
            if settings.is_finnhub_configured():
                try:
                    live_data = self.fetch_live_finnhub_data(symbol=target_symbol, timeout=timeout)
                    return ToolResult(
                        tool_name=self.name,
                        success=True,
                        data={
                            "query": query,
                            "requested_data_type": data_type or "quote",
                            **live_data,
                        },
                        sources=[
                            {
                                "source_type": "market_data_api",
                                "provider": "Finnhub Stock API",
                                "symbol": target_symbol,
                                "endpoint": "quote/profile2",
                            }
                        ],
                        error=None,
                    )
                except (RuntimeError, ValueError) as err:
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        data={"query": query, "symbol": target_symbol},
                        sources=[],
                        error=str(err),
                    )

            # Fallback to local mock baseline data when API key is unconfigured
            if target_symbol in MOCK_MARKET_DATABASE:
                mock_payload = MOCK_MARKET_DATABASE[target_symbol]
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    data={
                        "query": query,
                        "requested_data_type": data_type or "quote",
                        **mock_payload,
                    },
                    sources=[
                        {
                            "source_type": "market_data_mock",
                            "provider": "Mock Baseline (Finnhub Unconfigured)",
                            "symbol": target_symbol,
                        }
                    ],
                    error=None,
                )

            return ToolResult(
                tool_name=self.name,
                success=False,
                data={"query": query, "symbol": target_symbol},
                sources=[],
                error=f"No market data available for ticker '{target_symbol}' (Finnhub API key unconfigured).",
            )
        except httpx.TimeoutException:
            return ToolResult(
                tool_name=self.name,
                success=False,
                data={"query": query},
                sources=[],
                error=f"Market data request timed out after {timeout} seconds.",
            )
        except Exception as e:
            sanitized_err = sanitize_log_message(str(e))
            return ToolResult(
                tool_name=self.name,
                success=False,
                data={"query": query},
                sources=[],
                error=f"Market data request failed: {sanitized_err}",
            )
