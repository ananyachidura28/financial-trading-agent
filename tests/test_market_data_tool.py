import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import httpx
import pytest

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.config.settings import settings
from backend.app.tools.base import ToolResult
from backend.app.tools.market_data_tool import MarketDataTool, KNOWN_TICKERS


def test_market_data_symbol_extraction():
    """Test extracting ticker symbols from financial queries."""
    tool = MarketDataTool()
    assert tool.extract_symbol("What is NVDA stock price?") == "NVDA"
    assert tool.extract_symbol("Tell me the price of Apple") == "AAPL"
    assert tool.extract_symbol("How is Microsoft trading today?") == "MSFT"
    assert tool.extract_symbol("AAPL share quote") == "AAPL"
    assert tool.extract_symbol("Unknown company metrics") is None


@patch("backend.app.tools.market_data_tool.httpx.Client")
def test_market_data_live_fetch_mocked_success(mock_client_cls):
    """Test MarketDataTool live API fetching with mocked HTTP responses."""
    # Mock httpx response objects
    mock_quote_resp = MagicMock()
    mock_quote_resp.status_code = 200
    mock_quote_resp.json.return_value = {
        "c": 135.50,
        "d": 3.20,
        "dp": 2.42,
        "h": 136.00,
        "l": 132.10,
        "o": 133.00,
        "pc": 132.30,
    }

    mock_prof_resp = MagicMock()
    mock_prof_resp.status_code = 200
    mock_prof_resp.json.return_value = {
        "name": "NVIDIA Corporation",
        "marketCapitalization": 3320000.0,
        "currency": "USD",
    }

    mock_client_instance = MagicMock()
    mock_client_instance.get.side_effect = [mock_quote_resp, mock_prof_resp]
    mock_client_cls.return_value.__enter__.return_value = mock_client_instance

    with patch.object(settings, "FINNHUB_API_KEY", "test_finnhub_key_123"):
        tool = MarketDataTool()
        res = tool.run(query="What is NVDA stock price?", symbol="NVDA")

        assert isinstance(res, ToolResult)
        assert res.tool_name == "market_data"
        assert res.success is True
        assert res.data["symbol"] == "NVDA"
        assert res.data["price"] == 135.50
        assert res.data["change"] == 3.20
        assert res.data["company_name"] == "NVIDIA Corporation"
        assert res.data["provider"] == "Finnhub Live API"
        assert len(res.sources) == 1
        assert res.sources[0]["provider"] == "Finnhub Stock API"
        assert res.error is None


@patch("backend.app.tools.market_data_tool.httpx.Client")
def test_market_data_rate_limit_handling(mock_client_cls):
    """Test MarketDataTool handling of HTTP 429 rate limit errors."""
    mock_quote_resp = MagicMock()
    mock_quote_resp.status_code = 429
    mock_quote_resp.json.return_value = {"error": "API limit reached"}

    mock_client_instance = MagicMock()
    mock_client_instance.get.return_value = mock_quote_resp
    mock_client_cls.return_value.__enter__.return_value = mock_client_instance

    with patch.object(settings, "FINNHUB_API_KEY", "test_finnhub_key_123"):
        tool = MarketDataTool()
        res = tool.run(symbol="AAPL", query="AAPL price")

        assert isinstance(res, ToolResult)
        assert res.tool_name == "market_data"
        assert res.success is False
        assert res.error is not None
        assert "rate limit exceeded" in res.error.lower()


@patch("backend.app.tools.market_data_tool.httpx.Client")
def test_market_data_timeout_handling(mock_client_cls):
    """Test MarketDataTool handling of HTTP timeout exceptions."""
    mock_client_instance = MagicMock()
    mock_client_instance.get.side_effect = httpx.TimeoutException("Request timed out")
    mock_client_cls.return_value.__enter__.return_value = mock_client_instance

    with patch.object(settings, "FINNHUB_API_KEY", "test_finnhub_key_123"):
        tool = MarketDataTool()
        res = tool.run(symbol="MSFT", query="MSFT price", timeout=2.0)

        assert isinstance(res, ToolResult)
        assert res.tool_name == "market_data"
        assert res.success is False
        assert res.error is not None
        assert "timed out" in res.error.lower()


def test_market_data_unconfigured_fallback():
    """Test MarketDataTool fallback to mock baseline when Finnhub API key is unconfigured."""
    with patch.object(settings, "FINNHUB_API_KEY", ""):
        tool = MarketDataTool()
        res = tool.run(query="What is NVDA price?")

        assert isinstance(res, ToolResult)
        assert res.tool_name == "market_data"
        assert res.success is True
        assert res.data["symbol"] == "NVDA"
        assert "NVIDIA" in res.data["company_name"]
        assert len(res.sources) == 1
        assert res.sources[0]["source_type"] == "market_data_mock"
        assert res.error is None
