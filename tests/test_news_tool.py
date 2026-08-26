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
from backend.app.tools.news_tool import NewsTool


def test_news_tool_symbol_extraction():
    """Test extracting company ticker symbol from user news query."""
    tool = NewsTool()
    assert tool.extract_company_or_ticker("What is the latest news for NVIDIA?") == "NVDA"
    assert tool.extract_company_or_ticker("Apple quarterly earnings headlines") == "AAPL"
    assert tool.extract_company_or_ticker("Microsoft CEO announcements") == "MSFT"
    assert tool.extract_company_or_ticker("General market headlines") is None


@patch("backend.app.tools.news_tool.httpx.Client")
def test_news_tool_live_fetch_mocked_success(mock_client_cls):
    """Test NewsTool live API fetching with mocked HTTP responses."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [
        {
            "category": "company",
            "datetime": 1708000000,
            "headline": "NVIDIA Launches Next-Gen AI GPU Architecture",
            "id": 78910,
            "image": "https://example.com/img.jpg",
            "related": "NVDA",
            "source": "TechCrunch",
            "summary": "NVIDIA announced revolutionary speed improvements in generative AI workloads.",
            "url": "https://example.com/news/nvidia-next-gen",
        }
    ]

    mock_client_instance = MagicMock()
    mock_client_instance.get.return_value = mock_resp
    mock_client_cls.return_value.__enter__.return_value = mock_client_instance

    with patch.object(settings, "FINNHUB_API_KEY", "test_finnhub_key_123"):
        tool = NewsTool()
        res = tool.run(query="What is the latest news for NVIDIA?", company="NVIDIA")

        assert isinstance(res, ToolResult)
        assert res.tool_name == "news"
        assert res.success is True
        assert res.data["company"] == "NVIDIA"
        assert res.data["article_count"] == 1
        
        article = res.data["articles"][0]
        assert article["title"] == "NVIDIA Launches Next-Gen AI GPU Architecture"
        assert article["publisher"] == "TechCrunch"
        assert "generative AI" in article["summary"]
        assert article["url"] == "https://example.com/news/nvidia-next-gen"
        assert len(res.sources) == 1
        assert res.sources[0]["publisher"] == "TechCrunch"
        assert res.error is None


@patch("backend.app.tools.news_tool.httpx.Client")
def test_news_tool_date_range_filtering(mock_client_cls):
    """Test NewsTool date range filter formatting."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = []

    mock_client_instance = MagicMock()
    mock_client_instance.get.return_value = mock_resp
    mock_client_cls.return_value.__enter__.return_value = mock_client_instance

    with patch.object(settings, "FINNHUB_API_KEY", "test_finnhub_key_123"):
        tool = NewsTool()
        res = tool.run(
            query="Apple headlines",
            ticker="AAPL",
            from_date="2025-01-01",
            to_date="2025-02-01",
        )

        assert isinstance(res, ToolResult)
        assert res.tool_name == "news"
        assert res.success is True
        assert res.data["from_date"] == "2025-01-01"
        assert res.data["to_date"] == "2025-02-01"

        # Verify endpoint called with date parameters
        called_url = mock_client_instance.get.call_args[0][0]
        assert "from=2025-01-01" in called_url
        assert "to=2025-02-01" in called_url


@patch("backend.app.tools.news_tool.httpx.Client")
def test_news_tool_rate_limit_handling(mock_client_cls):
    """Test NewsTool handling of HTTP 429 rate limit error."""
    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.json.return_value = {"error": "API limit reached"}

    mock_client_instance = MagicMock()
    mock_client_instance.get.return_value = mock_resp
    mock_client_cls.return_value.__enter__.return_value = mock_client_instance

    with patch.object(settings, "FINNHUB_API_KEY", "test_finnhub_key_123"):
        tool = NewsTool()
        res = tool.run(query="NVIDIA headlines", ticker="NVDA")

        assert isinstance(res, ToolResult)
        assert res.tool_name == "news"
        assert res.success is False
        assert res.error is not None
        assert "rate limit exceeded" in res.error.lower()


@patch("backend.app.tools.news_tool.httpx.Client")
def test_news_tool_timeout_handling(mock_client_cls):
    """Test NewsTool handling of HTTP timeout exception."""
    mock_client_instance = MagicMock()
    mock_client_instance.get.side_effect = httpx.TimeoutException("Connection timed out")
    mock_client_cls.return_value.__enter__.return_value = mock_client_instance

    with patch.object(settings, "FINNHUB_API_KEY", "test_finnhub_key_123"):
        tool = NewsTool()
        res = tool.run(query="Apple news", ticker="AAPL", timeout=2.0)

        assert isinstance(res, ToolResult)
        assert res.tool_name == "news"
        assert res.success is False
        assert res.error is not None
        assert "timed out" in res.error.lower()


def test_news_tool_unconfigured_fallback():
    """Test NewsTool fallback to mock baseline news when API key is unconfigured."""
    with patch.object(settings, "FINNHUB_API_KEY", ""):
        tool = NewsTool()
        res = tool.run(query="What is the latest news for Apple?", company="APPLE")

        assert isinstance(res, ToolResult)
        assert res.tool_name == "news"
        assert res.success is True
        assert res.data["company"] == "APPLE"
        assert res.data["article_count"] > 0
        assert len(res.sources) > 0
        assert res.sources[0]["source_type"] == "news_article_mock"
        assert res.error is None


def test_news_tool_secret_masking():
    """Test secret masking in NewsTool error messages."""
    with patch.object(settings, "FINNHUB_API_KEY", "secret_key_abc123xyz"):
        with patch("backend.app.tools.news_tool.NewsTool.fetch_live_finnhub_news") as mock_fetch:
            mock_fetch.side_effect = RuntimeError("Failed with key secret_key_abc123xyz")
            tool = NewsTool()
            res = tool.run(query="Apple news", ticker="AAPL")

            assert res.success is False
            assert res.error is not None
            # Verify no secret key is exposed in error response
            assert "secret_key_abc123xyz" not in res.error
