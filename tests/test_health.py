import sys
from pathlib import Path

# Add project root directory to sys.path to guarantee import resolution
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_health_check():
    """Test that health check endpoint returns 200 OK, healthy status, and masked config status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "financial-trading-agent"
    assert data["version"] == "0.1.0"
    assert "config_status" in data
    assert "gemini_ready" in data["config_status"]
    assert "supabase_ready" in data["config_status"]


def test_root_endpoint():
    """Test root endpoint returns 200 OK and navigation hints."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert data["health"] == "/health"
