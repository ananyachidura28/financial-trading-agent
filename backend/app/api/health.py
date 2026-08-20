from fastapi import APIRouter
from backend.app.config.settings import settings

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check():
    """Minimal health-check endpoint verifying backend status and masked configuration state."""
    return {
        "status": "healthy",
        "service": "financial-trading-agent",
        "version": "0.1.0",
        "config_status": settings.get_masked_status(),
    }
