import sys
from pathlib import Path

# Add project root directory to sys.path to guarantee module import resolution
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI
from backend.app.api.health import router as health_router
from backend.app.api.retrieval import router as retrieval_router
from backend.app.config.settings import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Backend API for Financial Research and Trading Assistant",
)

# Register routers
app.include_router(health_router)
app.include_router(retrieval_router)


@app.get("/")
def root():
    """Root endpoint providing basic API information and navigation hints."""
    return {
        "message": "Welcome to Financial Research and Trading Assistant API",
        "docs": "/docs",
        "health": "/health",
    }
