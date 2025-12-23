"""FastAPI application factory."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..config import Config
from ..core import ChiefResident
from .dependencies import set_chief_resident

logger = logging.getLogger(__name__)


def load_dotenv():
    """Load .env file from project directory or home directory."""
    # Try multiple locations
    search_paths = [
        Path.cwd() / ".env",  # Current directory
        Path.home() / ".chief_resident" / ".env",  # Home config dir
        Path(__file__).parent.parent.parent / ".env",  # Project root
    ]
    
    for env_path in search_paths:
        if env_path.exists():
            logger.info(f"Loading environment from {env_path}")
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, _, value = line.partition('=')
                        key = key.strip()
                        value = value.strip().strip('"').strip("'")
                        if key and key not in os.environ:
                            os.environ[key] = value
            return True
    return False


# Load .env on module import
load_dotenv()

# M3 FIX: Rate limiting
# Try to import slowapi, fall back to no-op if not installed
_limiter = None
_SLOWAPI_AVAILABLE = False

try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    
    _limiter = Limiter(key_func=get_remote_address, default_limits=["100/minute"])
    _SLOWAPI_AVAILABLE = True
    logger.info("Rate limiting enabled via slowapi")
except ImportError:
    logger.warning(
        "slowapi not installed - rate limiting disabled. "
        "Install with: pip install slowapi"
    )


# Track instance for cleanup
_cr_instance: ChiefResident = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - init/cleanup."""
    global _cr_instance
    config = Config()
    _cr_instance = ChiefResident(config)
    set_chief_resident(_cr_instance)
    yield
    if _cr_instance:
        _cr_instance.close()


def create_app(config: "Config | None" = None) -> FastAPI:
    """
    Create FastAPI application.
    
    Args:
        config: Optional config override
    
    Returns:
        FastAPI app ready to run
    """
    # Import router here to avoid circular import
    from .routes import router
    
    app = FastAPI(
        title="Chief Resident",
        description="PHI/PII Detection & Redaction API",
        version="2.6.0",  # Version bump
        lifespan=lifespan,
    )

    # M3 FIX: Add rate limiting if slowapi available
    if _SLOWAPI_AVAILABLE and _limiter:
        app.state.limiter = _limiter
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # CORS for Tauri webview - restrict to local origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "tauri://localhost",
            "http://localhost",
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    # Include routes
    app.include_router(router)

    return app


# For running directly: uvicorn chief_resident.api.app:app
app = create_app()
