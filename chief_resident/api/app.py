"""FastAPI application factory."""

import os
import re
import uuid
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Request


# BACKGROUND MODULE PRELOADING
# Start loading heavy modules immediately when this file is imported.
# This runs in parallel with uvicorn startup, so modules are often
# ready before the first request arrives.

_preload_thread = None
_preload_complete = threading.Event()


def _preload_heavy_modules():
    """Preload heavy modules in background during app startup.
    
    This significantly reduces the perceived startup time because:
    1. ONNX runtime import is ~1-2s
    2. tokenizers import is ~0.5s  
    3. Anthropic SDK import is ~1-2s
    
    By preloading while uvicorn is starting, these are ready sooner.
    """
    import time
    start = time.time()
    _logger = logging.getLogger(__name__)
    
    try:
        # Import ONNX runtime (heaviest dependency)
        _logger.debug("Preloading onnxruntime...")
        try:
            import onnxruntime
            _logger.debug(f"  onnxruntime loaded in {time.time()-start:.2f}s")
        except ImportError:
            pass
        
        # Import tokenizers library
        t0 = time.time()
        _logger.debug("Preloading tokenizers...")
        try:
            import tokenizers
            _logger.debug(f"  tokenizers loaded in {time.time()-t0:.2f}s")
        except ImportError:
            pass
        
        # Import numpy (used everywhere)
        t0 = time.time()
        try:
            import numpy
            _logger.debug(f"  numpy loaded in {time.time()-t0:.2f}s")
        except ImportError:
            pass
        
        # Import Anthropic SDK
        t0 = time.time()
        _logger.debug("Preloading anthropic SDK...")
        try:
            import anthropic
            _logger.debug(f"  anthropic loaded in {time.time()-t0:.2f}s")
        except ImportError:
            pass
        
        # Import OpenAI SDK
        t0 = time.time()
        try:
            import openai
            _logger.debug(f"  openai loaded in {time.time()-t0:.2f}s")
        except ImportError:
            pass
        
        _logger.info(f"Module preloading complete in {time.time()-start:.2f}s")
    except Exception as e:
        _logger.warning(f"Module preload error: {e}")
    finally:
        _preload_complete.set()


def _start_preloading():
    """Start the preloading thread if not already started."""
    global _preload_thread
    if _preload_thread is None:
        _preload_thread = threading.Thread(
            target=_preload_heavy_modules,
            daemon=True,
            name="module-preloader"
        )
        _preload_thread.start()


# Start preloading immediately on module import
_start_preloading()
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from ..config import Config
from ..core import ChiefResident
from .dependencies import set_chief_resident

logger = logging.getLogger(__name__)


# ENVIRONMENT CONFIGURATION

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

# Check if production mode
IS_PRODUCTION = os.environ.get("PROD", "").lower() in ("1", "true", "yes")


# RATE LIMITING
from .limiter import limiter as _limiter, SLOWAPI_AVAILABLE as _SLOWAPI_AVAILABLE
if _SLOWAPI_AVAILABLE:
    from .limiter import RateLimitExceeded, SlowAPIMiddleware, _rate_limit_exceeded_handler


# SECURITY MIDDLEWARE

# Maximum request body size for non-file endpoints (10MB default)
# File uploads bypass this limit and use MAX_FILE_SIZE_BYTES from constants.py (50MB)
MAX_REQUEST_BODY_SIZE = int(os.environ.get("MAX_REQUEST_SIZE_MB", "10")) * 1024 * 1024


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Limit request body size to prevent DoS attacks."""
    
    async def dispatch(self, request: Request, call_next):
        # Skip size check for file uploads (they have their own limits)
        if request.url.path.endswith("/upload"):
            return await call_next(request)
        
        # Check Content-Length header
        content_length = request.headers.get("content-length")
        if content_length:
            if int(content_length) > MAX_REQUEST_BODY_SIZE:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": f"Request body too large. Maximum size is {MAX_REQUEST_BODY_SIZE // (1024*1024)}MB"
                    }
                )
        
        return await call_next(request)


# Allowed origins for CSRF protection
ALLOWED_ORIGINS = {
    "tauri://localhost",
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8741",
    "http://127.0.0.1",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8741",
}

# Methods that modify state and need CSRF protection
STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


class CSRFProtectionMiddleware(BaseHTTPMiddleware):
    """
    CSRF protection via Origin header validation + double-submit cookie.

    Defense in depth approach:
    1. Origin header validation (primary check for browser requests)
    2. Double-submit cookie pattern (secondary check with X-CSRF-Token header)

    Rejects state-changing requests (POST/PUT/PATCH/DELETE) from
    unknown origins to prevent cross-site request forgery.
    """

    # Paths exempt from CSRF token validation (before token is set)
    CSRF_EXEMPT_PATHS = {"/api/unlock", "/api/status", "/api/health", "/api/lock"}

    async def dispatch(self, request: Request, call_next):
        # Only check state-changing methods
        if request.method not in STATE_CHANGING_METHODS:
            return await call_next(request)

        path = request.url.path

        # Skip CSRF for exempt paths (pre-auth endpoints)
        if path in self.CSRF_EXEMPT_PATHS:
            return await call_next(request)

        # Layer 1: Origin header validation
        origin = request.headers.get("origin")
        if origin is None:
            # Check Referer as fallback (some browsers don't send Origin)
            referer = request.headers.get("referer")
            if referer:
                # Extract origin from referer
                from urllib.parse import urlparse
                parsed = urlparse(referer)
                origin = f"{parsed.scheme}://{parsed.netloc}"

        # If we have an origin, validate it
        if origin:
            # Check against allowed origins
            allowed = ALLOWED_ORIGINS.copy()

            # Add any custom CORS origins from environment
            env_origins = os.environ.get("CORS_ORIGINS", "")
            if env_origins:
                allowed.update(o.strip() for o in env_origins.split(",") if o.strip())

            if origin not in allowed:
                logger.warning(f"CSRF: Rejected request from origin {origin}")
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-origin request blocked"}
                )

        # Layer 2: Double-submit cookie validation (for API requests)
        if path.startswith("/api/"):
            csrf_header = request.headers.get("X-CSRF-Token")
            csrf_cookie = request.cookies.get("csrf_token")

            # If cookie exists, header must match (defense in depth)
            if csrf_cookie:
                if not csrf_header:
                    logger.warning(f"CSRF: Missing X-CSRF-Token header for {path}")
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "CSRF token required"}
                    )
                # Constant-time comparison to prevent timing attacks
                if not secrets.compare_digest(csrf_header, csrf_cookie):
                    logger.warning(f"CSRF: Token mismatch for {path}")
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "CSRF token invalid"}
                    )

        return await call_next(request)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to all responses."""
    
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        
        # Security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        
        # CSP - restrict to self and inline for Vite dev
        # In production, this should be stricter
        if IS_PRODUCTION:
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; "
                "script-src 'self'; "
                "style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; "
                "font-src 'self'; "
                "connect-src 'self'"
            )
        
        return response


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Add unique request ID to all requests for tracing."""
    
    # Valid request ID pattern: 8 hex characters
    REQUEST_ID_PATTERN = re.compile(r'^[a-f0-9]{8}$')
    
    async def dispatch(self, request: Request, call_next):
        # Check for client-provided request ID (for request tracing)
        request_id = request.headers.get("X-Request-ID")
        
        # Validate format if provided, otherwise generate new
        if request_id and self.REQUEST_ID_PATTERN.match(request_id):
            # Use client-provided ID (validated)
            pass
        else:
            # Generate new ID (16 hex chars = 64 bits for better uniqueness)
            request_id = uuid.uuid4().hex[:16]
        
        request.state.request_id = request_id
        
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        
        return response


# APPLICATION FACTORY

# Track instance for cleanup
_cr_instance: Optional[ChiefResident] = None


def get_cors_origins() -> list[str]:
    """Get CORS origins from environment or use secure defaults."""
    env_origins = os.environ.get("CORS_ORIGINS", "")
    
    if env_origins:
        # Parse comma-separated origins from env
        return [origin.strip() for origin in env_origins.split(",") if origin.strip()]
    
    # Default: localhost only (secure for local-first deployment)
    return [
        "tauri://localhost",
        "http://localhost",
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://localhost:8741",
        "http://127.0.0.1:8741",
    ]


def create_app(config: "Config | None" = None, enable_spa: bool = True) -> FastAPI:
    """
    Create FastAPI application with security hardening.

    Args:
        config: Optional config override
        enable_spa: Enable SPA static file serving (disable for tests)

    Returns:
        FastAPI app ready to run
    """
    global _cr_instance
    from .routes import router
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse
    from .dependencies import get_chief_resident
    
    # Use provided config or create default
    app_config = config or Config()
    logger.info(f"Using data directory: {app_config.data_dir}")
    logger.info(f"Using models directory: {app_config.models_dir}")
    logger.info(f"Using dictionaries directory: {app_config.dictionaries_dir}")

    # Define lifespan as closure to capture config
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Application lifespan - init/cleanup.
        
        If ChiefResident was already injected (e.g., by tests), don't create another.
        
        Model Preloading:
        - Starts loading ML models in background immediately
        - Models load while user views vault screen / enters PIN
        - By the time unlock completes, models are often already loaded
        """
        global _cr_instance
        
        # Start model preloading immediately
        # This runs in background while user enters PIN
        logger.info("Starting model preloading...")
        ChiefResident.preload_models_async(app_config)
        
        # Check if already injected (for testing)
        try:
            existing = get_chief_resident()
            # Already set, don't overwrite (test mode)
            _cr_instance = None  # We don't own it, don't clean it up
            yield
            return
        except RuntimeError:
            # Not set, create our own
            pass
        
        _cr_instance = ChiefResident(app_config)
        set_chief_resident(_cr_instance)
        yield
        if _cr_instance:
            _cr_instance.close()
            _cr_instance = None
    
    # Disable docs in production for security
    docs_url = None if IS_PRODUCTION else "/docs"
    redoc_url = None if IS_PRODUCTION else "/redoc"
    openapi_url = None if IS_PRODUCTION else "/openapi.json"
    
    app = FastAPI(
        title="Chief Resident",
        description="PHI/PII Detection & Redaction API",
        version="2.6.0",
        lifespan=lifespan,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
    )
    # MIDDLEWARE (order matters - first added = outermost)
    # Request ID tracking (outermost - runs first)
    app.add_middleware(RequestIDMiddleware)
    
    # Request size limit (before processing)
    app.add_middleware(RequestSizeLimitMiddleware)
    
    # CSRF protection (before CORS, after size limit)
    app.add_middleware(CSRFProtectionMiddleware)
    
    # Security headers
    app.add_middleware(SecurityHeadersMiddleware)
    
    # CORS
    cors_origins = get_cors_origins()
    logger.info(f"CORS origins: {cors_origins}")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "PUT"],
        # Whitelist specific headers instead of allowing all
        allow_headers=[
            "Accept",
            "Accept-Language",
            "Content-Language",
            "Content-Type",
            "Authorization",
            "X-Request-ID",
            "X-Requested-With",
        ],
    )
    # RATE LIMITING
    if _SLOWAPI_AVAILABLE and _limiter:
        app.state.limiter = _limiter
        app.add_middleware(SlowAPIMiddleware)
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    # EXCEPTION HANDLERS
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Catch-all exception handler that returns proper JSON."""
        request_id = getattr(request.state, 'request_id', 'unknown')
        # Log full details internally for debugging
        logger.error(f"[{request_id}] Unhandled exception: {type(exc).__name__}: {exc}")
        # Return generic error to client - don't expose exception details
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )
    # ROUTES
    from .settings import router as settings_router
    
    # Mount at /api/* for production and new Vite config
    app.include_router(router, prefix="/api")
    app.include_router(settings_router, prefix="/api")
    # Also mount at root for backward compatibility
    app.include_router(router)
    app.include_router(settings_router)

    # Ensure health endpoints are exempt from rate limiting
    # This is done explicitly here after routes are included to guarantee
    # the exemption is registered regardless of import order
    if _SLOWAPI_AVAILABLE and _limiter:
        from .routes.admin import health
        exempt_name = f"{health.__module__}.{health.__name__}"
        _limiter._exempt_routes.add(exempt_name)
        logger.debug(f"Exempt routes: {_limiter._exempt_routes}")

    # STATIC FILE SERVING (production only, can be disabled for tests)
    ui_dist = Path(__file__).parent.parent.parent / "ui" / "dist"

    if enable_spa and ui_dist.exists():
        logger.info(f"Serving static files from {ui_dist}")
        
        # Serve assets directory
        assets_dir = ui_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
        
        # SPA fallback - serve index.html for non-API routes
        @app.get("/{path:path}")
        async def serve_spa(path: str):
            """Serve SPA - return index.html for all non-API, non-asset routes."""
            if path.startswith("api/"):
                raise HTTPException(404, "Not found")

            # SECURITY FIX: Prevent path traversal attacks
            # Resolve the path and verify it stays within ui_dist
            try:
                file_path = (ui_dist / path).resolve()
                ui_dist_resolved = ui_dist.resolve()

                # Check that resolved path is within ui_dist (prevent ../ traversal)
                if not file_path.is_relative_to(ui_dist_resolved):
                    logger.warning(f"Path traversal attempt blocked: {path}")
                    raise HTTPException(403, "Access denied")

            except (ValueError, OSError):
                # Invalid path (e.g., null bytes, invalid characters)
                raise HTTPException(400, "Invalid path")

            if file_path.exists() and file_path.is_file():
                return FileResponse(file_path)

            index_path = ui_dist / "index.html"
            if index_path.exists():
                return FileResponse(index_path)

            raise HTTPException(404, "Not found")

        # Re-register health endpoint AFTER SPA catch-all
        # This ensures slowapi finds the health handler (not SPA) since it returns LAST match
        from .routes.admin import health as health_handler
        app.add_api_route("/health", health_handler, methods=["GET"])
        logger.debug("Re-registered /health after SPA catch-all for rate limit exemption")
    else:
        logger.info(f"No ui/dist found at {ui_dist} - static serving disabled")
        logger.info("Run 'cd ui && npm run build' to enable production mode")

    return app


# For running directly: uvicorn chief_resident.api.app:app
app = create_app()
