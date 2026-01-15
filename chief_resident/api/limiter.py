"""
Slowapi rate limiter configuration.

Exports the limiter instance for use in routes that need exemption
or custom limits.
"""

import logging

logger = logging.getLogger(__name__)

# Limiter instance - initialized if slowapi is available
limiter = None
SLOWAPI_AVAILABLE = False

try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    from slowapi.middleware import SlowAPIMiddleware

    limiter = Limiter(
        key_func=get_remote_address,
        default_limits=["100/minute"],
        headers_enabled=True,
    )
    SLOWAPI_AVAILABLE = True
    logger.info("Rate limiting enabled via slowapi")
except ImportError:
    logger.warning(
        "slowapi not installed - rate limiting disabled. "
        "Install with: pip install slowapi"
    )

# Re-export for convenience
if SLOWAPI_AVAILABLE:
    from slowapi.errors import RateLimitExceeded
    from slowapi.middleware import SlowAPIMiddleware
    from slowapi import _rate_limit_exceeded_handler
