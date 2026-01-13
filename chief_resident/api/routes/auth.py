"""Authentication routes."""

import os
import time
import logging
from fastapi import APIRouter, Depends, HTTPException, Request

from ...core import ChiefResident
from ...constants import UNLOCK_RATE_LIMIT, UNLOCK_RATE_WINDOW_SECONDS
from ..dependencies import get_chief_resident, require_unlocked
from .schemas import UnlockRequest, UnlockResponse, StatusResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["auth"])

# In-memory rate limit tracker for unlock attempts
_unlock_attempts: dict = {}
_last_cleanup = time.time()

# Limits to prevent memory exhaustion
_MAX_TRACKED_IPS = 10000
_CLEANUP_INTERVAL = 300  # 5 minutes

# Environment variable to trust proxy headers
_TRUST_PROXY = os.environ.get("TRUST_PROXY", "").lower() in ("1", "true", "yes")
_TRUSTED_PROXIES = set(
    p.strip() for p in os.environ.get("TRUSTED_PROXY_IPS", "").split(",") if p.strip()
)


def _get_client_ip(request: Request) -> str:
    """Get client IP address securely."""
    direct_ip = request.client.host if request.client else "unknown"

    if _TRUST_PROXY and direct_ip in _TRUSTED_PROXIES:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()
            if client_ip:
                return client_ip

    return direct_ip


def _cleanup_expired_entries(tracker: dict, window: int) -> None:
    """Remove expired entries from rate limit tracker."""
    global _last_cleanup
    current_time = time.time()

    # Only cleanup periodically to avoid overhead
    if current_time - _last_cleanup < _CLEANUP_INTERVAL:
        return

    _last_cleanup = current_time
    expired = [
        ip for ip, (_, first_time) in tracker.items()
        if current_time - first_time > window
    ]
    for ip in expired:
        del tracker[ip]

    if expired:
        logger.debug(f"Cleaned up {len(expired)} expired rate limit entries")


def _check_unlock_rate_limit(request: Request) -> None:
    """Check rate limit for unlock endpoint."""
    # Periodic cleanup to prevent memory growth
    _cleanup_expired_entries(_unlock_attempts, UNLOCK_RATE_WINDOW_SECONDS)

    client_ip = _get_client_ip(request)
    current_time = time.time()

    # Prevent memory exhaustion from too many tracked IPs
    if len(_unlock_attempts) >= _MAX_TRACKED_IPS and client_ip not in _unlock_attempts:
        logger.warning(f"Rate limit tracker full ({_MAX_TRACKED_IPS} IPs), rejecting new IP")
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable due to high load"
        )

    if client_ip in _unlock_attempts:
        count, first_time = _unlock_attempts[client_ip]

        if current_time - first_time > UNLOCK_RATE_WINDOW_SECONDS:
            _unlock_attempts[client_ip] = (1, current_time)
        else:
            if count >= UNLOCK_RATE_LIMIT:
                remaining = int(UNLOCK_RATE_WINDOW_SECONDS - (current_time - first_time))
                logger.warning(f"Rate limit exceeded for unlock from {client_ip}")
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many unlock attempts. Try again in {remaining} seconds.",
                    headers={"Retry-After": str(remaining)}
                )
            _unlock_attempts[client_ip] = (count + 1, first_time)
    else:
        _unlock_attempts[client_ip] = (1, current_time)


@router.post("/unlock", response_model=UnlockResponse)
def unlock(
    req: UnlockRequest, 
    request: Request,
    cr: ChiefResident = Depends(get_chief_resident)
):
    """Unlock session with PIN."""
    _check_unlock_rate_limit(request)
    
    try:
        success = cr.unlock(req.pin)
        return UnlockResponse(success=success)
    except Exception as e:
        return UnlockResponse(success=False, error=str(e))


@router.post("/lock")
def lock(cr: ChiefResident = Depends(get_chief_resident)):
    """Lock session, clear DEK from memory."""
    cr.lock()
    return {"success": True}


@router.post("/keepalive")
def keepalive(cr: ChiefResident = Depends(require_unlocked)):
    """Update session activity to prevent timeout."""
    cr._session_timeout.touch()
    return {
        "success": True,
        "timeout_remaining": cr.get_timeout_remaining(),
    }


@router.get("/status", response_model=StatusResponse)
def status(cr: ChiefResident = Depends(get_chief_resident)):
    """Get session status."""
    return StatusResponse(
        initialized=cr.has_keys_stored,
        unlocked=cr.is_unlocked,
        timeout_remaining=cr.get_timeout_remaining() if cr.is_unlocked else None,
        tokens_count=cr.get_token_count(),
        review_pending=cr.get_review_count(),
        models_ready=cr.is_models_ready() if cr.is_unlocked else True,
        models_loading=cr.is_models_loading() if cr.is_unlocked else False,
        preload_complete=ChiefResident.is_preload_complete(),
        is_new_vault=cr.is_new_vault,
        vault_needs_upgrade=cr.vault_needs_upgrade,
    )


@router.get("/providers")
def list_providers(cr: ChiefResident = Depends(require_unlocked)):
    """List available LLM providers and their models."""
    return {
        "available": cr.list_llm_providers(),
        "models": cr.list_llm_models(),
    }
