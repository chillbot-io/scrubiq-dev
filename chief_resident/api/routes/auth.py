"""Authentication routes."""

import logging
import secrets
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ...core import ChiefResident
from ...constants import UNLOCK_RATE_LIMIT, UNLOCK_RATE_WINDOW_SECONDS
from ...rate_limiter import check_rate_limit, reset_rate_limit
from ..dependencies import get_chief_resident, require_unlocked
from .schemas import UnlockRequest, UnlockResponse, StatusResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["auth"])

# CSRF token settings
CSRF_TOKEN_BYTES = 32  # 256 bits of entropy


@router.post("/unlock")
def unlock(
    req: UnlockRequest,
    request: Request,
    cr: ChiefResident = Depends(get_chief_resident)
):
    """Unlock session with PIN."""
    # Use persistent rate limiter (survives server restarts)
    check_rate_limit(
        request,
        action="unlock",
        limit=UNLOCK_RATE_LIMIT,
        window_seconds=UNLOCK_RATE_WINDOW_SECONDS,
    )

    try:
        success = cr.unlock(req.pin)
        if success:
            # Reset rate limit on successful unlock
            reset_rate_limit(request, action="unlock")

            # Generate and set CSRF token cookie for double-submit protection
            csrf_token = secrets.token_urlsafe(CSRF_TOKEN_BYTES)
            response = JSONResponse(content={"success": True, "csrf_token": csrf_token})
            response.set_cookie(
                key="csrf_token",
                value=csrf_token,
                httponly=False,  # Must be readable by JavaScript
                samesite="strict",  # Prevent cross-site requests
                secure=False,  # Set True in production with HTTPS
                max_age=86400,  # 24 hours
            )
            return response

        return UnlockResponse(success=False)
    except Exception as e:
        # Log full error internally but don't expose details to client
        logger.error(f"Unlock failed: {type(e).__name__}: {e}")
        return UnlockResponse(success=False, error="Authentication failed")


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
