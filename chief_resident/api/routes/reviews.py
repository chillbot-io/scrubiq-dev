"""Review and audit routes."""

import os
import time
import logging
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request

from ...core import ChiefResident
from ...constants import API_RATE_WINDOW_SECONDS, MAX_PAGINATION_LIMIT
from ..dependencies import require_unlocked
from .schemas import ReviewItem, AuditEntry, AuditVerifyResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["reviews"])

# Rate limiting for audit endpoints
_audit_attempts: dict = {}
_last_cleanup = time.time()
_MAX_TRACKED_IPS = 10000
_CLEANUP_INTERVAL = 300
_AUDIT_RATE_LIMIT = 30  # Max audit requests per window

# Proxy handling
_TRUST_PROXY = os.environ.get("TRUST_PROXY", "").lower() in ("1", "true", "yes")
_TRUSTED_PROXIES = set(
    p.strip() for p in os.environ.get("TRUSTED_PROXY_IPS", "").split(",") if p.strip()
)


def _get_client_ip(request: Request) -> str:
    """Get client IP address securely (with proxy support)."""
    direct_ip = request.client.host if request.client else "unknown"
    if _TRUST_PROXY and direct_ip in _TRUSTED_PROXIES:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()
            if client_ip:
                return client_ip
    return direct_ip


def _check_audit_rate_limit(request: Request) -> None:
    """Check rate limit for audit endpoints."""
    global _last_cleanup
    current_time = time.time()

    # Cleanup expired entries
    if current_time - _last_cleanup > _CLEANUP_INTERVAL:
        _last_cleanup = current_time
        expired = [ip for ip, (_, first_time) in _audit_attempts.items()
                   if current_time - first_time > API_RATE_WINDOW_SECONDS]
        for ip in expired:
            del _audit_attempts[ip]

    client_ip = _get_client_ip(request)

    if len(_audit_attempts) >= _MAX_TRACKED_IPS and client_ip not in _audit_attempts:
        raise HTTPException(503, "Service temporarily unavailable")

    if client_ip in _audit_attempts:
        count, first_time = _audit_attempts[client_ip]
        if current_time - first_time > API_RATE_WINDOW_SECONDS:
            _audit_attempts[client_ip] = (1, current_time)
        elif count >= _AUDIT_RATE_LIMIT:
            remaining = int(API_RATE_WINDOW_SECONDS - (current_time - first_time))
            raise HTTPException(429, f"Too many requests. Try again in {remaining} seconds.",
                                headers={"Retry-After": str(remaining)})
        else:
            _audit_attempts[client_ip] = (count + 1, first_time)
    else:
        _audit_attempts[client_ip] = (1, current_time)


@router.get("/reviews", response_model=List[ReviewItem])
def list_reviews(cr: ChiefResident = Depends(require_unlocked)):
    """List pending human review items."""
    return [ReviewItem(**r) for r in cr.get_pending_reviews()]


@router.post("/reviews/{item_id}/approve")
def approve_review(
    item_id: str = Path(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$"),
    cr: ChiefResident = Depends(require_unlocked)
):
    """Approve a detection (keep as PHI)."""
    success = cr.approve_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")
    return {"success": True}


@router.post("/reviews/{item_id}/reject")
def reject_review(
    item_id: str = Path(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$"),
    cr: ChiefResident = Depends(require_unlocked)
):
    """Reject a detection (false positive)."""
    success = cr.reject_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")
    return {"success": True}


@router.get("/audits", response_model=List[AuditEntry])
def list_audits(
    request: Request,
    limit: int = Query(default=100, ge=1, le=MAX_PAGINATION_LIMIT),
    cr: ChiefResident = Depends(require_unlocked),
):
    """List recent audit entries."""
    _check_audit_rate_limit(request)
    return [AuditEntry(**e) for e in cr.get_audit_entries(limit=limit)]


@router.get("/audits/verify", response_model=AuditVerifyResponse)
def verify_audits(cr: ChiefResident = Depends(require_unlocked)):
    """Verify audit log integrity."""
    valid, error = cr.verify_audit_chain()
    return AuditVerifyResponse(valid=valid, error=error)
