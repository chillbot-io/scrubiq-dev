"""Review and audit routes."""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, Query

from ...core import ChiefResident
from ...constants import MAX_PAGINATION_LIMIT
from ..dependencies import require_unlocked
from .schemas import ReviewItem, AuditEntry, AuditVerifyResponse

router = APIRouter(tags=["reviews"])


@router.get("/reviews", response_model=List[ReviewItem])
def list_reviews(cr: ChiefResident = Depends(require_unlocked)):
    """List pending human review items."""
    return [ReviewItem(**r) for r in cr.get_pending_reviews()]


@router.post("/reviews/{item_id}/approve")
def approve_review(item_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Approve a detection (keep as PHI)."""
    success = cr.approve_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")
    return {"success": True}


@router.post("/reviews/{item_id}/reject")
def reject_review(item_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Reject a detection (false positive)."""
    success = cr.reject_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")
    return {"success": True}


@router.get("/audits", response_model=List[AuditEntry])
def list_audits(
    limit: int = Query(default=100, ge=1, le=MAX_PAGINATION_LIMIT),
    cr: ChiefResident = Depends(require_unlocked),
):
    """List recent audit entries."""
    return [AuditEntry(**e) for e in cr.get_audit_entries(limit=limit)]


@router.get("/audits/verify", response_model=AuditVerifyResponse)
def verify_audits(cr: ChiefResident = Depends(require_unlocked)):
    """Verify audit log integrity."""
    valid, error = cr.verify_audit_chain()
    return AuditVerifyResponse(valid=valid, error=error)
