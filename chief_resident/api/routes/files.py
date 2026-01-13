"""File upload routes."""

import logging
import os
import time
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request, Query
from fastapi.responses import Response

from ...core import ChiefResident
from ...constants import UPLOAD_RATE_LIMIT, API_RATE_WINDOW_SECONDS, MAX_FILE_SIZE_BYTES
from ..dependencies import require_unlocked
from .schemas import (
    UploadResponse, UploadStatusResponse, UploadResultResponse, SpanInfo,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["files"])

# Rate limit tracker for uploads (per IP)
_upload_attempts: dict = {}
_last_cleanup = time.time()

# Limits to prevent memory exhaustion
_MAX_TRACKED_IPS = 10000
_CLEANUP_INTERVAL = 300  # 5 minutes

# Environment variable to trust proxy headers (shared with auth.py)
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


def _cleanup_expired_entries() -> None:
    """Remove expired entries from rate limit tracker."""
    global _last_cleanup
    current_time = time.time()

    if current_time - _last_cleanup < _CLEANUP_INTERVAL:
        return

    _last_cleanup = current_time
    expired = [
        ip for ip, (_, first_time) in _upload_attempts.items()
        if current_time - first_time > API_RATE_WINDOW_SECONDS
    ]
    for ip in expired:
        del _upload_attempts[ip]


def _check_upload_rate_limit(request: Request) -> None:
    """Check rate limit for upload endpoint."""
    _cleanup_expired_entries()

    client_ip = _get_client_ip(request)  # SECURITY: Use proxy-aware IP extraction
    current_time = time.time()

    # Prevent memory exhaustion
    if len(_upload_attempts) >= _MAX_TRACKED_IPS and client_ip not in _upload_attempts:
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable due to high load"
        )

    if client_ip in _upload_attempts:
        count, first_time = _upload_attempts[client_ip]

        if current_time - first_time > API_RATE_WINDOW_SECONDS:
            _upload_attempts[client_ip] = (1, current_time)
        else:
            if count >= UPLOAD_RATE_LIMIT:
                remaining = int(API_RATE_WINDOW_SECONDS - (current_time - first_time))
                logger.warning(f"Rate limit exceeded for upload from {client_ip}")
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many upload requests. Try again in {remaining} seconds.",
                    headers={"Retry-After": str(remaining)}
                )
            _upload_attempts[client_ip] = (count + 1, first_time)
    else:
        _upload_attempts[client_ip] = (1, current_time)


@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    conversation_id: Optional[str] = None,
    cr: ChiefResident = Depends(require_unlocked),
):
    """Upload a file for processing."""
    _check_upload_rate_limit(request)
    from ...files.validators import validate_file, FileValidationError, sanitize_filename

    # SECURITY: Check Content-Length header BEFORE reading file to prevent OOM
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            size = int(content_length)
            if size > MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum size is {MAX_FILE_SIZE_BYTES // (1024*1024)}MB"
                )
        except ValueError:
            pass  # Invalid Content-Length, will be caught by validate_file

    content = await file.read()
    safe_filename = sanitize_filename(file.filename or "unknown")
    
    try:
        validate_file(
            filename=safe_filename,
            content_type=file.content_type,
            size_bytes=len(content),
        )
    except FileValidationError as e:
        raise HTTPException(400, str(e))
    
    try:
        job_id = cr.process_file_async(
            content=content,
            filename=safe_filename,
            content_type=file.content_type,
            conversation_id=conversation_id,
        )
    except RuntimeError as e:
        error_msg = str(e)
        if "MODELS_LOADING" in error_msg:
            raise HTTPException(503, "File processing is initializing. Please wait a moment and try again.")
        elif "not initialized" in error_msg:
            raise HTTPException(503, "File processor not available. Please restart the application.")
        else:
            raise HTTPException(500, f"File processing error: {error_msg}")
    
    return UploadResponse(job_id=job_id, filename=safe_filename, status="queued")


@router.get("/uploads/{job_id}", response_model=UploadStatusResponse)
def get_upload_status(job_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Get upload processing status."""
    job = cr.get_upload_job(job_id)
    if not job:
        raise HTTPException(404, "Upload not found")
    
    return UploadStatusResponse(
        job_id=job["job_id"],
        filename=job["filename"],
        status=job["status"],
        progress=job["progress"],
        pages_total=job.get("pages_total"),
        pages_processed=job.get("pages_processed"),
        phi_count=job.get("phi_count"),
        error=job.get("error"),
    )


@router.get("/uploads/{job_id}/result", response_model=UploadResultResponse)
def get_upload_result(job_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Get completed upload results including redacted text and spans."""
    result = cr.get_upload_result(job_id)
    if not result:
        raise HTTPException(404, "Upload not found or not complete")
    
    return UploadResultResponse(
        job_id=result["job_id"],
        filename=result["filename"],
        redacted_text=result["redacted_text"],
        spans=[SpanInfo(
            start=s["start"],
            end=s["end"],
            text=s.get("text", ""),
            entity_type=s["entity_type"],
            confidence=s["confidence"],
            detector=s["detector"],
            token=s.get("token"),
        ) for s in result["spans"]],
        pages=result.get("pages", 1),
        processing_time_ms=result.get("processing_time_ms", 0),
        ocr_confidence=result.get("ocr_confidence"),
        has_redacted_image=result.get("has_redacted_image", False),
    )


@router.get("/uploads/{job_id}/image")
def download_redacted_image(job_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Download redacted image for completed upload."""
    result = cr.get_redacted_image(job_id)
    if not result:
        raise HTTPException(404, "No redacted image available")
    
    image_bytes, filename, content_type = result
    return Response(
        content=image_bytes,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="redacted_{filename}"'}
    )


@router.get("/uploads/{job_id}/pdf")
def download_redacted_pdf(job_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Download redacted PDF for completed upload."""
    result = cr.get_redacted_image(job_id)
    if not result:
        raise HTTPException(404, "No redacted file available")
    
    file_bytes, filename, content_type = result
    
    if content_type == "application/pdf":
        return Response(
            content=file_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="redacted_{filename}"'}
        )
    else:
        return Response(
            content=file_bytes,
            media_type=content_type,
            headers={"Content-Disposition": f'inline; filename="redacted_{filename}"'}
        )


@router.get("/uploads")
def list_uploads(
    conversation_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500, description="Maximum number of results"),
    cr: ChiefResident = Depends(require_unlocked),
):
    """List upload jobs."""
    return cr.list_upload_jobs(conversation_id=conversation_id, limit=limit)
