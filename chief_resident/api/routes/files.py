"""File upload routes."""

import logging
import os
import time
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, Request
from fastapi.responses import Response

from ...core import ChiefResident
from ...constants import MAX_PAGINATION_LIMIT
from ...rate_limiter import check_rate_limit
from ..dependencies import require_unlocked
from .schemas import (
    UploadResponse, UploadStatusResponse, UploadResultResponse, SpanInfo,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["files"])

# File upload rate limiting: 20 uploads per minute per IP
UPLOAD_RATE_LIMIT = 20
UPLOAD_RATE_WINDOW_SECONDS = 60


@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    conversation_id: Optional[str] = None,
    cr: ChiefResident = Depends(require_unlocked),
):
    """Upload a file for processing."""
    # Rate limit file uploads to prevent abuse
    check_rate_limit(
        request,
        action="upload",
        limit=UPLOAD_RATE_LIMIT,
        window_seconds=UPLOAD_RATE_WINDOW_SECONDS,
    )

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
        # SECURITY FIX: Pass file_content to enable magic byte validation
        # This prevents attackers from uploading malicious files by
        # spoofing Content-Type headers
        validate_file(
            filename=safe_filename,
            content_type=file.content_type,
            size_bytes=len(content),
            file_content=content,  # Enable magic byte validation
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
            # SECURITY FIX: Don't leak internal error details to client
            # Log the full error internally for debugging
            import logging
            logging.getLogger(__name__).error(f"File processing error: {error_msg}")
            raise HTTPException(500, "File processing failed. Please try again or contact support.")
    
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
    limit: int = Query(default=50, ge=1, le=MAX_PAGINATION_LIMIT),
    cr: ChiefResident = Depends(require_unlocked),
):
    """List upload jobs."""
    return cr.list_upload_jobs(conversation_id=conversation_id, limit=limit)
