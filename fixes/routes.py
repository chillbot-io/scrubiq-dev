"""API routes for Chief Resident.

SECURITY FIX: Uses persistent rate limiting (survives server restarts).
"""

import json
import logging
import os
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..types import PrivacyMode
from ..core import ChiefResident
from .dependencies import get_chief_resident

logger = logging.getLogger(__name__)


router = APIRouter()


# SCHEMAS

class UnlockRequest(BaseModel):
    pin: str = Field(..., min_length=4, max_length=128)


class UnlockResponse(BaseModel):
    success: bool
    error: Optional[str] = None


class StatusResponse(BaseModel):
    initialized: bool
    unlocked: bool
    # session_id removed - exposes internal identifier unnecessarily
    timeout_remaining: Optional[int]
    tokens_count: int
    review_pending: int
    # Model loading status
    models_ready: bool = True
    models_loading: bool = False
    # Model preloading status (loads during PIN entry)
    preload_complete: bool = False  # True when background model preload is done
    # Vault status for UI messaging
    is_new_vault: bool = False  # True if no vault exists yet (first-time setup)
    vault_needs_upgrade: bool = False  # True if vault has legacy slow KDF params



# Maximum text size: 1MB (prevents DoS)
MAX_TEXT_LENGTH = 1_000_000


class RedactRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)


class SpanInfo(BaseModel):
    """Span detection info."""
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)
    text: str  # Original text - needed for Research Mode display
    entity_type: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    detector: str
    token: Optional[str] = None  # The replacement token, e.g. [NAME_1]


class ReviewInfo(BaseModel):
    """Review item info - context is pre-redacted to avoid PHI exposure."""
    id: str
    # NOTE: 'text' field removed - would expose PHI
    # Use token field instead to identify what was detected
    token: str  # The replacement token, e.g. [NAME_1]
    type: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str
    context_redacted: str  # Surrounding context WITH the detection redacted
    suggested: str


class RedactResponse(BaseModel):
    redacted_text: str
    # Include normalized input so frontend can correctly slice span positions
    # Span positions are relative to normalized text, not original input
    normalized_input: str
    spans: List[SpanInfo]
    tokens_created: List[str]
    needs_review: List[ReviewInfo]
    processing_time_ms: float


class RestoreRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)
    mode: str = Field("research", pattern="^(redacted|safe_harbor|research)$")


class RestoreResponse(BaseModel):
    restored_text: str
    tokens_restored: List[str]
    unknown_tokens: List[str]


# API5: Allowed models - expanded for multi-provider support
# Anthropic: claude-*
# OpenAI: gpt-*, o1-*
# Gemini: gemini-*
# Azure: azure:*
# Ollama: any other model name


class ChatRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)
    model: str = Field(default="claude-3.5-sonnet")
    provider: Optional[str] = Field(default=None, description="Override provider (anthropic, openai, gemini, azure, ollama)")
    conversation_id: Optional[str] = Field(default=None, description="Conversation ID (creates new if not provided)")
    file_ids: Optional[List[str]] = Field(default=None, description="Job IDs of uploaded files to include as context")


class ChatResponse(BaseModel):
    user_redacted: str
    # Include normalized input for proper span alignment in UI
    user_normalized: str
    assistant_redacted: str
    assistant_restored: str
    model: str
    provider: str
    tokens_used: int
    latency_ms: float
    spans: List[SpanInfo]  # PHI spans detected in user message
    conversation_id: Optional[str] = None  # ID of conversation (useful when auto-created)
    error: Optional[str] = None


class TokenInfo(BaseModel):
    """Token info - NO original PHI exposed."""
    token: str  # e.g. [NAME_1]
    type: str   # e.g. NAME_PATIENT
    # NOTE: 'original' field intentionally omitted - would expose PHI
    # Original PHI only accessible via restore() with proper auth
    safe_harbor: str  # HIPAA-compliant value (year, 90+, 3-digit ZIP, or token)


class UploadResponse(BaseModel):
    """Response when upload starts (async)."""
    job_id: str
    filename: str
    status: str  # uploading, queued, extracting, ocr, detecting, complete, failed


class UploadStatusResponse(BaseModel):
    """Response for status polling."""
    job_id: str
    filename: str
    status: str
    progress: float  # 0.0 - 1.0
    pages_total: Optional[int] = None
    pages_processed: Optional[int] = None
    phi_count: Optional[int] = None
    error: Optional[str] = None


class UploadResultResponse(BaseModel):
    """Response when upload is complete."""
    job_id: str
    filename: str
    redacted_text: str
    spans: List[SpanInfo]
    pages: int
    processing_time_ms: float
    ocr_confidence: Optional[float] = None
    has_redacted_image: bool = False  # True if redacted image available for download


class AuditEntry(BaseModel):
    sequence: int
    event: str
    timestamp: str
    data: dict


class AuditVerifyResponse(BaseModel):
    valid: bool
    error: Optional[str] = None


# =============================================================================
# RATE LIMITING - SECURITY FIX: Persistent rate limiting
# =============================================================================
# Uses persistent SQLite-backed rate limiter when available.
# Falls back to in-memory rate limiting if rate_limiter module not found.
# =============================================================================

# Try to import persistent rate limiter
_PERSISTENT_RATE_LIMITER = False
try:
    from ..rate_limiter import check_rate_limit, reset_rate_limit, get_client_ip
    _PERSISTENT_RATE_LIMITER = True
    logger.info("Using persistent rate limiter")
except ImportError:
    logger.warning("Persistent rate limiter not available, using in-memory fallback")


# Fallback in-memory rate limiter (legacy behavior)
if not _PERSISTENT_RATE_LIMITER:
    import time as _time
    
    _unlock_attempts: dict = {}  # ip -> (count, first_attempt_time)
    _UNLOCK_RATE_LIMIT = 5  # attempts
    _UNLOCK_RATE_WINDOW = 60  # seconds
    
    _TRUST_PROXY = os.environ.get("TRUST_PROXY", "").lower() in ("1", "true", "yes")
    _TRUSTED_PROXIES = set(
        p.strip() for p in os.environ.get("TRUSTED_PROXY_IPS", "").split(",") if p.strip()
    )
    
    def get_client_ip(request: Request) -> str:
        """Get client IP address securely (fallback implementation)."""
        direct_ip = request.client.host if request.client else "unknown"
        
        if _TRUST_PROXY and direct_ip in _TRUSTED_PROXIES:
            forwarded = request.headers.get("x-forwarded-for")
            if forwarded:
                client_ip = forwarded.split(",")[0].strip()
                if client_ip:
                    return client_ip
        
        return direct_ip
    
    def check_rate_limit(request: Request, action: str, limit: int = 5, window_seconds: int = 60) -> None:
        """Check rate limit (fallback in-memory implementation)."""
        client_ip = get_client_ip(request)
        current_time = _time.time()
        
        key = (action, client_ip)
        
        if key in _unlock_attempts:
            count, first_time = _unlock_attempts[key]
            
            if current_time - first_time > window_seconds:
                _unlock_attempts[key] = (1, current_time)
            else:
                if count >= limit:
                    remaining = int(window_seconds - (current_time - first_time))
                    logger.warning(f"Rate limit exceeded for {action} from {client_ip}")
                    raise HTTPException(
                        status_code=429,
                        detail=f"Too many {action} attempts. Try again in {remaining} seconds.",
                        headers={"Retry-After": str(remaining)}
                    )
                _unlock_attempts[key] = (count + 1, first_time)
        else:
            _unlock_attempts[key] = (1, current_time)
    
    def reset_rate_limit(request: Request, action: str) -> None:
        """Reset rate limit after successful action (fallback implementation)."""
        client_ip = get_client_ip(request)
        key = (action, client_ip)
        _unlock_attempts.pop(key, None)


# =============================================================================
# AUTH ROUTES
# =============================================================================

@router.post("/unlock", response_model=UnlockResponse)
def unlock(
    req: UnlockRequest, 
    request: Request,  # Required for rate limiter
    cr: ChiefResident = Depends(get_chief_resident)
):
    """
    Unlock session with PIN.
    
    Rate limited to 5 attempts per minute to prevent brute force attacks.
    Rate limits persist across server restarts.
    """
    # Enforce rate limit (raises 429 if exceeded)
    check_rate_limit(request, "unlock", limit=5, window_seconds=60)
    
    try:
        success = cr.unlock(req.pin)
        
        # SECURITY FIX: Reset rate limit on successful unlock
        # This prevents legitimate users from being locked out after
        # a few typos followed by a correct PIN
        if success:
            reset_rate_limit(request, "unlock")
        
        return UnlockResponse(success=success)
    except Exception as e:
        return UnlockResponse(success=False, error=str(e))


@router.post("/lock")
def lock(cr: ChiefResident = Depends(get_chief_resident)):
    """Lock session, clear DEK from memory."""
    cr.lock()
    return {"success": True}


@router.post("/keepalive")
def keepalive(cr: ChiefResident = Depends(get_chief_resident)):
    """
    Update session activity to prevent timeout.
    
    Call this periodically when user is active but not making other API calls.
    Returns remaining seconds until timeout.
    """
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    # Touch activity timestamp
    cr._session_timeout.touch()
    
    return {
        "success": True,
        "timeout_remaining": cr.get_timeout_remaining(),
    }


@router.get("/status", response_model=StatusResponse)
def status(cr: ChiefResident = Depends(get_chief_resident)):
    """Get session status."""
    # session_id removed from response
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
def list_providers(cr: ChiefResident = Depends(get_chief_resident)):
    """List available LLM providers and their models."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    return {
        "available": cr.list_llm_providers(),
        "models": cr.list_llm_models(),
    }


# CORE ROUTES

@router.post("/redact", response_model=RedactResponse)
def redact(req: RedactRequest, cr: ChiefResident = Depends(get_chief_resident)):
    """Detect and redact PHI/PII from text."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    result = cr.redact(req.text)

    # Build token lookup from created tokens
    # tokens_created is list of token strings like "[NAME_1]"
    token_lookup = {i: t for i, t in enumerate(result.tokens_created)}

    return RedactResponse(
        redacted_text=result.redacted,
        # Include normalized input for proper span alignment
        normalized_input=result.normalized_input,
        spans=[SpanInfo(
            start=s.start,
            end=s.end,
            text=s.text,
            entity_type=s.entity_type,
            confidence=s.confidence,
            detector=s.detector,
            token=getattr(s, 'token', None),  # Token assigned to this span
        ) for s in result.spans],
        tokens_created=result.tokens_created,
        needs_review=[ReviewInfo(**r) for r in result.needs_review],
        processing_time_ms=result.processing_time_ms,
    )


@router.post("/restore", response_model=RestoreResponse)
def restore(req: RestoreRequest, cr: ChiefResident = Depends(get_chief_resident)):
    """Restore tokens to PHI values."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    mode_map = {
        "redacted": PrivacyMode.REDACTED,
        "safe_harbor": PrivacyMode.SAFE_HARBOR,
        "research": PrivacyMode.RESEARCH,
    }
    mode = mode_map.get(req.mode, PrivacyMode.RESEARCH)

    result = cr.restore(req.text, mode)

    return RestoreResponse(
        restored_text=result.restored,
        tokens_restored=result.tokens_found,
        unknown_tokens=result.tokens_unknown,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, cr: ChiefResident = Depends(get_chief_resident)):
    """
    Full chat flow: redact user message → LLM → restore response.
    
    This is the main endpoint for the chat UI.
    
    If file_ids are provided, the redacted content from those uploaded files
    will be included as context in the message sent to the LLM.
    """
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    # Build message with file context if provided
    message = req.text
    
    if req.file_ids:
        file_contents = []
        for job_id in req.file_ids:
            result = cr.get_upload_result(job_id)
            if result and result.get("redacted_text"):
                filename = result.get("filename", "document")
                # Include redacted text - tokens already in conversation's store
                file_contents.append(f"[{filename}]\n{result['redacted_text']}")
        
        if file_contents:
            # Prepend file content to user message
            files_section = "\n\n---\n".join(file_contents)
            message = f"Attached document(s):\n\n{files_section}\n\n---\n\nQuery: {req.text}"

    result = cr.chat(
        message=message,
        model=req.model,
        provider=req.provider,
        conversation_id=req.conversation_id,
    )

    return ChatResponse(
        user_redacted=result.redacted_request,
        # Include normalized input for proper span alignment in UI
        user_normalized=result.normalized_input,
        assistant_redacted=result.response_text,
        assistant_restored=result.restored_response,
        model=result.model,
        provider=result.provider,
        tokens_used=result.tokens_used,
        latency_ms=result.latency_ms,
        spans=[SpanInfo(
            start=s.start,
            end=s.end,
            text=s.text,
            entity_type=s.entity_type,
            confidence=s.confidence,
            detector=s.detector,
            token=getattr(s, 'token', None),
        ) for s in result.spans],
        conversation_id=result.conversation_id,
        error=result.error,
    )


@router.post("/chat/stream")
def chat_stream(req: ChatRequest, cr: ChiefResident = Depends(get_chief_resident)):
    """
    Streaming chat flow: redact user message → stream LLM response → restore.
    
    Returns Server-Sent Events (SSE):
    - type: "redaction" - Initial redaction info (spans, redacted text)
    - type: "token" - LLM response text chunk
    - type: "done" - Stream complete
    - type: "error" - Error occurred (includes error message)
    """
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    # Token limits for context window management
    # Conservative estimate: 4 chars ≈ 1 token
    MAX_CONTEXT_TOKENS = 100000  # Claude supports 200k, leave room for response
    CHARS_PER_TOKEN = 4
    MAX_CONTEXT_CHARS = MAX_CONTEXT_TOKENS * CHARS_PER_TOKEN
    
    def estimate_tokens(text: str) -> int:
        """Rough token estimate for context management."""
        return len(text) // CHARS_PER_TOKEN
    
    def build_context_messages(conv_id: str, current_redacted: str, system_prompt: str) -> list:
        """
        Build message history for LLM with context window management.
        
        Uses redacted_content for all historical messages to ensure PHI safety.
        Truncates oldest messages if context would exceed limits.
        """
        messages = [{"role": "system", "content": system_prompt}]
        
        # Load conversation history
        conv = cr.get_conversation(conv_id, include_messages=True)
        if not conv or not conv.messages:
            messages.append({"role": "user", "content": current_redacted})
            return messages
        
        # Calculate available space (reserve for system prompt + current message)
        system_tokens = estimate_tokens(system_prompt)
        current_tokens = estimate_tokens(current_redacted)
        available_tokens = MAX_CONTEXT_TOKENS - system_tokens - current_tokens - 4000  # Reserve for response
        
        # Build history from most recent, working backwards
        history_messages = []
        total_tokens = 0
        
        for msg in reversed(conv.messages):
            # Use redacted content for safety, fall back to content if not available
            content = msg.redacted_content or msg.content
            if not content:
                continue
            
            msg_tokens = estimate_tokens(content)
            if total_tokens + msg_tokens > available_tokens:
                # Would exceed limit, stop adding history
                logger.debug(f"Context truncated: {len(history_messages)} messages fit, {len(conv.messages) - len(history_messages)} dropped")
                break
            
            history_messages.append({
                "role": msg.role,
                "content": content
            })
            total_tokens += msg_tokens
        
        # Reverse to chronological order and add to messages
        history_messages.reverse()
        messages.extend(history_messages)
        
        # Add current user message
        messages.append({"role": "user", "content": current_redacted})
        
        logger.debug(f"Context: {len(messages)-1} messages, ~{total_tokens + current_tokens} tokens")
        return messages
    
    def generate():
        import re
        
        try:
            # Build message with file context if provided
            message = req.text
            
            logger.debug(f"Stream: file_ids received: {req.file_ids}")
            
            if req.file_ids:
                file_contents = []
                
                for job_id in req.file_ids:
                    logger.debug(f"Stream: Fetching result for job_id: {job_id}")
                    result = cr.get_upload_result(job_id)
                    
                    if result and result.get("extracted_text"):
                        filename = result.get("filename", "document")
                        # Use raw extracted_text - full pipeline runs at redact() time
                        raw_text = result['extracted_text']
                        
                        logger.debug(f"Stream: File '{filename}' has {len(raw_text)} chars of raw text")
                        
                        # Build file section with raw text
                        file_section = f"[{filename}]\n{raw_text}"
                        file_contents.append(file_section)
                        
                        logger.debug(f"Stream: Added raw file content from {filename}")
                    else:
                        logger.warning(f"Stream: No extracted_text for job_id {job_id}")
                
                if file_contents:
                    files_section = "\n\n---\n".join(file_contents)
                    message = f"Attached document(s):\n\n{files_section}\n\n---\n\nQuery: {req.text}"
                    logger.debug(f"Stream: Final message length: {len(message)}")
                else:
                    logger.warning("Stream: No file contents retrieved from provided file_ids")
            else:
                logger.debug("Stream: No file_ids in request")
            
            # Ensure conversation context
            if req.conversation_id:
                cr.set_current_conversation(req.conversation_id)
            elif cr._current_conversation_id is None:
                # Generate title from first message (truncate at ~50 chars on word boundary)
                title_source = req.text.strip()
                if len(title_source) > 50:
                    # Truncate at word boundary
                    title = title_source[:50].rsplit(' ', 1)[0] + '...'
                else:
                    title = title_source if title_source else "New conversation"
                cr.create_conversation(title)
            
            # Run full pipeline on combined message (file content + user query)
            # This ensures coref links names across file content and user text
            redaction = cr.redact(message)
            
            # Build spans data for frontend
            all_spans = [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "entity_type": s.entity_type,
                    "confidence": s.confidence,
                    "detector": s.detector,
                    "token": getattr(s, 'token', None),
                }
                for s in redaction.spans
            ]
            
            logger.debug(f"[Pipeline] Detected {len(all_spans)} spans in combined message")
            
            redaction_event = {
                "type": "redaction",
                "user_original": message,  # Original text before redaction (for privacy mode OFF)
                "user_redacted": redaction.redacted,
                "user_normalized": redaction.normalized_input,
                "spans": all_spans,
                "conversation_id": cr._current_conversation_id,
            }
            yield f"data: {json.dumps(redaction_event)}\n\n"
            
            # Build messages for LLM with conversation history
            from ..core import SYSTEM_PROMPT
            messages = build_context_messages(
                conv_id=cr._current_conversation_id,
                current_redacted=redaction.redacted,
                system_prompt=SYSTEM_PROMPT
            )
            
            # Check if LLM is ready
            if cr._llm_loading:
                raise RuntimeError("MODELS_LOADING")
            
            # Get the appropriate client for this provider/model
            llm_client = cr.get_llm_client(provider=req.provider, model=req.model)
            if not llm_client:
                raise RuntimeError("LLM client not initialized")
            if not llm_client.is_available():
                provider_name = req.provider or "inferred"
                raise RuntimeError(f"LLM provider '{provider_name}' not available - check API key")
            
            # Stream from LLM
            full_response = ""
            for chunk in llm_client.chat_stream(
                messages=messages,
                model=req.model,
            ):
                if chunk is None:
                    break
                full_response += chunk
                token_event = {"type": "token", "text": chunk}
                yield f"data: {json.dumps(token_event)}\n\n"
            
            # Restore the full response (use RESEARCH mode to actually replace tokens)
            from ..types import PrivacyMode
            restored = cr.restore(full_response, PrivacyMode.RESEARCH)
            
            # Build spans for tokens in assistant response
            # Scan for [TOKEN_N] patterns and create span objects
            token_pattern = re.compile(r'\[([A-Z][A-Z0-9_]*_\d+)\]')
            assistant_spans = []
            for match in token_pattern.finditer(full_response):
                token_name = f"[{match.group(1)}]"
                # Extract entity type from token (e.g., NAME_1 -> NAME)
                entity_type = match.group(1).rsplit('_', 1)[0]
                assistant_spans.append({
                    "start": match.start(),
                    "end": match.end(),
                    "text": token_name,  # The token itself
                    "entity_type": entity_type,
                    "confidence": 1.0,
                    "detector": "token_reference",
                    "token": token_name,
                })
            
            # Save messages to conversation with spans for persistence
            # all_spans contains spans from full pipeline run (file content + user query)
            cr.add_message(
                conv_id=cr._current_conversation_id,
                role="user",
                content=message,
                redacted_content=redaction.redacted,
                normalized_content=redaction.normalized_input,
                spans=all_spans,
            )
            
            cr.add_message(
                conv_id=cr._current_conversation_id,
                role="assistant",
                content=restored.restored,
                redacted_content=full_response,
                model=req.model,
                provider=llm_client.provider,  # Use actual provider from client
                spans=assistant_spans,  # Token spans in assistant response
            )
            
            # Send done event with final info
            done_event = {
                "type": "done",
                "assistant_redacted": full_response,
                "assistant_restored": restored.restored,
                "assistant_spans": assistant_spans,
            }
            yield f"data: {json.dumps(done_event)}\n\n"
            
        except Exception as e:
            # Send error event to client so they know something went wrong
            logger.error(f"Stream error: {type(e).__name__}: {e}")
            error_event = {
                "type": "error",
                "error": str(e),
                "error_type": type(e).__name__,
            }
            yield f"data: {json.dumps(error_event)}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")


@router.get("/tokens", response_model=List[TokenInfo])
def list_tokens(cr: ChiefResident = Depends(get_chief_resident)):
    """List all tokens in session."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    return [TokenInfo(**t) for t in cr.get_tokens()]


@router.delete("/tokens/{token}")
def delete_token(token: str, cr: ChiefResident = Depends(get_chief_resident)):
    """Delete a token (false positive correction)."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    # URL decode the token (it contains brackets)
    from urllib.parse import unquote
    decoded_token = unquote(token)

    success = cr.delete_token(decoded_token)
    if not success:
        raise HTTPException(404, "Token not found")
    
    return {"success": True}


# HUMAN REVIEW ROUTES

class ReviewItem(BaseModel):
    id: str
    token: str
    type: str
    confidence: float
    reason: str
    context_redacted: str
    suggested: str


@router.get("/reviews", response_model=List[ReviewItem])
def list_reviews(cr: ChiefResident = Depends(get_chief_resident)):
    """List pending human review items."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    return [ReviewItem(**r) for r in cr.get_pending_reviews()]


@router.post("/reviews/{item_id}/approve")
def approve_review(item_id: str, cr: ChiefResident = Depends(get_chief_resident)):
    """Approve a detection (keep as PHI)."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    success = cr.approve_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")
    
    return {"success": True}


@router.post("/reviews/{item_id}/reject")
def reject_review(item_id: str, cr: ChiefResident = Depends(get_chief_resident)):
    """Reject a detection (false positive)."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    success = cr.reject_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")
    
    return {"success": True}


@router.get("/audits", response_model=List[AuditEntry])
def list_audits(
    limit: int = 100,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """List recent audit entries."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    return [AuditEntry(**e) for e in cr.get_audit_entries(limit=limit)]


@router.get("/audits/verify", response_model=AuditVerifyResponse)
def verify_audits(cr: ChiefResident = Depends(get_chief_resident)):
    """Verify audit log integrity."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    valid, error = cr.verify_audit_chain()
    return AuditVerifyResponse(valid=valid, error=error)


# FILE UPLOAD ROUTES

@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    conversation_id: Optional[str] = None,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """
    Upload a file for processing.
    
    Returns immediately with job_id. Poll /uploads/{job_id} for status.
    """
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    # Validate file
    from ..files.validators import validate_file, FileValidationError, sanitize_filename
    
    content = await file.read()
    
    # Sanitize filename to prevent injection attacks
    safe_filename = sanitize_filename(file.filename or "unknown")
    
    try:
        validate_file(
            filename=safe_filename,
            content_type=file.content_type,
            size_bytes=len(content),
            file_content=content,  # SECURITY FIX: Enable magic byte validation
        )
    except FileValidationError as e:
        raise HTTPException(400, str(e))
    
    # Start async processing
    try:
        job_id = cr.process_file_async(
            content=content,
            filename=safe_filename,
            content_type=file.content_type,
            conversation_id=conversation_id,
        )
    except RuntimeError as e:
        error_msg = str(e)
        # Check if it's the models loading case
        if "MODELS_LOADING" in error_msg:
            raise HTTPException(
                503, 
                "File processing is initializing. Please wait a moment and try again."
            )
        elif "not initialized" in error_msg:
            raise HTTPException(
                503, 
                "File processor not available. Please restart the application."
            )
        else:
            raise HTTPException(500, f"File processing error: {error_msg}")
    
    return UploadResponse(
        job_id=job_id,
        filename=safe_filename,
        status="queued",
    )


@router.get("/uploads/{job_id}", response_model=UploadStatusResponse)
def get_upload_status(
    job_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Get upload processing status."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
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
def get_upload_result(
    job_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Get completed upload results including redacted text and spans."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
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
def download_redacted_image(
    job_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """
    Download redacted image for completed upload.
    
    Returns the image with faces blurred and PHI text redacted as black boxes.
    Only available for image uploads that have completed processing.
    """
    from fastapi.responses import Response
    
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    result = cr.get_redacted_image(job_id)
    if not result:
        raise HTTPException(404, "No redacted image available")
    
    image_bytes, filename, content_type = result
    
    return Response(
        content=image_bytes,
        media_type=content_type,
        headers={
            "Content-Disposition": f'attachment; filename="redacted_{filename}"'
        }
    )


@router.get("/uploads/{job_id}/pdf")
def download_redacted_pdf(
    job_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """
    Download redacted PDF for completed upload.
    
    Returns the PDF with PHI text redacted.
    For multi-page scanned documents, returns a combined PDF.
    For images, returns a PDF with the redacted image.
    
    This endpoint returns inline (not attachment) for browser embedding.
    """
    from fastapi.responses import Response
    
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    result = cr.get_redacted_image(job_id)
    if not result:
        raise HTTPException(404, "No redacted file available")
    
    file_bytes, filename, content_type = result
    
    # For PDFs, return inline for iframe embedding
    # For images, convert to PDF or return as-is
    if content_type == "application/pdf":
        return Response(
            content=file_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'inline; filename="redacted_{filename}"'
            }
        )
    else:
        # For images, return as image (could convert to PDF if needed)
        return Response(
            content=file_bytes,
            media_type=content_type,
            headers={
                "Content-Disposition": f'inline; filename="redacted_{filename}"'
            }
        )


@router.get("/uploads")
def list_uploads(
    conversation_id: Optional[str] = None,
    limit: int = 50,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """List upload jobs."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    return cr.list_upload_jobs(
        conversation_id=conversation_id,
        limit=limit,
    )


@router.get("/health")
def health():
    """Basic health check endpoint for load balancers."""
    from .. import __version__
    return {"status": "ok", "version": __version__}


@router.get("/health/detailed")
def health_detailed(cr: ChiefResident = Depends(get_chief_resident)):
    """
    Detailed health check with component status.
    
    Requires authentication to prevent information disclosure.
    Useful for debugging and monitoring dashboards.
    """
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    import sys
    import platform
    from .. import __version__
    
    # Check component status
    db_ok = cr._db is not None and cr._db.conn is not None
    encryption_status = "ok" if cr.is_unlocked else "locked"
    
    # Detector status
    if not cr.is_unlocked:
        detector_status = "not_loaded"
    elif cr._models_loading:
        detector_status = "loading"
    elif cr._detectors is not None:
        detector_status = "ok"
    else:
        detector_status = "failed"
    
    # LLM status
    if not cr.is_unlocked:
        llm_status = "not_loaded"
    elif cr._llm_loading:
        llm_status = "loading"
    elif cr._llm_client is not None and cr._llm_client.is_available():
        llm_status = "ok"
    else:
        llm_status = "unavailable"
    
    # OCR status
    if not cr.is_unlocked:
        ocr_status = "not_loaded"
    elif cr._ocr_engine is not None and cr._ocr_engine.is_available:
        ocr_status = "ok"
    else:
        ocr_status = "unavailable"
    
    return {
        "status": "ok",
        "version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.system(),
        "components": {
            "database": "ok" if db_ok else "error",
            "encryption": encryption_status,
            "detectors": detector_status,
            "llm": llm_status,
            "ocr": ocr_status,
        },
        "ready": (
            cr.is_unlocked and 
            not cr._models_loading and 
            cr._detectors is not None
        ),
    }


# CONVERSATION ROUTES

class ConversationCreate(BaseModel):
    title: Optional[str] = None


class ConversationUpdate(BaseModel):
    title: str


class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class MessageCreate(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str
    redacted_content: Optional[str] = None
    model: Optional[str] = None
    provider: Optional[str] = None


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    redacted_content: Optional[str] = None
    normalized_content: Optional[str] = None
    spans: Optional[List[SpanInfo]] = None
    model: Optional[str] = None
    provider: Optional[str] = None
    created_at: str


class ConversationDetailResponse(ConversationResponse):
    messages: List[MessageResponse]


@router.get("/conversations", response_model=List[ConversationResponse])
def list_conversations(
    limit: int = 50,
    offset: int = 0,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """List conversations, most recent first."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    convs = cr.list_conversations(limit=limit, offset=offset)
    return [
        ConversationResponse(
            id=c.id,
            title=c.title,
            created_at=c.created_at.isoformat(),
            updated_at=c.updated_at.isoformat(),
            message_count=c.message_count,
        )
        for c in convs
    ]


@router.post("/conversations", response_model=ConversationResponse, status_code=201)
def create_conversation(
    req: ConversationCreate,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Create a new conversation."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    conv = cr.create_conversation(title=req.title or "New conversation")
    return ConversationResponse(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
        message_count=0,
    )


@router.get("/conversations/{conv_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conv_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Get a conversation with its messages."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    conv = cr.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    
    # Convert spans dicts to SpanInfo objects
    def convert_spans(spans_list):
        if not spans_list:
            return None
        return [
            SpanInfo(
                start=s.get("start", 0),
                end=s.get("end", 0),
                text=s.get("text", ""),
                entity_type=s.get("entity_type", "UNKNOWN"),
                confidence=s.get("confidence", 0.0),
                detector=s.get("detector", "unknown"),
                token=s.get("token"),
            )
            for s in spans_list
        ]
    
    return ConversationDetailResponse(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
        message_count=conv.message_count,
        messages=[
            MessageResponse(
                id=m.id,
                conversation_id=m.conversation_id,
                role=m.role,
                content=m.content,
                redacted_content=m.redacted_content,
                normalized_content=m.normalized_content,
                spans=convert_spans(m.spans),
                model=m.model,
                provider=m.provider,
                created_at=m.created_at.isoformat(),
            )
            for m in conv.messages
        ],
    )


@router.patch("/conversations/{conv_id}", response_model=ConversationResponse)
def update_conversation(
    conv_id: str,
    req: ConversationUpdate,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Update conversation title."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    success = cr.update_conversation(conv_id, title=req.title)
    if not success:
        raise HTTPException(404, "Conversation not found")
    
    conv = cr.get_conversation(conv_id)
    return ConversationResponse(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
        message_count=conv.message_count,
    )


@router.delete("/conversations/{conv_id}")
def delete_conversation(
    conv_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Delete a conversation and all its messages."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    success = cr.delete_conversation(conv_id)
    if not success:
        raise HTTPException(404, "Conversation not found")
    
    return {"success": True}


@router.post("/conversations/{conv_id}/messages", response_model=MessageResponse, status_code=201)
def add_message(
    conv_id: str,
    req: MessageCreate,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Add a message to a conversation."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    # Verify conversation exists
    conv = cr.get_conversation(conv_id, include_messages=False)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    
    msg = cr.add_message(
        conv_id=conv_id,
        role=req.role,
        content=req.content,
        redacted_content=req.redacted_content,
        model=req.model,
        provider=req.provider,
    )
    
    return MessageResponse(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        content=msg.content,
        redacted_content=msg.redacted_content,
        model=msg.model,
        provider=msg.provider,
        created_at=msg.created_at.isoformat(),
    )


@router.delete("/conversations/{conv_id}/messages/{msg_id}")
def delete_message(
    conv_id: str,
    msg_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """Delete a specific message."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    success = cr.delete_message(msg_id)
    if not success:
        raise HTTPException(404, "Message not found")
    
    return {"success": True}


# GREETING

class GreetingResponse(BaseModel):
    greeting: str
    cached: bool = False


# Cache for daily greeting
_greeting_cache: dict = {"date": None, "greeting": None}


@router.get("/greeting", response_model=GreetingResponse)
def get_greeting(cr: ChiefResident = Depends(get_chief_resident)):
    """
    Get a friendly greeting for the empty state.
    
    Uses LLM to generate a fresh greeting once per day, cached thereafter.
    Falls back to a default greeting if LLM is unavailable.
    """
    from datetime import date
    
    today = date.today().isoformat()
    
    # Check cache
    if _greeting_cache["date"] == today and _greeting_cache["greeting"]:
        return GreetingResponse(greeting=_greeting_cache["greeting"], cached=True)
    
    # Default greetings to use if LLM fails
    default_greetings = [
        "Welcome! How can I help you today?",
        "Ready to assist with your clinical documentation.",
        "Let's work on something together.",
        "How can I help with your patient care today?",
        "Ready when you are. Your PHI stays protected.",
    ]
    
    # Try to generate with LLM
    if cr.is_unlocked and cr.has_llm:
        try:
            prompt = """Generate a single warm, professional greeting for a healthcare AI assistant. 
The greeting should:
- Be friendly but professional
- Be 5-15 words
- Not include a name (user hasn't set one yet)
- Not include "I'm an AI" or similar
- Transition naturally to getting work done

Examples of good greetings:
- "Good to see you! What are we working on today?"
- "Ready to help with your clinical notes."
- "Let's tackle something together. What's on your mind?"

Respond with ONLY the greeting, no quotes or explanation."""

            response = cr._llm_client.chat(
                messages=[{"role": "user", "content": prompt}],
                model="claude-3.5-haiku",  # Use cheap/fast model
            )
            
            if response.success and response.text:
                greeting = response.text.strip().strip('"').strip("'")
                # Validate it's reasonable length
                if 5 <= len(greeting) <= 100:
                    _greeting_cache["date"] = today
                    _greeting_cache["greeting"] = greeting
                    return GreetingResponse(greeting=greeting, cached=False)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Failed to generate greeting: {e}")
    
    # Fallback to random default
    import random
    greeting = random.choice(default_greetings)
    _greeting_cache["date"] = today
    _greeting_cache["greeting"] = greeting
    
    return GreetingResponse(greeting=greeting, cached=False)
