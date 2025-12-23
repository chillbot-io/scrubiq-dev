"""API routes for Chief Resident."""

from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

from ..types import PrivacyMode
from ..core import ChiefResident
from .dependencies import get_chief_resident


router = APIRouter()


# ============================================================================
# SCHEMAS
# ============================================================================

class UnlockRequest(BaseModel):
    pin: str = Field(..., min_length=4, max_length=128)


class UnlockResponse(BaseModel):
    success: bool
    error: Optional[str] = None


class StatusResponse(BaseModel):
    initialized: bool
    unlocked: bool
    # M4 FIX: session_id removed - exposes internal identifier unnecessarily
    timeout_remaining: Optional[int]
    tokens_count: int
    review_pending: int
    # Model loading status
    models_ready: bool = True
    models_loading: bool = False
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


class ChatResponse(BaseModel):
    user_redacted: str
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
    job_id: str
    filename: str
    redacted_text: str
    spans: List[SpanInfo]
    pages: int
    processing_time_ms: float


class AuditEntry(BaseModel):
    sequence: int
    event: str
    timestamp: str
    data: dict


class AuditVerifyResponse(BaseModel):
    valid: bool
    error: Optional[str] = None


# ============================================================================
# AUTH ROUTES
# ============================================================================

@router.post("/unlock", response_model=UnlockResponse)
def unlock(req: UnlockRequest, cr: ChiefResident = Depends(get_chief_resident)):
    """Unlock session with PIN."""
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


@router.get("/status", response_model=StatusResponse)
def status(cr: ChiefResident = Depends(get_chief_resident)):
    """Get session status."""
    # M4 FIX: session_id removed from response
    return StatusResponse(
        initialized=cr.has_keys_stored,
        unlocked=cr.is_unlocked,
        timeout_remaining=cr.get_timeout_remaining() if cr.is_unlocked else None,
        tokens_count=cr.get_token_count(),
        review_pending=cr.get_review_count(),
        models_ready=cr.is_models_ready() if cr.is_unlocked else True,
        models_loading=cr.is_models_loading() if cr.is_unlocked else False,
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


# ============================================================================
# CORE ROUTES
# ============================================================================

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
    """Full chat flow: redact → LLM → restore.
    
    Supports multiple providers: Anthropic, OpenAI, Gemini, Azure, Ollama.
    Provider is auto-detected from model name or can be specified explicitly.
    
    Includes full conversation context:
    - System prompt explaining token format
    - Cross-conversation context (last N messages from other chats)
    - Current conversation history
    - Auto-saves messages to database
    - Auto-generates title for new conversations
    """
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    if not cr.has_llm and not cr.has_gateway:
        raise HTTPException(400, "No LLM provider configured. Set API keys or start Ollama.")

    result = cr.chat(
        message=req.text,
        model=req.model,
        provider=req.provider,
        conversation_id=req.conversation_id,
    )

    # Convert spans to SpanInfo
    span_infos = [
        SpanInfo(
            start=s.start,
            end=s.end,
            text=s.text,
            entity_type=s.entity_type,
            confidence=s.confidence,
            detector=s.detector,
            token=getattr(s, 'token', None),
        )
        for s in result.spans
    ]

    return ChatResponse(
        user_redacted=result.redacted_request,
        assistant_redacted=result.response_text,
        assistant_restored=result.restored_response,
        model=result.model,
        provider=result.provider,
        tokens_used=result.tokens_used,
        latency_ms=result.latency_ms,
        spans=span_infos,
        conversation_id=result.conversation_id,
        error=result.error,
    )


# ============================================================================
# UPLOAD ROUTES
# ============================================================================

@router.post("/upload", response_model=UploadResponse)
async def upload(
    file: UploadFile = File(...),
    cr: ChiefResident = Depends(get_chief_resident)
):
    """Upload and process a file."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    # M5 FIX: Check file size before reading into memory
    # Default max is 50MB from config
    MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50MB
    
    # Read in chunks to avoid memory exhaustion
    content = b""
    chunk_size = 64 * 1024  # 64KB chunks
    
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        content += chunk
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"File exceeds 50MB limit")

    # Simple text extraction (expand for PDF, DOCX, etc.)
    try:
        text = content.decode('utf-8')
    except UnicodeDecodeError:
        raise HTTPException(400, "Unsupported file format")

    result = cr.redact(text)

    return UploadResponse(
        job_id="upload_" + cr.session_id[:8],
        filename=file.filename or "unknown",
        redacted_text=result.redacted,
        spans=[SpanInfo(
            start=s.start,
            end=s.end,
            text=s.text,
            entity_type=s.entity_type,
            confidence=s.confidence,
            detector=s.detector,
            token=getattr(s, 'token', None),
        ) for s in result.spans],
        pages=1,
        processing_time_ms=result.processing_time_ms,
    )


# ============================================================================
# TOKEN ROUTES
# ============================================================================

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

    # URL decode brackets
    token = token.replace("%5B", "[").replace("%5D", "]")

    success = cr.delete_token(token)
    if not success:
        raise HTTPException(404, "Token not found")

    return {"success": True}


# ============================================================================
# REVIEW ROUTES
# ============================================================================

@router.get("/review", response_model=List[ReviewInfo])
def get_reviews(cr: ChiefResident = Depends(get_chief_resident)):
    """Get pending review items."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    return [ReviewInfo(**r) for r in cr.get_pending_reviews()]


@router.post("/review/{item_id}/approve")
def approve_review(item_id: str, cr: ChiefResident = Depends(get_chief_resident)):
    """Approve a review item."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    success = cr.approve_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")

    return {"success": True}


@router.post("/review/{item_id}/reject")
def reject_review(item_id: str, cr: ChiefResident = Depends(get_chief_resident)):
    """Reject a review item (false positive)."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    success = cr.reject_review(item_id)
    if not success:
        raise HTTPException(404, "Review item not found")

    return {"success": True}


# ============================================================================
# AUDIT ROUTES
# ============================================================================

@router.get("/audit", response_model=List[AuditEntry])
def get_audit(limit: int = 100, cr: ChiefResident = Depends(get_chief_resident)):
    """Get audit log entries."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    # API4 FIX: Cap limit to prevent DoS
    MAX_AUDIT_LIMIT = 1000
    if limit < 1:
        limit = 1
    elif limit > MAX_AUDIT_LIMIT:
        limit = MAX_AUDIT_LIMIT

    return [AuditEntry(**e) for e in cr.get_audit_entries(limit)]


@router.get("/audit/verify", response_model=AuditVerifyResponse)
def verify_audit(cr: ChiefResident = Depends(get_chief_resident)):
    """Verify audit log hash chain integrity."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")

    valid, error = cr.verify_audit_chain()
    return AuditVerifyResponse(valid=valid, error=error)


# ============================================================================
# CONVERSATION ROUTES
# ============================================================================

class ConversationCreate(BaseModel):
    title: Optional[str] = "New conversation"


class ConversationUpdate(BaseModel):
    title: str


class MessageCreate(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., max_length=MAX_TEXT_LENGTH)
    redacted_content: Optional[str] = None
    model: Optional[str] = None
    provider: Optional[str] = None


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    redacted_content: Optional[str] = None
    spans: Optional[List[SpanInfo]] = None
    model: Optional[str] = None
    provider: Optional[str] = None
    created_at: str


class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class ConversationDetailResponse(ConversationResponse):
    messages: List[MessageResponse] = []


@router.get("/conversations", response_model=List[ConversationResponse])
def list_conversations(
    limit: int = 50,
    offset: int = 0,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """List all conversations, most recent first."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    # Cap limit
    if limit < 1:
        limit = 1
    elif limit > 100:
        limit = 100
    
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


# =============================================================================
# GREETING
# =============================================================================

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
            from ..llm_client import MultiLLMClient
            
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
                model="gpt-4o-mini",  # Use cheap/fast model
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
