"""Conversation routes."""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, Query

from ...core import ChiefResident
from ...constants import MAX_PAGINATION_LIMIT, MAX_PAGINATION_OFFSET
from ..dependencies import require_unlocked
from .schemas import (
    ConversationCreate, ConversationUpdate, ConversationResponse,
    ConversationDetailResponse, MessageCreate, MessageResponse, SpanInfo,
)

router = APIRouter(tags=["conversations"])


def _convert_spans(spans_list):
    """Convert span dicts to SpanInfo objects."""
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


@router.get("/conversations", response_model=List[ConversationResponse])
def list_conversations(
    limit: int = Query(default=50, ge=1, le=MAX_PAGINATION_LIMIT),
    offset: int = Query(default=0, ge=0, le=MAX_PAGINATION_OFFSET),
    cr: ChiefResident = Depends(require_unlocked),
):
    """List conversations, most recent first."""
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
def create_conversation(req: ConversationCreate, cr: ChiefResident = Depends(require_unlocked)):
    """Create a new conversation."""
    conv = cr.create_conversation(title=req.title or "New conversation")
    return ConversationResponse(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
        message_count=0,
    )


@router.get("/conversations/{conv_id}", response_model=ConversationDetailResponse)
def get_conversation(conv_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Get a conversation with its messages."""
    conv = cr.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    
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
                spans=_convert_spans(m.spans),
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
    cr: ChiefResident = Depends(require_unlocked),
):
    """Update conversation title."""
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
def delete_conversation(conv_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Delete a conversation and all its messages."""
    success = cr.delete_conversation(conv_id)
    if not success:
        raise HTTPException(404, "Conversation not found")
    return {"success": True}


@router.post("/conversations/{conv_id}/messages", response_model=MessageResponse, status_code=201)
def add_message(conv_id: str, req: MessageCreate, cr: ChiefResident = Depends(require_unlocked)):
    """Add a message to a conversation."""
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
def delete_message(conv_id: str, msg_id: str, cr: ChiefResident = Depends(require_unlocked)):
    """Delete a specific message."""
    success = cr.delete_message(msg_id)
    if not success:
        raise HTTPException(404, "Message not found")
    return {"success": True}
