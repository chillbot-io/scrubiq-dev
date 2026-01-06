"""Conversation management mixin for ChiefResident."""

from typing import List, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..storage import Conversation, Message


class ConversationMixin:
    """
    Conversation CRUD operations.
    
    Requires these attributes on the class:
        _require_unlock: Callable
        _conversations: ConversationStore
        _current_conversation_id: Optional[str]
        _store: Optional[TokenStore]
        _db: Database
        _keys: KeyManager
    """

    def create_conversation(self, title: str = "New conversation") -> "Conversation":
        """Create a new conversation."""
        from ..storage import TokenStore
        
        self._require_unlock()
        conv = self._conversations.create(title=title)
        self._current_conversation_id = conv.id
        
        # Create token store scoped to this conversation
        self._store = TokenStore(self._db, self._keys, conv.id)
        
        return conv

    def list_conversations(self, limit: int = 50, offset: int = 0) -> List["Conversation"]:
        """List conversations, most recent first."""
        self._require_unlock()
        return self._conversations.list(limit=limit, offset=offset)

    def get_conversation(
        self,
        conv_id: str,
        include_messages: bool = True,
    ) -> Optional["Conversation"]:
        """Get a conversation by ID."""
        self._require_unlock()
        return self._conversations.get(conv_id, include_messages=include_messages)

    def update_conversation(self, conv_id: str, title: str) -> bool:
        """Update conversation title."""
        self._require_unlock()
        return self._conversations.update(conv_id, title=title)

    def delete_conversation(self, conv_id: str) -> bool:
        """Delete a conversation and its messages and tokens."""
        self._require_unlock()
        
        # Delete tokens associated with this conversation
        self._db.execute("DELETE FROM tokens WHERE session_id = ?", (conv_id,))
        self._db.conn.commit()
        
        # Delete the conversation (messages deleted via CASCADE)
        return self._conversations.delete(conv_id)

    def set_current_conversation(self, conv_id: str) -> bool:
        """Switch to an existing conversation (for token scoping)."""
        from ..storage import TokenStore
        
        self._require_unlock()
        
        conv = self._conversations.get(conv_id, include_messages=False)
        if not conv:
            return False
        
        self._current_conversation_id = conv_id
        self._store = TokenStore(self._db, self._keys, conv_id)
        return True

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        redacted_content: Optional[str] = None,
        normalized_content: Optional[str] = None,
        spans: Optional[List[Dict]] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> "Message":
        """Add a message to a conversation."""
        self._require_unlock()
        return self._conversations.add_message(
            conv_id=conv_id,
            role=role,
            content=content,
            redacted_content=redacted_content,
            normalized_content=normalized_content,
            spans=spans,
            model=model,
            provider=provider,
        )

    def delete_message(self, msg_id: str) -> bool:
        """Delete a specific message."""
        self._require_unlock()
        return self._conversations.delete_message(msg_id)
