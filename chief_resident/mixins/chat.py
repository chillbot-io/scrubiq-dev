"""Chat and LLM interaction mixin for ChiefResident."""

from typing import List, Dict, Optional

from ..types import ChatResult, PrivacyMode
from ..prompts import SYSTEM_PROMPT
from ..constants import CROSS_CONVERSATION_CONTEXT_COUNT
from ..llm_client import LLMResponse


class ChatMixin:
    """
    Chat operations including LLM calls.
    
    Requires these attributes on the class:
        _require_unlock: Callable
        _conversations: ConversationStore
        _llm_client: Optional[AnthropicClient]
        _gateway: Optional[GatewayClient]
        _llm_loading: bool
        redact: Callable
        restore: Callable
        create_conversation: Callable
        set_current_conversation: Callable
    """

    def _get_cross_conversation_context(self, exclude_conv_id: Optional[str] = None) -> List[Dict[str, str]]:
        """Get last N messages from previous conversations for context."""
        if not self._conversations:
            return []
        
        messages = []
        convs = self._conversations.list(limit=10)
        
        for conv in convs:
            if exclude_conv_id and conv.id == exclude_conv_id:
                continue
            
            conv_messages = self._conversations.get_messages(conv.id)
            for msg in conv_messages:
                if msg.redacted_content and msg.role in ('user', 'assistant'):
                    messages.append({
                        "role": msg.role,
                        "content": msg.redacted_content,
                    })
                    if len(messages) >= CROSS_CONVERSATION_CONTEXT_COUNT:
                        return messages
        
        return messages

    def _build_llm_messages(
        self,
        conv_id: Optional[str],
        new_message_redacted: str,
    ) -> List[Dict[str, str]]:
        """Build full message array for LLM request."""
        messages = []
        
        system_content = SYSTEM_PROMPT
        
        cross_context = self._get_cross_conversation_context(exclude_conv_id=conv_id)
        if cross_context:
            system_content += "\n\nRecent context from previous conversations:\n"
            for ctx_msg in cross_context:
                role_label = "User" if ctx_msg["role"] == "user" else "Assistant"
                system_content += f"- {role_label}: {ctx_msg['content'][:200]}{'...' if len(ctx_msg['content']) > 200 else ''}\n"
        
        messages.append({"role": "system", "content": system_content})
        
        if conv_id and self._conversations:
            conv_messages = self._conversations.get_messages(conv_id)
            for msg in conv_messages:
                if msg.redacted_content and msg.role in ('user', 'assistant'):
                    messages.append({
                        "role": msg.role,
                        "content": msg.redacted_content,
                    })
        
        messages.append({"role": "user", "content": new_message_redacted})
        
        return messages

    def generate_title(self, text: str, max_length: int = 50) -> str:
        """Generate a short title from text using LLM."""
        def truncate(s: str, n: int) -> str:
            if len(s) <= n:
                return s
            return s[:n-3].rsplit(' ', 1)[0] + '...'
        
        if not self._llm_client or not self._llm_client.is_available():
            return truncate(text, max_length)
        
        try:
            response = self._llm_client.chat(
                messages=[{
                    "role": "user",
                    "content": f"Summarize this in 5 words or less, no punctuation, for use as a chat title:\n\n{text[:500]}"
                }],
                model="claude-3.5-haiku",
            )
            
            if response.success and response.text:
                title = response.text.strip().strip('"').strip("'")
                return truncate(title, max_length)
        except Exception:
            pass
        
        return truncate(text, max_length)

    def chat(
        self,
        message: str,
        model: str = "claude-3.5-sonnet",
        provider: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> ChatResult:
        """
        End-to-end: redact → LLM → restore.
        """
        self._require_unlock()
        
        if self._llm_loading:
            raise RuntimeError("MODELS_LOADING")

        conv_id = conversation_id
        is_new_conversation = False
        if not conv_id:
            conv = self.create_conversation(title="New conversation")
            conv_id = conv.id
            is_new_conversation = True
        else:
            self.set_current_conversation(conv_id)

        redaction = self.redact(message)
        llm_messages = self._build_llm_messages(conv_id, redaction.redacted)
        
        from ..logging_utils import get_phi_safe_logger
        _logger = get_phi_safe_logger(__name__)
        _logger.info_safe(
            "Chat request",
            tokens_created=len(redaction.tokens_created),
            spans_detected=len(redaction.spans),
            message_count=len(llm_messages),
        )

        if self._llm_client and self._llm_client.is_available():
            response = self._llm_client.chat(
                messages=llm_messages,
                model=model,
            )
        elif self._gateway is not None:
            gw_response = self._gateway.chat(
                messages=llm_messages,
                model=model,
            )
            response = LLMResponse(
                success=gw_response.success,
                text=gw_response.text,
                model=gw_response.model,
                provider="gateway",
                tokens_used=gw_response.tokens_used,
                latency_ms=gw_response.latency_ms,
                error=gw_response.error,
            )
        else:
            return ChatResult(
                request_text=message,
                redacted_request=redaction.redacted,
                response_text="",
                restored_response="",
                model=model,
                provider="anthropic",
                tokens_used=0,
                latency_ms=0,
                spans=redaction.spans,
                conversation_id=conv_id,
                error="No LLM provider configured. Set ANTHROPIC_API_KEY.",
                normalized_input=redaction.normalized_input,
            )

        restored = ""
        if response.success:
            restoration = self.restore(response.text, PrivacyMode.RESEARCH)
            restored = restoration.restored
            
            _logger.info_safe(
                "Chat response restored",
                tokens_found=len(restoration.tokens_found),
                tokens_unknown=len(restoration.tokens_unknown),
            )

        if self._conversations:
            spans_data = [
                {
                    "start": s.start,
                    "end": s.end,
                    "entity_type": s.entity_type,
                    "confidence": s.confidence,
                    "detector": s.detector,
                    "token": s.token,
                }
                for s in redaction.spans
            ] if redaction.spans else None
            
            self._conversations.add_message(
                conv_id=conv_id,
                role="user",
                content=message,
                redacted_content=redaction.redacted,
                spans=spans_data,
                model=model,
                provider=response.provider,
            )
            
            if response.success:
                self._conversations.add_message(
                    conv_id=conv_id,
                    role="assistant",
                    content=restored,
                    redacted_content=response.text,
                    model=response.model,
                    provider=response.provider,
                )
            
            if is_new_conversation and response.success:
                title = self.generate_title(redaction.redacted)
                self._conversations.update(conv_id, title=title)

        return ChatResult(
            request_text=message,
            redacted_request=redaction.redacted,
            response_text=response.text,
            restored_response=restored,
            model=response.model,
            provider=response.provider,
            tokens_used=response.tokens_used,
            latency_ms=response.latency_ms,
            spans=redaction.spans,
            conversation_id=conv_id,
            error=response.error,
            normalized_input=redaction.normalized_input,
        )
