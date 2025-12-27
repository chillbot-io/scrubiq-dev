"""Anthropic Claude LLM client.

LAZY LOADING: The anthropic SDK (~6s import time) is deferred until first use.
This allows unlock() to return immediately while the SDK loads in background.
"""

import time
import os
import logging
from dataclasses import dataclass
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Response from LLM."""
    success: bool
    text: str
    model: str
    provider: str
    tokens_used: int
    latency_ms: float
    error: Optional[str] = None


class AnthropicClient:
    """Direct Anthropic Claude API client.
    
    LAZY LOADING: SDK is imported on first _ensure_client() call, not in __init__.
    This is called either explicitly via initialize() or implicitly on first chat().
    """
    
    provider = "anthropic"
    
    # Model mapping: friendly names to API model IDs
    MODEL_MAP = {
        "claude-3-opus": "claude-3-opus-20240229",
        "claude-3-sonnet": "claude-3-sonnet-20240229",
        "claude-3-haiku": "claude-3-haiku-20240307",
        "claude-3.5-sonnet": "claude-3-5-sonnet-20241022",
        "claude-3.5-haiku": "claude-3-5-haiku-20241022",
        "claude-sonnet-4": "claude-sonnet-4-20250514",
        "claude-opus-4": "claude-opus-4-20250514",
    }
    
    def __init__(self, api_key: Optional[str] = None, timeout: int = 120):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.timeout = timeout
        self._client = None
        self._initialized = False
        self._init_error: Optional[str] = None
    
    def initialize(self) -> bool:
        """
        Explicitly initialize the client (import SDK, create client).
        
        Call this from a background thread to avoid blocking.
        Returns True if successful.
        """
        return self._ensure_client()
    
    def _ensure_client(self) -> bool:
        """Lazy-initialize the client. Thread-safe for single init."""
        if self._initialized:
            return self._client is not None
        
        self._initialized = True
        
        if not self.api_key:
            self._init_error = "ANTHROPIC_API_KEY not set"
            logger.warning(self._init_error)
            return False
        
        try:
            logger.info("Importing anthropic SDK...")
            import anthropic
            logger.info("Creating Anthropic client...")
            self._client = anthropic.Anthropic(
                api_key=self.api_key,
                timeout=self.timeout,
            )
            logger.info("Anthropic client ready")
            return True
        except ImportError:
            self._init_error = "anthropic package not installed: pip install anthropic"
            logger.warning(self._init_error)
            return False
        except Exception as e:
            self._init_error = str(e)
            logger.error(f"Anthropic client init failed: {e}")
            return False
    
    def is_available(self) -> bool:
        """Check if client is configured (has API key)."""
        return bool(self.api_key)
    
    def is_ready(self) -> bool:
        """Check if client is fully initialized and ready to use."""
        return self._client is not None
    
    def list_models(self) -> List[str]:
        return list(self.MODEL_MAP.keys())
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "claude-3.5-sonnet"
    ) -> LLMResponse:
        start = time.time()
        
        # Ensure client is initialized (will be instant if already done)
        if not self._ensure_client():
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=(time.time() - start) * 1000,
                error=self._init_error or "Anthropic client not available",
            )
        
        # Map friendly name to API model ID
        api_model = self.MODEL_MAP.get(model, model)
        
        # Extract system message (Anthropic API uses separate system param)
        system_content = None
        chat_messages = []
        for msg in messages:
            if msg.get("role") == "system":
                system_content = msg.get("content", "")
            else:
                chat_messages.append(msg)
        
        try:
            # Build request kwargs
            request_kwargs = {
                "model": api_model,
                "max_tokens": 4096,
                "messages": chat_messages,
            }
            if system_content:
                request_kwargs["system"] = system_content
            
            response = self._client.messages.create(**request_kwargs)
            
            latency = (time.time() - start) * 1000
            text = response.content[0].text if response.content else ""
            tokens_used = (response.usage.input_tokens + response.usage.output_tokens)
            
            return LLMResponse(
                success=True,
                text=text,
                model=model,
                provider=self.provider,
                tokens_used=tokens_used,
                latency_ms=latency,
            )
            
        except Exception as e:
            latency = (time.time() - start) * 1000
            logger.error(f"Anthropic API error: {e}")
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=latency,
                error=str(e),
            )
    
    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        model: str = "claude-3.5-sonnet"
    ):
        """
        Stream chat response from Claude.
        
        Yields text chunks as they arrive.
        Final chunk will be None to signal completion.
        """
        # Ensure client is initialized
        if not self._ensure_client():
            yield None
            return
        
        # Map friendly name to API model ID
        api_model = self.MODEL_MAP.get(model, model)
        
        # Extract system message
        system_content = None
        chat_messages = []
        for msg in messages:
            if msg.get("role") == "system":
                system_content = msg.get("content", "")
            else:
                chat_messages.append(msg)
        
        try:
            # Build request kwargs
            request_kwargs = {
                "model": api_model,
                "max_tokens": 4096,
                "messages": chat_messages,
            }
            if system_content:
                request_kwargs["system"] = system_content
            
            # Use streaming API
            with self._client.messages.stream(**request_kwargs) as stream:
                for text in stream.text_stream:
                    yield text
            
            # Signal completion
            yield None
            
        except Exception as e:
            logger.error(f"Anthropic streaming error: {e}")
            yield None
