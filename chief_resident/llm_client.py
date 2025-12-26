"""Direct LLM clients for multiple providers.

Supports:
- Anthropic Claude
- OpenAI (GPT-4, etc.)
- Google Gemini
- Azure OpenAI / Copilot
- Ollama (local)

Bypasses the BAA gateway for local development and personal use.
For production healthcare deployments, use the gateway client instead.
"""

import time
import os
import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Literal
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "gemini", "azure", "ollama"]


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


class LLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    provider: str = "unknown"
    
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], model: str) -> LLMResponse:
        """Send chat request."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if this client is configured and available."""
        pass
    
    def list_models(self) -> List[str]:
        """List available models. Override in subclasses."""
        return []


class AnthropicClient(LLMClient):
    """Direct Anthropic Claude API client."""
    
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
        
        if self.api_key:
            try:
                import anthropic
                self._client = anthropic.Anthropic(
                    api_key=self.api_key,
                    timeout=timeout,
                )
            except ImportError:
                logger.warning("anthropic package not installed: pip install anthropic")
    
    def is_available(self) -> bool:
        return self._client is not None
    
    def list_models(self) -> List[str]:
        return list(self.MODEL_MAP.keys())
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "claude-3.5-sonnet"
    ) -> LLMResponse:
        start = time.time()
        
        if not self.is_available():
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=(time.time() - start) * 1000,
                error="Anthropic client not available. Set ANTHROPIC_API_KEY.",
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
        if not self.is_available():
            yield None  # Signal completion with error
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


class OpenAIClient(LLMClient):
    """OpenAI API client (GPT-4, etc.)."""
    
    provider = "openai"
    
    MODELS = [
        "gpt-4o",
        "gpt-4o-mini", 
        "gpt-4-turbo",
        "gpt-4",
        "gpt-3.5-turbo",
        "o1-preview",
        "o1-mini",
    ]
    
    def __init__(self, api_key: Optional[str] = None, timeout: int = 120):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self._client = None
        
        if self.api_key:
            try:
                import openai
                self._client = openai.OpenAI(
                    api_key=self.api_key,
                    timeout=timeout,
                )
            except ImportError:
                logger.warning("openai package not installed: pip install openai")
    
    def is_available(self) -> bool:
        return self._client is not None
    
    def list_models(self) -> List[str]:
        return self.MODELS
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o"
    ) -> LLMResponse:
        start = time.time()
        
        if not self.is_available():
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=(time.time() - start) * 1000,
                error="OpenAI client not available. Set OPENAI_API_KEY.",
            )
        
        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=4096,
            )
            
            latency = (time.time() - start) * 1000
            text = response.choices[0].message.content if response.choices else ""
            tokens_used = response.usage.total_tokens if response.usage else 0
            
            return LLMResponse(
                success=True,
                text=text or "",
                model=model,
                provider=self.provider,
                tokens_used=tokens_used,
                latency_ms=latency,
            )
            
        except Exception as e:
            latency = (time.time() - start) * 1000
            logger.error(f"OpenAI API error: {e}")
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=latency,
                error=str(e),
            )


class GeminiClient(LLMClient):
    """Google Gemini API client."""
    
    provider = "gemini"
    
    MODELS = [
        "gemini-2.0-flash-exp",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-1.0-pro",
    ]
    
    def __init__(self, api_key: Optional[str] = None, timeout: int = 120):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self.timeout = timeout
        self._available = False
        
        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._genai = genai
                self._available = True
            except ImportError:
                logger.warning("google-generativeai package not installed: pip install google-generativeai")
    
    def is_available(self) -> bool:
        return self._available
    
    def list_models(self) -> List[str]:
        return self.MODELS
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "gemini-1.5-flash"
    ) -> LLMResponse:
        start = time.time()
        
        if not self.is_available():
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=(time.time() - start) * 1000,
                error="Gemini client not available. Set GOOGLE_API_KEY.",
            )
        
        try:
            # Convert messages to Gemini format
            gemini_model = self._genai.GenerativeModel(model)
            
            # Gemini uses a different format - convert from OpenAI style
            # Combine into a single prompt for simple cases
            history = []
            for msg in messages[:-1]:
                role = "user" if msg["role"] == "user" else "model"
                history.append({"role": role, "parts": [msg["content"]]})
            
            chat = gemini_model.start_chat(history=history)
            last_msg = messages[-1]["content"] if messages else ""
            
            response = chat.send_message(last_msg)
            
            latency = (time.time() - start) * 1000
            text = response.text if response else ""
            
            # Gemini doesn't always return token counts easily
            tokens_used = 0
            try:
                if hasattr(response, 'usage_metadata'):
                    tokens_used = (
                        response.usage_metadata.prompt_token_count +
                        response.usage_metadata.candidates_token_count
                    )
            except:
                pass
            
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
            logger.error(f"Gemini API error: {e}")
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=latency,
                error=str(e),
            )


class AzureOpenAIClient(LLMClient):
    """Azure OpenAI / Copilot API client."""
    
    provider = "azure"
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_version: str = "2024-02-15-preview",
        timeout: int = 120,
    ):
        self.api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        self.endpoint = endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        self.api_version = api_version
        self.timeout = timeout
        self._client = None
        
        if self.api_key and self.endpoint:
            try:
                import openai
                self._client = openai.AzureOpenAI(
                    api_key=self.api_key,
                    azure_endpoint=self.endpoint,
                    api_version=self.api_version,
                    timeout=timeout,
                )
            except ImportError:
                logger.warning("openai package not installed: pip install openai")
    
    def is_available(self) -> bool:
        return self._client is not None
    
    def list_models(self) -> List[str]:
        # Azure deployments are custom - return common ones
        return ["gpt-4o", "gpt-4", "gpt-35-turbo"]
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o"  # This is the deployment name in Azure
    ) -> LLMResponse:
        start = time.time()
        
        if not self.is_available():
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=(time.time() - start) * 1000,
                error="Azure OpenAI not available. Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT.",
            )
        
        try:
            response = self._client.chat.completions.create(
                model=model,  # deployment name
                messages=messages,
                max_tokens=4096,
            )
            
            latency = (time.time() - start) * 1000
            text = response.choices[0].message.content if response.choices else ""
            tokens_used = response.usage.total_tokens if response.usage else 0
            
            return LLMResponse(
                success=True,
                text=text or "",
                model=model,
                provider=self.provider,
                tokens_used=tokens_used,
                latency_ms=latency,
            )
            
        except Exception as e:
            latency = (time.time() - start) * 1000
            logger.error(f"Azure OpenAI API error: {e}")
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=latency,
                error=str(e),
            )


class OllamaClient(LLMClient):
    """Ollama local LLM client."""
    
    provider = "ollama"
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: int = 300,  # Local models can be slow
    ):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self._available: Optional[bool] = None
    
    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        
        try:
            import httpx
            with httpx.Client(timeout=5) as client:
                response = client.get(f"{self.base_url}/api/tags")
                self._available = response.status_code == 200
        except Exception:
            self._available = False
        
        return self._available
    
    def list_models(self) -> List[str]:
        """List available Ollama models."""
        try:
            import httpx
            with httpx.Client(timeout=10) as client:
                response = client.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.warning(f"Failed to list Ollama models: {e}")
        return []
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "llama3.2"
    ) -> LLMResponse:
        start = time.time()
        
        try:
            import httpx
        except ImportError:
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=(time.time() - start) * 1000,
                error="httpx package not installed: pip install httpx",
            )
        
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                    },
                )
                
                if response.status_code != 200:
                    return LLMResponse(
                        success=False,
                        text="",
                        model=model,
                        provider=self.provider,
                        tokens_used=0,
                        latency_ms=(time.time() - start) * 1000,
                        error=f"Ollama error: HTTP {response.status_code}",
                    )
                
                data = response.json()
                latency = (time.time() - start) * 1000
                
                return LLMResponse(
                    success=True,
                    text=data.get("message", {}).get("content", ""),
                    model=model,
                    provider=self.provider,
                    tokens_used=data.get("eval_count", 0),
                    latency_ms=latency,
                )
                
        except Exception as e:
            latency = (time.time() - start) * 1000
            logger.error(f"Ollama error: {e}")
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=self.provider,
                tokens_used=0,
                latency_ms=latency,
                error=str(e),
            )


class MultiLLMClient:
    """
    Unified client that routes to the appropriate provider based on model name.
    
    Model routing:
    - "claude-*" → Anthropic
    - "gpt-*", "o1-*" → OpenAI
    - "gemini-*" → Google Gemini
    - "azure:*" → Azure OpenAI (prefix with "azure:")
    - Everything else → Ollama (local)
    """
    
    def __init__(
        self,
        anthropic_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        azure_api_key: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        default_provider: Provider = "ollama",
    ):
        self.clients: Dict[str, LLMClient] = {
            "anthropic": AnthropicClient(api_key=anthropic_api_key),
            "openai": OpenAIClient(api_key=openai_api_key),
            "gemini": GeminiClient(api_key=google_api_key),
            "azure": AzureOpenAIClient(api_key=azure_api_key, endpoint=azure_endpoint),
            "ollama": OllamaClient(base_url=ollama_url),
        }
        self.default_provider = default_provider
    
    def get_provider(self, model: str) -> str:
        """Determine provider from model name."""
        model_lower = model.lower()
        
        if model_lower.startswith("azure:"):
            return "azure"
        elif model_lower.startswith("claude"):
            return "anthropic"
        elif model_lower.startswith(("gpt-", "o1-")):
            return "openai"
        elif model_lower.startswith("gemini"):
            return "gemini"
        else:
            return self.default_provider
    
    def get_client(self, provider: str) -> Optional[LLMClient]:
        """Get client for provider."""
        return self.clients.get(provider)
    
    def is_available(self, provider: Optional[str] = None) -> bool:
        """Check if any (or specific) provider is available."""
        if provider:
            client = self.clients.get(provider)
            return client.is_available() if client else False
        return any(c.is_available() for c in self.clients.values())
    
    def list_available_providers(self) -> List[str]:
        """List providers that are configured and available."""
        return [name for name, client in self.clients.items() if client.is_available()]
    
    def list_models(self, provider: Optional[str] = None) -> Dict[str, List[str]]:
        """List available models, optionally filtered by provider."""
        if provider:
            client = self.clients.get(provider)
            if client and client.is_available():
                return {provider: client.list_models()}
            return {}
        
        return {
            name: client.list_models()
            for name, client in self.clients.items()
            if client.is_available()
        }
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str,
        provider: Optional[str] = None,
    ) -> LLMResponse:
        """
        Send chat request to appropriate provider.
        
        Args:
            messages: List of {"role": "user"|"assistant", "content": "..."}
            model: Model name (e.g., "claude-3.5-sonnet", "gpt-4o", "llama3.2")
            provider: Override automatic provider detection
        
        Returns:
            LLMResponse
        """
        # Handle azure: prefix
        actual_model = model
        if model.lower().startswith("azure:"):
            actual_model = model[6:]  # Remove "azure:" prefix
        
        # Determine provider
        provider_name = provider or self.get_provider(model)
        client = self.clients.get(provider_name)
        
        if not client:
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=provider_name,
                tokens_used=0,
                latency_ms=0,
                error=f"Unknown provider: {provider_name}",
            )
        
        if not client.is_available():
            return LLMResponse(
                success=False,
                text="",
                model=model,
                provider=provider_name,
                tokens_used=0,
                latency_ms=0,
                error=f"Provider '{provider_name}' is not configured. Check API keys.",
            )
        
        return client.chat(messages, actual_model)
    
    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        model: str,
        provider: Optional[str] = None,
    ):
        """
        Stream chat response from appropriate provider.
        
        Currently only Anthropic supports streaming.
        Other providers will yield the full response as a single chunk.
        
        Yields text chunks. Final chunk is None.
        """
        # Handle azure: prefix
        actual_model = model
        if model.lower().startswith("azure:"):
            actual_model = model[6:]
        
        # Determine provider
        provider_name = provider or self.get_provider(model)
        client = self.clients.get(provider_name)
        
        if not client or not client.is_available():
            yield None
            return
        
        # Anthropic supports streaming
        if provider_name == "anthropic" and hasattr(client, 'chat_stream'):
            yield from client.chat_stream(messages, actual_model)
        else:
            # Fallback: get full response and yield as single chunk
            response = client.chat(messages, actual_model)
            if response.success:
                yield response.text
            yield None


# Convenience function
def create_llm_client(**kwargs) -> MultiLLMClient:
    """Create a MultiLLMClient with environment variables as defaults."""
    return MultiLLMClient(**kwargs)
