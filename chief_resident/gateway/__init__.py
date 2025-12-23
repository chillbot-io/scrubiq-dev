"""BAA gateway client for LLM routing."""

import time
from dataclasses import dataclass
from typing import Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


class GatewayError(Exception):
    """Gateway request failed."""
    pass


class GatewayTimeoutError(GatewayError):
    """Gateway request timed out."""
    pass


class GatewayAuthError(GatewayError):
    """Gateway authentication failed."""
    pass


class GatewayRateLimitError(GatewayError):
    """Gateway rate limited."""
    pass


class GatewayStubError(GatewayError):
    """Gateway client not configured (httpx missing)."""
    pass


@dataclass
class GatewayResponse:
    """Response from BAA gateway."""
    success: bool
    text: str
    model: str
    tokens_used: int
    latency_ms: float
    error: Optional[str] = None


# L4 FIX: Default allowed models - can be overridden in GatewayClient
DEFAULT_ALLOWED_MODELS = frozenset([
    "claude-3-opus",
    "claude-3-sonnet", 
    "claude-3-haiku",
    "claude-3.5-sonnet",
    "claude-3.5-haiku",
    # Add claude-4 when available
    "claude-sonnet-4",
    "claude-opus-4",
])


def validate_model(model: str, allowed_models: frozenset = None) -> bool:
    """Check if model is in allowed list."""
    models = allowed_models or DEFAULT_ALLOWED_MODELS
    return model in models


class GatewayClient:
    """
    Client for BAA-protected LLM gateway.
    
    The gateway receives only tokenized text - PHI never leaves
    the local environment.
    
    API contract:
        POST /v1/chat
        {
            "messages": [{"role": "user", "content": "tokenized text"}],
            "model": "claude-3-sonnet",
            "user_id": "hashed_user_id"
        }
    """

    def __init__(
        self,
        base_url: str,
        timeout_seconds: int = 30,
        user_id: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        allowed_models: frozenset = None,  # L4 FIX: Configurable model list
    ):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout_seconds
        self.user_id = user_id
        self.api_key = api_key
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.allowed_models = allowed_models or DEFAULT_ALLOWED_MODELS  # L4 FIX
        self._client = None
        self._httpx_available = False

        try:
            import httpx
            self._client = httpx.Client(timeout=timeout_seconds)
            self._httpx_available = True
        except ImportError:
            logger.warning("httpx not installed - gateway client will fail on requests")

    def _get_headers(self) -> Dict[str, str]:
        """Build request headers including auth if configured."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _validate_response(self, data: dict) -> Optional[str]:
        """
        Validate response schema. Returns error message if invalid.
        
        Expected schema:
        {
            "content": str,
            "model": str (optional),
            "usage": {"total_tokens": int} (optional)
        }
        """
        if not isinstance(data, dict):
            return "Response is not a JSON object"
        
        if "content" not in data:
            return "Response missing 'content' field"
        
        if not isinstance(data.get("content"), str):
            return "Response 'content' is not a string"
        
        # Optional fields - validate type if present
        if "usage" in data:
            usage = data["usage"]
            if not isinstance(usage, dict):
                return "Response 'usage' is not an object"
            if "total_tokens" in usage and not isinstance(usage["total_tokens"], int):
                return "Response 'usage.total_tokens' is not an integer"
        
        return None  # Valid

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "claude-3-sonnet"
    ) -> GatewayResponse:
        """
        Send chat request to gateway with retry logic.
        
        Args:
            messages: List of {"role": "user"|"assistant", "content": "..."}
            model: Model to use (must be in ALLOWED_MODELS)
        
        Returns:
            GatewayResponse
        
        Raises:
            GatewayStubError: If httpx not installed
            GatewayAuthError: If authentication fails
            ValueError: If model not in allowed list
        """
        start = time.time()

        # L4 FIX: Use instance's allowed_models
        if not validate_model(model, self.allowed_models):
            raise ValueError(f"Model '{model}' not in allowed list: {sorted(self.allowed_models)}")

        if self._client is None:
            # GW1 FIX: Stub now raises exception instead of returning success=True
            latency = (time.time() - start) * 1000
            raise GatewayStubError(
                "Gateway client not configured (httpx not installed). "
                "Install with: pip install httpx"
            )

        last_error: Optional[Exception] = None
        rate_limit_count = 0
        
        for attempt in range(self.max_retries):
            try:
                # GW2 FIX: Import httpx types for proper exception handling
                import httpx
                
                response = self._client.post(
                    f"{self.base_url}/v1/chat",
                    headers=self._get_headers(),
                    json={
                        "messages": messages,
                        "model": model,
                        "user_id": self.user_id,
                    }
                )
                
                # Handle specific HTTP errors
                if response.status_code == 401:
                    raise GatewayAuthError("Invalid API key")
                elif response.status_code == 429:
                    # GW3 FIX: Track rate limit errors properly
                    rate_limit_count += 1
                    wait_time = self.retry_delay * (2 ** attempt)
                    last_error = GatewayRateLimitError(
                        f"Rate limited ({rate_limit_count} times). "
                        f"Retry-After: {response.headers.get('Retry-After', 'unknown')}"
                    )
                    logger.warning(f"Rate limited, waiting {wait_time}s before retry")
                    time.sleep(wait_time)
                    continue
                elif response.status_code >= 500:
                    # Server error - retry
                    wait_time = self.retry_delay * (2 ** attempt)
                    last_error = GatewayError(f"Server error: HTTP {response.status_code}")
                    logger.warning(f"Server error {response.status_code}, retrying in {wait_time}s")
                    time.sleep(wait_time)
                    continue
                
                response.raise_for_status()
                data = response.json()

                # GW4 FIX: Validate response schema
                validation_error = self._validate_response(data)
                if validation_error:
                    last_error = GatewayError(f"Invalid response schema: {validation_error}")
                    logger.warning(f"Response validation failed: {validation_error}")
                    break  # Don't retry malformed responses

                latency = (time.time() - start) * 1000
                return GatewayResponse(
                    success=True,
                    text=data.get("content", ""),
                    model=data.get("model", model),
                    tokens_used=data.get("usage", {}).get("total_tokens", 0),
                    latency_ms=latency,
                )

            except GatewayAuthError:
                raise  # Don't retry auth errors
            except httpx.TimeoutException as e:
                # GW2 FIX: Catch correct httpx exception type
                last_error = GatewayTimeoutError(f"Request timed out: {e}")
                logger.warning(f"Timeout on attempt {attempt + 1}/{self.max_retries}")
            except httpx.ConnectError as e:
                last_error = GatewayError(f"Connection failed: {e}")
                logger.warning(f"Connection error on attempt {attempt + 1}/{self.max_retries}")
            except httpx.HTTPStatusError as e:
                last_error = GatewayError(f"HTTP error: {e}")
                logger.warning(f"HTTP error on attempt {attempt + 1}/{self.max_retries}")
            except ValueError as e:
                # JSON decode error
                last_error = GatewayError(f"Invalid response: {e}")
                break  # Don't retry malformed responses
            
            # Wait before retry
            if attempt < self.max_retries - 1:
                time.sleep(self.retry_delay * (2 ** attempt))

        # All retries exhausted
        latency = (time.time() - start) * 1000
        error_msg = str(last_error) if last_error else "Unknown error"
        logger.error(f"Gateway request failed after {self.max_retries} attempts: {error_msg}")
        
        return GatewayResponse(
            success=False,
            text="",
            model=model,
            tokens_used=0,
            latency_ms=latency,
            error=error_msg,
        )

    def close(self):
        """Close the HTTP client."""
        if self._client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
