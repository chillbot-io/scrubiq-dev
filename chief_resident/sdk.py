"""
Chief Resident SDK - Privacy Infrastructure That Just Works.

Simple API:
    from chief_resident import redact, restore, scan
    
    safe_text = redact("Patient John Smith, SSN 123-45-6789")
    # → "Patient [NAME_1], SSN [SSN_1]"

Full control:
    from chief_resident import Redactor
    
    r = Redactor(
        confidence_threshold=0.9,
        allowlist=["Mayo Clinic", "Tylenol"],
    )
    result = r.redact(text)

Configuration hierarchy: Defaults → Environment → Constructor → Per-call
"""

from __future__ import annotations

import logging
import os
import time
import secrets
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union, Set
from pathlib import Path

logger = logging.getLogger(__name__)


# =============================================================================
# RESULT TYPES - Rich, Inspectable Returns
# =============================================================================

@dataclass
class RedactionResult:
    """
    Result of redacting text.
    
    Attributes:
        text: The redacted text with tokens like [NAME_1]
        spans: List of detected PHI spans with metadata
        tokens: List of tokens created, e.g. ["[NAME_1]", "[SSN_1]"]
        mapping: Token to original value mapping (for restore)
        stats: Processing statistics
    """
    text: str
    spans: List["Span"]
    tokens: List[str]
    mapping: Dict[str, str]  # {token: original_value}
    stats: Dict[str, Any] = field(default_factory=dict)
    warning: Optional[str] = None
    error: Optional[str] = None
    
    # Internal: normalized input (spans reference these positions)
    _normalized_input: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "text": self.text,
            "spans": [
                {
                    "start": s.start,
                    "end": s.end,
                    "type": s.entity_type,
                    "confidence": s.confidence,
                    "token": s.token,
                }
                for s in self.spans
            ],
            "tokens": self.tokens,
            "stats": self.stats,
            "warning": self.warning,
            "error": self.error,
        }
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        import json
        return json.dumps(self.to_dict())
    
    def __repr__(self) -> str:
        return (
            f"RedactionResult(text='{self.text[:50]}{'...' if len(self.text) > 50 else ''}', "
            f"spans={len(self.spans)}, tokens={len(self.tokens)})"
        )


@dataclass
class ScanResult:
    """
    Result of scanning text for PHI (detection only, no tokenization).
    
    Attributes:
        spans: List of detected PHI spans
        stats: Processing statistics
    """
    spans: List["Span"]
    stats: Dict[str, Any] = field(default_factory=dict)
    warning: Optional[str] = None
    error: Optional[str] = None
    
    @property
    def has_phi(self) -> bool:
        """True if any PHI was detected."""
        return len(self.spans) > 0
    
    @property
    def types_found(self) -> Set[str]:
        """Set of entity types found."""
        return {s.entity_type for s in self.spans}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "has_phi": self.has_phi,
            "spans": [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "type": s.entity_type,
                    "confidence": s.confidence,
                    "detector": s.detector,
                }
                for s in self.spans
            ],
            "types_found": list(self.types_found),
            "stats": self.stats,
        }
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        import json
        return json.dumps(self.to_dict())


@dataclass  
class ChatResult:
    """
    Result of redact → LLM → restore chat flow.
    
    Attributes:
        response: The restored response with original PHI
        redacted_prompt: What was sent to the LLM
        redacted_response: Raw LLM response (with tokens)
        model: Model used
        tokens_used: Token count from LLM
        latency_ms: Total processing time
    """
    response: str  # Final restored response
    redacted_prompt: str
    redacted_response: str
    model: str
    provider: str
    tokens_used: int
    latency_ms: float
    spans: List["Span"]
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "response": self.response,
            "redacted_prompt": self.redacted_prompt,
            "model": self.model,
            "provider": self.provider,
            "tokens_used": self.tokens_used,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


# =============================================================================
# CONFIGURATION
# =============================================================================

def _env_bool(key: str, default: bool = False) -> bool:
    """Get boolean from environment variable."""
    val = os.environ.get(key, "").lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(key: str, default: float) -> float:
    """Get float from environment variable."""
    val = os.environ.get(key)
    if val:
        try:
            return float(val)
        except ValueError:
            pass
    return default


def _env_int(key: str, default: int) -> int:
    """Get int from environment variable."""
    val = os.environ.get(key)
    if val:
        try:
            return int(val)
        except ValueError:
            pass
    return default


def _env_list(key: str, default: Optional[List[str]] = None) -> Optional[List[str]]:
    """Get comma-separated list from environment variable."""
    val = os.environ.get(key)
    if val:
        return [item.strip() for item in val.split(",") if item.strip()]
    return default


@dataclass
class RedactorConfig:
    """
    Redactor configuration with sensible defaults.
    
    All settings can be overridden via environment variables prefixed with
    CHIEF_RESIDENT_, e.g. CHIEF_RESIDENT_THRESHOLD=0.9
    """
    # Detection thresholds
    confidence_threshold: float = 0.85
    thresholds: Optional[Dict[str, float]] = None  # Per-type: {"NAME": 0.7, "SSN": 0.99}
    
    # What to detect
    entity_types: Optional[List[str]] = None  # None = all types
    exclude_types: Optional[List[str]] = None  # Exclude specific types
    
    # Allowlist (skip these values)
    allowlist: Optional[List[str]] = None
    allowlist_file: Optional[str] = None
    
    # Custom patterns (highest priority)
    patterns: Optional[Dict[str, str]] = None  # {"MRN": r"MRN-\d{8}"}
    
    # Behavior
    safe_harbor: bool = True  # Apply HIPAA Safe Harbor transforms
    coreference: bool = True  # Resolve pronouns
    
    # Performance
    device: str = "auto"  # "auto", "cuda", "cpu"
    workers: int = 1  # Parallel inference workers
    
    # Review queue
    review_threshold: float = 0.7  # Flag uncertain detections
    
    @classmethod
    def from_env(cls) -> "RedactorConfig":
        """Load configuration from environment variables."""
        return cls(
            confidence_threshold=_env_float("CHIEF_RESIDENT_THRESHOLD", 0.85),
            safe_harbor=_env_bool("CHIEF_RESIDENT_SAFE_HARBOR", True),
            coreference=_env_bool("CHIEF_RESIDENT_COREFERENCE", True),
            device=os.environ.get("CHIEF_RESIDENT_DEVICE", "auto"),
            workers=_env_int("CHIEF_RESIDENT_WORKERS", 1),
            review_threshold=_env_float("CHIEF_RESIDENT_REVIEW_THRESHOLD", 0.7),
            allowlist=_env_list("CHIEF_RESIDENT_ALLOWLIST"),
            entity_types=_env_list("CHIEF_RESIDENT_ENTITY_TYPES"),
            exclude_types=_env_list("CHIEF_RESIDENT_EXCLUDE_TYPES"),
        )


# =============================================================================
# REDACTOR - The Core SDK Class
# =============================================================================

class Redactor:
    """
    Privacy infrastructure that just works.
    
    Lightweight, stateless redaction without requiring PIN/persistence.
    Tokens are stored in-memory for the lifetime of the instance.
    
    For persistent token storage and audit logging, use ChiefResident instead.
    
    Example:
        r = Redactor()
        result = r.redact("Patient John Smith, DOB 01/15/1980")
        print(result.text)  # "Patient [NAME_1], DOB [DATE_1]"
        
        original = r.restore(result.text, result.mapping)
        print(original)  # "Patient John Smith, DOB 01/15/1980"
    
    Configuration:
        r = Redactor(
            confidence_threshold=0.9,
            allowlist=["Mayo Clinic"],
            entity_types=["NAME", "SSN", "DOB"],
            device="cuda",
        )
    """
    
    def __init__(
        self,
        # Thresholds
        confidence_threshold: Optional[float] = None,
        thresholds: Optional[Dict[str, float]] = None,
        # What to detect
        entity_types: Optional[List[str]] = None,
        exclude_types: Optional[List[str]] = None,
        # Allowlist
        allowlist: Optional[List[str]] = None,
        allowlist_file: Optional[str] = None,
        # Custom patterns
        patterns: Optional[Dict[str, str]] = None,
        # Behavior
        safe_harbor: Optional[bool] = None,
        coreference: Optional[bool] = None,
        # Performance
        device: Optional[str] = None,
        workers: Optional[int] = None,
        # Review
        review_threshold: Optional[float] = None,
        # Or pass a complete config
        config: Optional[RedactorConfig] = None,
    ):
        """
        Initialize Redactor with configuration.
        
        Configuration priority: Constructor args → Environment → Defaults
        """
        # Start with environment config
        self._config = config or RedactorConfig.from_env()
        
        # Override with constructor args
        if confidence_threshold is not None:
            self._config.confidence_threshold = confidence_threshold
        if thresholds is not None:
            self._config.thresholds = thresholds
        if entity_types is not None:
            self._config.entity_types = entity_types
        if exclude_types is not None:
            self._config.exclude_types = exclude_types
        if allowlist is not None:
            self._config.allowlist = allowlist
        if allowlist_file is not None:
            self._config.allowlist_file = allowlist_file
        if patterns is not None:
            self._config.patterns = patterns
        if safe_harbor is not None:
            self._config.safe_harbor = safe_harbor
        if coreference is not None:
            self._config.coreference = coreference
        if device is not None:
            self._config.device = device
        if workers is not None:
            self._config.workers = workers
        if review_threshold is not None:
            self._config.review_threshold = review_threshold
        
        # Session ID for token namespacing
        self._session_id = secrets.token_hex(8)
        
        # In-memory token storage: {token: {"original": value, "type": entity_type}}
        self._tokens: Dict[str, Dict[str, str]] = {}
        self._token_counters: Dict[str, int] = {}  # {entity_type: count}
        
        # Lazy-loaded components
        self._detectors = None
        self._models_loaded = False
        
        # Thread pool for async operations
        self._executor: Optional[ThreadPoolExecutor] = None
        
        # Load allowlist from file if specified
        self._allowlist_set: Set[str] = set(self._config.allowlist or [])
        if self._config.allowlist_file:
            self._load_allowlist_file(self._config.allowlist_file)
    
    def _load_allowlist_file(self, path: str) -> None:
        """Load allowlist entries from file (one per line)."""
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        self._allowlist_set.add(line)
            logger.info(f"Loaded {len(self._allowlist_set)} allowlist entries from {path}")
        except Exception as e:
            logger.warning(f"Failed to load allowlist file {path}: {e}")
    
    def _ensure_detectors(self) -> None:
        """Lazy-load detection models."""
        if self._detectors is not None:
            return
        
        from .detectors.orchestrator import DetectorOrchestrator
        from .config import Config
        
        config = Config()
        self._detectors = DetectorOrchestrator(config)
        self._models_loaded = True
        logger.info("Detection models loaded")
    
    def _get_token(self, entity_type: str, original_value: str) -> str:
        """Get or create a token for a value."""
        # Normalize type for token naming
        base_type = entity_type.split("_")[0].upper()
        
        # Check if we already have a token for this exact value
        for token, data in self._tokens.items():
            if data["original"].lower() == original_value.lower():
                return token
        
        # Create new token
        count = self._token_counters.get(base_type, 0) + 1
        self._token_counters[base_type] = count
        token = f"[{base_type}_{count}]"
        
        self._tokens[token] = {
            "original": original_value,
            "type": entity_type,
        }
        
        return token
    
    def redact(
        self,
        text: str,
        *,
        confidence_threshold: Optional[float] = None,
        entity_types: Optional[List[str]] = None,
        exclude_types: Optional[List[str]] = None,
        allowlist: Optional[List[str]] = None,
        safe_harbor: Optional[bool] = None,
    ) -> RedactionResult:
        """
        Detect and redact PHI/PII from text.
        
        Args:
            text: Input text to redact
            confidence_threshold: Override confidence threshold for this call
            entity_types: Override entity types to detect
            exclude_types: Override types to exclude
            allowlist: Additional allowlist entries for this call
            safe_harbor: Override safe harbor setting
        
        Returns:
            RedactionResult with redacted text, spans, and token mapping
        
        Example:
            result = r.redact("Patient John Smith, SSN 123-45-6789")
            print(result.text)  # "Patient [NAME_1], SSN [SSN_1]"
        """
        start_time = time.perf_counter()
        
        # Handle empty/None input gracefully
        if not text:
            return RedactionResult(
                text="",
                spans=[],
                tokens=[],
                mapping={},
                stats={"time_ms": 0},
                warning="Empty input",
            )
        
        try:
            # Ensure models are loaded
            self._ensure_detectors()
            
            # Normalize text
            from .pipeline.normalizer import normalize_text
            normalized = normalize_text(text)
            
            # Detect PHI
            spans = self._detectors.detect(normalized)
            
            # Apply per-call overrides
            threshold = confidence_threshold or self._config.confidence_threshold
            types_filter = entity_types or self._config.entity_types
            types_exclude = exclude_types or self._config.exclude_types
            
            # Build combined allowlist
            call_allowlist = self._allowlist_set.copy()
            if allowlist:
                call_allowlist.update(allowlist)
            
            # Filter spans
            filtered_spans = []
            for span in spans:
                # Confidence filter
                if span.confidence < threshold:
                    continue
                
                # Type filter (include)
                if types_filter and span.entity_type not in types_filter:
                    continue
                
                # Type filter (exclude)
                if types_exclude and span.entity_type in types_exclude:
                    continue
                
                # Allowlist filter
                if span.text.lower() in {a.lower() for a in call_allowlist}:
                    continue
                
                # Per-type threshold
                if self._config.thresholds:
                    type_threshold = self._config.thresholds.get(span.entity_type)
                    if type_threshold and span.confidence < type_threshold:
                        continue
                
                filtered_spans.append(span)
            
            # Merge overlapping spans
            from .pipeline.merger import merge_spans
            merged_spans = merge_spans(filtered_spans)
            
            # Apply Safe Harbor if enabled
            use_safe_harbor = safe_harbor if safe_harbor is not None else self._config.safe_harbor
            if use_safe_harbor:
                from .pipeline.safe_harbor import apply_safe_harbor
                merged_spans = apply_safe_harbor(merged_spans, normalized)
            
            # Tokenize - replace PHI with tokens
            tokens_created = []
            mapping = {}
            redacted = normalized
            
            # Process spans in reverse order to preserve positions
            for span in sorted(merged_spans, key=lambda s: s.start, reverse=True):
                token = self._get_token(span.entity_type, span.text)
                span.token = token
                tokens_created.append(token)
                mapping[token] = span.text
                
                # Replace in text
                redacted = redacted[:span.start] + token + redacted[span.end:]
            
            tokens_created.reverse()  # Restore original order
            
            elapsed = (time.perf_counter() - start_time) * 1000
            
            return RedactionResult(
                text=redacted,
                spans=merged_spans,
                tokens=tokens_created,
                mapping=mapping,
                stats={
                    "time_ms": round(elapsed, 2),
                    "detections": len(merged_spans),
                    "filtered": len(spans) - len(merged_spans),
                },
                _normalized_input=normalized,
            )
            
        except Exception as e:
            logger.exception(f"Redaction failed: {e}")
            elapsed = (time.perf_counter() - start_time) * 1000
            return RedactionResult(
                text=text,  # Return original on error
                spans=[],
                tokens=[],
                mapping={},
                stats={"time_ms": round(elapsed, 2)},
                error=str(e),
            )
    
    def restore(
        self,
        text: str,
        mapping: Optional[Dict[str, str]] = None,
    ) -> str:
        """
        Restore tokens to original values.
        
        Args:
            text: Text containing tokens like [NAME_1]
            mapping: Token to value mapping. If None, uses internal token store.
        
        Returns:
            Text with tokens replaced by original values
        
        Example:
            original = r.restore("[NAME_1] has SSN [SSN_1]", result.mapping)
        """
        if not text:
            return ""
        
        # Use provided mapping or fall back to internal store
        token_map = mapping or {t: d["original"] for t, d in self._tokens.items()}
        
        result = text
        for token, value in token_map.items():
            result = result.replace(token, value)
        
        return result
    
    def scan(
        self,
        text: str,
        *,
        confidence_threshold: Optional[float] = None,
        entity_types: Optional[List[str]] = None,
    ) -> ScanResult:
        """
        Scan text for PHI without tokenization.
        
        Use this when you only need to detect PHI, not replace it.
        Faster than redact() as it skips tokenization steps.
        
        Args:
            text: Text to scan
            confidence_threshold: Minimum confidence (default from config)
            entity_types: Only detect these types (default: all)
        
        Returns:
            ScanResult with detected spans
        
        Example:
            result = r.scan("Patient John Smith")
            if result.has_phi:
                print(f"Found PHI: {result.types_found}")
        """
        start_time = time.perf_counter()
        
        if not text:
            return ScanResult(
                spans=[],
                stats={"time_ms": 0},
                warning="Empty input",
            )
        
        try:
            self._ensure_detectors()
            
            from .pipeline.normalizer import normalize_text
            normalized = normalize_text(text)
            
            spans = self._detectors.detect(normalized)
            
            # Apply filters
            threshold = confidence_threshold or self._config.confidence_threshold
            types_filter = entity_types or self._config.entity_types
            
            filtered = [
                s for s in spans
                if s.confidence >= threshold
                and (not types_filter or s.entity_type in types_filter)
            ]
            
            elapsed = (time.perf_counter() - start_time) * 1000
            
            return ScanResult(
                spans=filtered,
                stats={
                    "time_ms": round(elapsed, 2),
                    "total_detected": len(spans),
                    "after_filter": len(filtered),
                },
            )
            
        except Exception as e:
            logger.exception(f"Scan failed: {e}")
            elapsed = (time.perf_counter() - start_time) * 1000
            return ScanResult(
                spans=[],
                stats={"time_ms": round(elapsed, 2)},
                error=str(e),
            )
    
    def chat(
        self,
        message: str,
        *,
        model: str = "claude-sonnet-4-20250514",
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> ChatResult:
        """
        Send message through redact → LLM → restore pipeline.
        
        Args:
            message: User message (will be redacted before sending)
            model: Model name (default: claude-sonnet-4-20250514)
            provider: Provider name (anthropic, openai, etc.)
            api_key: API key (or use ANTHROPIC_API_KEY env var)
            system_prompt: Custom system prompt
        
        Returns:
            ChatResult with restored response
        
        Example:
            result = r.chat("Summarize John Smith's condition")
            print(result.response)  # Response with "John Smith" restored
        """
        start_time = time.perf_counter()
        
        try:
            # Redact the user message
            redact_result = self.redact(message)
            
            if redact_result.error:
                return ChatResult(
                    response="",
                    redacted_prompt=message,
                    redacted_response="",
                    model=model,
                    provider=provider or "unknown",
                    tokens_used=0,
                    latency_ms=0,
                    spans=[],
                    error=f"Redaction failed: {redact_result.error}",
                )
            
            # Call LLM with redacted text
            from .llm_client import create_client
            
            client = create_client(
                provider=provider,
                api_key=api_key,
                model=model,
            )
            
            llm_response = client.chat(
                messages=[{"role": "user", "content": redact_result.text}],
                model=model,
                system=system_prompt,
            )
            
            if not llm_response.success:
                return ChatResult(
                    response="",
                    redacted_prompt=redact_result.text,
                    redacted_response="",
                    model=model,
                    provider=llm_response.provider,
                    tokens_used=0,
                    latency_ms=(time.perf_counter() - start_time) * 1000,
                    spans=redact_result.spans,
                    error=llm_response.error,
                )
            
            # Restore tokens in LLM response
            restored = self.restore(llm_response.text, redact_result.mapping)
            
            elapsed = (time.perf_counter() - start_time) * 1000
            
            return ChatResult(
                response=restored,
                redacted_prompt=redact_result.text,
                redacted_response=llm_response.text,
                model=model,
                provider=llm_response.provider,
                tokens_used=llm_response.usage.get("total_tokens", 0) if llm_response.usage else 0,
                latency_ms=round(elapsed, 2),
                spans=redact_result.spans,
            )
            
        except Exception as e:
            logger.exception(f"Chat failed: {e}")
            elapsed = (time.perf_counter() - start_time) * 1000
            return ChatResult(
                response="",
                redacted_prompt=message,
                redacted_response="",
                model=model,
                provider=provider or "unknown",
                tokens_used=0,
                latency_ms=round(elapsed, 2),
                spans=[],
                error=str(e),
            )
    
    # =========================================================================
    # ASYNC METHODS
    # =========================================================================
    
    async def aredact(
        self,
        text: str,
        **kwargs,
    ) -> RedactionResult:
        """Async version of redact(). Same parameters."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._get_executor(),
            lambda: self.redact(text, **kwargs),
        )
    
    async def arestore(
        self,
        text: str,
        mapping: Optional[Dict[str, str]] = None,
    ) -> str:
        """Async version of restore(). Same parameters."""
        # restore() is fast, no need for executor
        return self.restore(text, mapping)
    
    async def ascan(
        self,
        text: str,
        **kwargs,
    ) -> ScanResult:
        """Async version of scan(). Same parameters."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._get_executor(),
            lambda: self.scan(text, **kwargs),
        )
    
    async def achat(
        self,
        message: str,
        **kwargs,
    ) -> ChatResult:
        """Async version of chat(). Same parameters."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._get_executor(),
            lambda: self.chat(message, **kwargs),
        )
    
    def _get_executor(self) -> ThreadPoolExecutor:
        """Get or create thread pool executor."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._config.workers,
                thread_name_prefix="chief-resident-",
            )
        return self._executor
    
    # =========================================================================
    # UTILITIES
    # =========================================================================
    
    def clear_tokens(self) -> None:
        """Clear all stored tokens. Use between unrelated documents."""
        self._tokens.clear()
        self._token_counters.clear()
        self._session_id = secrets.token_hex(8)
    
    @property
    def token_count(self) -> int:
        """Number of tokens in memory."""
        return len(self._tokens)
    
    @property
    def config(self) -> RedactorConfig:
        """Current configuration."""
        return self._config
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, *args):
        """Context manager exit - cleanup resources."""
        if self._executor:
            self._executor.shutdown(wait=False)
            self._executor = None
    
    def close(self) -> None:
        """Explicitly close and cleanup resources."""
        self.__exit__()


# =============================================================================
# MODULE-LEVEL CONVENIENCE FUNCTIONS
# =============================================================================

# Default instance (lazy-loaded)
_default_redactor: Optional[Redactor] = None


def _get_default() -> Redactor:
    """Get or create the default Redactor instance."""
    global _default_redactor
    if _default_redactor is None:
        _default_redactor = Redactor()
    return _default_redactor


def redact(
    text: str,
    *,
    confidence_threshold: Optional[float] = None,
    entity_types: Optional[List[str]] = None,
    exclude_types: Optional[List[str]] = None,
    allowlist: Optional[List[str]] = None,
    safe_harbor: Optional[bool] = None,
) -> RedactionResult:
    """
    Redact PHI/PII from text.
    
    This is the simplest way to use Chief Resident:
    
        from chief_resident import redact
        result = redact("Patient John Smith, SSN 123-45-6789")
        print(result.text)  # "Patient [NAME_1], SSN [SSN_1]"
    
    For more control, use the Redactor class directly.
    
    Args:
        text: Input text to redact
        confidence_threshold: Minimum confidence (default: 0.85)
        entity_types: Only detect these types (default: all)
        exclude_types: Exclude these types
        allowlist: Values to skip
        safe_harbor: Apply HIPAA Safe Harbor transforms (default: True)
    
    Returns:
        RedactionResult with redacted text, spans, and token mapping
    """
    return _get_default().redact(
        text,
        confidence_threshold=confidence_threshold,
        entity_types=entity_types,
        exclude_types=exclude_types,
        allowlist=allowlist,
        safe_harbor=safe_harbor,
    )


def restore(text: str, mapping: Dict[str, str]) -> str:
    """
    Restore tokens to original values.
    
        original = restore(result.text, result.mapping)
    
    Args:
        text: Text with tokens like [NAME_1]
        mapping: Token to value mapping from redact() result
    
    Returns:
        Text with original values restored
    """
    return _get_default().restore(text, mapping)


def scan(
    text: str,
    *,
    confidence_threshold: Optional[float] = None,
    entity_types: Optional[List[str]] = None,
) -> ScanResult:
    """
    Scan text for PHI without tokenization.
    
        result = scan("Patient John Smith")
        if result.has_phi:
            print(f"Found: {result.types_found}")
    
    Args:
        text: Text to scan
        confidence_threshold: Minimum confidence
        entity_types: Only detect these types
    
    Returns:
        ScanResult with detected spans
    """
    return _get_default().scan(
        text,
        confidence_threshold=confidence_threshold,
        entity_types=entity_types,
    )


def chat(
    message: str,
    *,
    model: str = "claude-sonnet-4-20250514",
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ChatResult:
    """
    Send message through redact → LLM → restore pipeline.
    
        result = chat("Summarize John Smith's condition")
        print(result.response)  # Response with "John Smith" restored
    
    Args:
        message: User message
        model: LLM model name
        provider: Provider (anthropic, openai, etc.)
        api_key: API key (or use env var)
    
    Returns:
        ChatResult with restored response
    """
    return _get_default().chat(
        message,
        model=model,
        provider=provider,
        api_key=api_key,
    )


# =============================================================================
# TYPE EXPORTS (for type hints)
# =============================================================================

# Re-export Span for type hints
from .types import Span

__all__ = [
    # Main class
    "Redactor",
    "RedactorConfig",
    # Result types
    "RedactionResult",
    "ScanResult", 
    "ChatResult",
    # Top-level functions
    "redact",
    "restore",
    "scan",
    "chat",
    # Types
    "Span",
]
