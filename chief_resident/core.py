"""Chief Resident core orchestrator."""

import hashlib
import logging
import secrets
import threading
import time

logger = logging.getLogger(__name__)
from dataclasses import dataclass
from typing import Optional, List, Dict

from .config import Config
from .types import Span, PrivacyMode, AuditEventType, UploadResult
from .constants import (
    CROSS_CONVERSATION_CONTEXT_COUNT,
    MIN_RESPONSE_TIME_MS,
    PRELOAD_WAIT_TIMEOUT,
)
from .crypto import KeyManager
from .crypto.kdf import SCRYPT_N_MAX
from .storage import Database, TokenStore, AuditLog, ConversationStore, Conversation, Message
from .auth.pin import PinManager
from .auth.timeout import SessionTimeout
from .pipeline.normalizer import normalize_text
from .pipeline.merger import merge_spans, normalize_name_types
from .pipeline.repeats import expand_repeated_values
from .pipeline.geo_signals import load_geo_signals, should_redact_facility
# LAZY IMPORT: from .pipeline.coref import resolve_coreferences  # Loaded in redact()
from .pipeline.safe_harbor import apply_safe_harbor
from .pipeline.allowlist import apply_allowlist
from .pipeline.tokenizer import tokenize
from .pipeline.restorer import restore
# LAZY IMPORT: from .detectors.orchestrator import DetectorOrchestrator  # Loaded in background thread
from .gateway import GatewayClient
from .llm_client import OpenAIClient, AnthropicClient, LLMResponse
from .review import ReviewQueue
# LAZY IMPORT: from .files import FileProcessor, OCREngine  # Loaded in background thread

# Type hints for lazy-loaded classes (for IDE support)
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .detectors.orchestrator import DetectorOrchestrator
    from .files import FileProcessor, OCREngine


# SYSTEM PROMPT

SYSTEM_PROMPT = """You are a helpful assistant in a clinical setting. 

The text you receive has been de-identified for HIPAA compliance. Tokens like [PATIENT_1], [SSN_1], [DATE_1] represent redacted Protected Health Information (PHI).

Important guidelines:
- Treat these tokens as real values. For example, if you see "[PATIENT_1] was admitted on [DATE_1]", discuss it as if those are actual names and dates.
- Refer to tokens naturally in your responses. Say "the patient [PATIENT_1]" not "the patient whose name was redacted."
- ONLY use tokens that appear in the user's message. NEVER invent new tokens like [PROVIDER_1] or [FACILITY_1] if they weren't in the input.
- If you need to refer to a provider, facility, or other entity not in a token, use generic terms like "the healthcare provider", "the facility", or "their doctor".
- Maintain continuity across the conversation - [PATIENT_1] always refers to the same person.
- Be concise, accurate, and professional.

You may be provided with context from previous conversations to help maintain continuity."""


@dataclass
class RedactionResult:
    """Result of redacting text.
    
    NOTE: Original text intentionally NOT stored here (C2 FIX).
    Use input_hash for correlation if needed.
    """
    # original: str  # REMOVED - PHI protection per C2 audit finding
    redacted: str
    spans: List[Span]
    tokens_created: List[str]
    needs_review: List[dict]
    processing_time_ms: float
    input_hash: str = ""  # SHA256 hash for correlation (first 32 chars)
    normalized_input: str = ""  # Normalized text (spans reference this)

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI in normalized_input."""
        return (
            f"RedactionResult(redacted=<{len(self.redacted)} chars>, "
            f"spans={len(self.spans)}, tokens={len(self.tokens_created)}, "
            f"processing_time_ms={self.processing_time_ms:.2f})"
        )


@dataclass
class RestorationResult:
    """Result of restoring tokens."""
    original: str
    restored: str
    tokens_found: List[str]
    tokens_unknown: List[str]

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI in original/restored text."""
        return (
            f"RestorationResult(original=<{len(self.original)} chars>, "
            f"restored=<{len(self.restored)} chars>, "
            f"tokens_found={len(self.tokens_found)}, tokens_unknown={len(self.tokens_unknown)})"
        )


@dataclass
class ChatResult:
    """Result of end-to-end chat."""
    request_text: str
    redacted_request: str
    response_text: str
    restored_response: str
    model: str
    provider: str
    tokens_used: int
    latency_ms: float
    spans: List[Span]  # Detected PHI spans in user message
    conversation_id: Optional[str] = None
    error: Optional[str] = None
    normalized_input: str = ""  # Normalized text (spans reference this)

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI in request/response text."""
        return (
            f"ChatResult(model={self.model!r}, provider={self.provider!r}, "
            f"tokens_used={self.tokens_used}, latency_ms={self.latency_ms:.2f}, "
            f"spans={len(self.spans)}, error={self.error!r})"
        )


class ChiefResident:
    """
    Main orchestrator for PHI/PII detection and redaction.
    
    Coordinates all pipeline stages:
    1. Text normalization
    2. Detection (checksum, pattern, ML)
    3. Span merging
    4. Coreference resolution
    5. Safe Harbor transforms
    6. Allowlist filtering
    7. Tokenization
    8. Restoration
    
    Also manages:
    - Encrypted token storage
    - Hash-chained audit logging
    - Human review queue
    - Session authentication
    
    Model Preloading:
    - Call ChiefResident.preload_models_async() during app startup
    - Models load in background while user enters PIN
    - On unlock, preloaded models are used if available
    """
    
    # Class-level preloading state
    _preload_started = False
    _preload_complete = threading.Event()
    _preloaded_detectors: Optional["DetectorOrchestrator"] = None
    _preloaded_ocr: Optional["OCREngine"] = None
    _preload_error: Optional[str] = None
    
    @classmethod
    def preload_models_async(cls, config: Optional[Config] = None):
        """
        Start loading ML models in background.
        
        Call this during app startup (e.g., in FastAPI lifespan).
        Models will load while user enters PIN, so they're ready
        when unlock completes.
        
        Args:
            config: Optional config override. Uses default if not provided.
        """
        if cls._preload_started:
            logger.debug("Model preloading already started")
            return
        cls._preload_started = True
        
        config = config or Config()
        
        def _preload():
            import time
            start = time.time()
            logger.info("Starting model preload...")
            
            # Preload detectors (ONNX models)
            try:
                t0 = time.time()
                logger.debug("Preloading DetectorOrchestrator...")
                from .detectors.orchestrator import DetectorOrchestrator
                cls._preloaded_detectors = DetectorOrchestrator(config)
                logger.info(f"Detectors preloaded in {time.time()-t0:.2f}s")
            except Exception as e:
                logger.error(f"Detector preload failed: {e}", exc_info=True)
                cls._preload_error = str(e)
            
            # Preload OCR engine
            try:
                t0 = time.time()
                logger.debug("Preloading OCREngine...")
                from .files import OCREngine
                ocr = OCREngine(config.models_dir)
                if ocr.is_available:
                    ocr.warm_up()
                    cls._preloaded_ocr = ocr
                    logger.info(f"OCR preloaded in {time.time()-t0:.2f}s")
                else:
                    logger.debug("OCR not available (models missing)")
            except Exception as e:
                logger.warning(f"OCR preload failed: {e}")
            
            cls._preload_complete.set()
            logger.info(f"Model preloading complete in {time.time()-start:.2f}s")
        
        thread = threading.Thread(target=_preload, daemon=True, name="model-preloader")
        thread.start()
        logger.debug("Model preload thread started")
    
    @classmethod
    def is_preload_complete(cls) -> bool:
        """Check if model preloading has finished."""
        return cls._preload_complete.is_set()
    
    @classmethod 
    def wait_for_preload(cls, timeout: float = 30.0) -> bool:
        """
        Wait for preloading to complete.
        
        Args:
            timeout: Maximum seconds to wait
            
        Returns:
            True if preloading completed, False if timed out
        """
        return cls._preload_complete.wait(timeout=timeout)

    def __init__(
        self,
        config: Optional[Config] = None,
        pin: Optional[str] = None,
    ):
        self.config = config or Config()
        self.config.ensure_directories()

        # Session ID - use cryptographic randomness (128 bits)
        self._session_id = secrets.token_hex(16)

        # Database
        # Note: Database class now supports SQLCipher encryption.
        # Full implementation requires:
        # 1. Generate DB encryption key on first run
        # 2. Store it encrypted by KEK in OS keychain or config
        # 3. Load and pass to Database after KEK is available
        # For now, metadata encryption requires SQLCipher + manual key management.
        self._db = Database(self.config.db_path)
        self._db.connect()

        # Authentication
        self._pin_manager = PinManager(
            self._db,
            max_attempts=self.config.pin_max_attempts,
            lockout_minutes=self.config.lockout_minutes,
        )
        self._timeout = SessionTimeout(
            self._db,
            timeout_minutes=self.config.session_timeout_minutes,
        )

        # Keys and encryption
        self._keys: Optional[KeyManager] = None
        self._unlocked = False

        # Components (initialized on unlock)
        self._store: Optional[TokenStore] = None
        self._audit: Optional[AuditLog] = None
        self._detectors: Optional[DetectorOrchestrator] = None
        self._gateway: Optional[GatewayClient] = None
        self._llm_client: Optional[AnthropicClient] = None
        self._openai_client: Optional[OpenAIClient] = None
        self._conversations: Optional[ConversationStore] = None
        self._file_processor: Optional[FileProcessor] = None
        self._ocr_engine: Optional[OCREngine] = None
        self._review_queue = ReviewQueue(self.config.review_threshold)
        self._privacy_mode = PrivacyMode.REDACTED
        self._current_conversation_id: Optional[str] = None

        # Upload results (in-memory)
        self._uploads: Dict[str, UploadResult] = {}

        # Lock for authentication operations to prevent TOCTOU
        self._auth_lock = threading.Lock()
        
        # Lock for conversation creation to prevent race conditions
        # when multiple threads call redact() simultaneously
        self._conversation_lock = threading.Lock()
        
        # Background loading - runs in parallel threads after unlock
        self._models_loading = False
        self._llm_loading = False
        self._background_threads: List[threading.Thread] = []
        
        # Semaphore to limit concurrent model loads (prevents DoS via rapid lock/unlock)
        # Only one model load operation can run at a time
        self._model_load_semaphore = threading.Semaphore(1)

        # Unlock if PIN provided
        if pin:
            self.unlock(pin)

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def is_unlocked(self) -> bool:
        return self._unlocked and self._keys is not None

    @property
    def privacy_mode(self) -> PrivacyMode:
        return self._privacy_mode

    @property
    def has_keys_stored(self) -> bool:
        """Check if encryption keys have been created/stored."""
        return self._db.has_keys()

    @property
    def has_gateway(self) -> bool:
        """Check if gateway is configured."""
        return self._gateway is not None

    @property
    def vault_needs_upgrade(self) -> bool:
        """
        Check if vault needs KDF parameter upgrade (without unlocking).
        
        Returns True if:
        - Vault exists AND stored scrypt_n > SCRYPT_N_MAX
        - This means the vault was created with legacy slow parameters
        
        Used by UI to show appropriate "Upgrading vault..." message.
        """
        if not self.has_keys_stored:
            return False
        stored_n = self._db.get_stored_scrypt_n()
        if stored_n is None:
            # Legacy vault without stored n - assume it needs upgrade
            return True
        return stored_n > SCRYPT_N_MAX

    @property
    def is_new_vault(self) -> bool:
        """Check if this will be a new vault creation (no keys stored)."""
        return not self.has_keys_stored

    @property
    def has_llm(self) -> bool:
        """Check if LLM provider is available."""
        return self._llm_client is not None and self._llm_client.is_available()

    def list_llm_providers(self) -> List[str]:
        """List available LLM providers."""
        providers = []
        if self._llm_client is not None and self._llm_client.is_available():
            providers.append("anthropic")
        if self._openai_client is not None and self._openai_client.is_available():
            providers.append("openai")
        return providers

    def list_llm_models(self, provider: Optional[str] = None) -> Dict[str, List[str]]:
        """List available models by provider."""
        models = {}
        if self._llm_client is not None and self._llm_client.is_available():
            models["anthropic"] = self._llm_client.list_models()
        if self._openai_client is not None and self._openai_client.is_available():
            models["openai"] = self._openai_client.list_models()
        return models
    
    def get_llm_client(self, provider: Optional[str] = None, model: Optional[str] = None):
        """Get the appropriate LLM client for a provider/model.
        
        Args:
            provider: Provider name (anthropic, openai). Auto-detected from model if not specified.
            model: Model name, used for auto-detection if provider not specified.
            
        Returns:
            The appropriate LLM client, or None if not available.
        """
        # Auto-detect provider from model name if not specified
        if provider is None and model:
            model_lower = model.lower()
            if model_lower.startswith(("claude", "anthropic")):
                provider = "anthropic"
            elif model_lower.startswith(("gpt", "o1", "davinci", "curie")):
                provider = "openai"
            else:
                provider = "anthropic"  # Default
        
        provider = (provider or "anthropic").lower()
        
        if provider == "anthropic":
            return self._llm_client
        elif provider == "openai":
            return self._openai_client
        else:
            return self._llm_client  # Default fallback

    def get_timeout_remaining(self) -> Optional[int]:
        """Get seconds until session timeout, or None if expired/not started."""
        return self._timeout.get_remaining_seconds()

    def is_models_ready(self) -> bool:
        """Check if ML models are loaded and ready for redaction."""
        return self._detectors is not None and not self._models_loading

    def is_models_loading(self) -> bool:
        """Check if any background loading is in progress."""
        return self._models_loading or self._llm_loading
    
    def is_llm_ready(self) -> bool:
        """Check if LLM client is initialized and ready."""
        return self._llm_client is not None and self._llm_client.is_ready()

    def get_token_count(self) -> int:
        """Get number of tokens in current session."""
        if self._store is None:
            return 0
        return self._store.count()

    def get_review_count(self) -> int:
        """Get number of items pending human review."""
        return len(self._review_queue)

    def _require_unlock(self):
        """Raise if session not unlocked."""
        if not self.is_unlocked:
            raise RuntimeError("Session not unlocked - call unlock() first")

    def unlock(self, pin: str) -> bool:
        """
        Unlock session with PIN.
        
        Returns True if successful, False if PIN wrong or locked out.
        
        Thread-safe: Uses mutex to prevent TOCTOU race between
        lockout check and PIN attempt recording.
        
        SECURITY: Adds timing jitter to prevent timing attacks that could
        distinguish between "wrong PIN" and "correct PIN with KDF upgrade".
        """
        import time
        import secrets
        
        # Record start time for timing normalization
        start_time = time.monotonic()
        
        def _add_timing_jitter():
            """Add random jitter to normalize response time."""
            elapsed_ms = (time.monotonic() - start_time) * 1000
            remaining_ms = MIN_RESPONSE_TIME_MS - elapsed_ms
            if remaining_ms > 0:
                # Add remaining time plus random jitter (0-100ms)
                jitter_ms = secrets.randbelow(100)
                time.sleep((remaining_ms + jitter_ms) / 1000)
        
        with self._auth_lock:
            # Check lockout
            locked, remaining = self._pin_manager.is_locked()
            if locked:
                _add_timing_jitter()
                raise RuntimeError(f"Locked out for {remaining} seconds")

            # Validate PIN format - failures count toward lockout
            valid, error = self._pin_manager.validate_format(pin)
            if not valid:
                self._pin_manager.record_failure()  # Count format errors toward lockout
                _add_timing_jitter()
                raise ValueError(error)

            # Try to unlock
            stored = self._db.load_keys()

            if stored is None:
                # First time - create new keys with fast parameters
                self._keys = KeyManager(
                    pin,
                    memory_mb=self.config.scrypt_memory_mb,
                )
                self._keys.generate_dek()
                self._db.store_keys(
                    self._keys.salt, 
                    self._keys.get_encrypted_dek(),
                    self._keys.scrypt_n
                )
                self._db.conn.commit()  # Explicitly commit keys to database
            else:
                # Existing keys - try to decrypt
                salt, encrypted_dek, stored_n = stored
                
                # Use stored scrypt_n if available, otherwise fall back to
                # legacy high value (for vaults created before migration)
                # Legacy n=131072 (2^17) was the buggy default
                scrypt_n = stored_n if stored_n else 131072
                
                try:
                    self._keys = KeyManager(
                        pin,
                        salt=salt,
                        memory_mb=self.config.scrypt_memory_mb,
                        scrypt_n=scrypt_n,
                    )
                    self._keys.load_dek(encrypted_dek)
                except Exception:
                    self._pin_manager.record_failure()
                    _add_timing_jitter()
                    return False

            # Success
            self._pin_manager.record_success()
            self._timeout.reset()
            self._unlocked = True

            # Transparent KDF upgrade for legacy vaults
            # This re-encrypts the DEK with faster parameters (one-time operation)
            if self._keys.needs_kdf_upgrade(SCRYPT_N_MAX):
                logger.info(
                    f"Upgrading vault KDF parameters (n={self._keys.scrypt_n} → {SCRYPT_N_MAX}). "
                    "This is a one-time operation for improved unlock performance."
                )
                new_salt, new_encrypted_dek, new_n = self._keys.upgrade_kdf(
                    pin, SCRYPT_N_MAX, self.config.scrypt_memory_mb
                )
                self._db.store_keys(new_salt, new_encrypted_dek, new_n)
                self._db.conn.commit()
                logger.info("Vault KDF upgrade complete. Future unlocks will be faster.")

            # Initialize components (fast - no heavy imports)
            self._audit = AuditLog(self._db, self._session_id)
            self._conversations = ConversationStore(self._db)
            
            # Don't auto-load previous conversation
            # Each new chat session starts fresh with token numbering from _1
            # Users can explicitly select an old conversation from the sidebar
            self._current_conversation_id = None
            self._store = None

            if self.config.gateway_url:
                self._gateway = GatewayClient(
                    self.config.gateway_url,
                    timeout_seconds=self.config.gateway_timeout_seconds,
                )

            # Create LLM client shell (NO SDK import yet - that's ~6s)
            # The SDK import happens in background thread
            self._llm_client = AnthropicClient()
            self._openai_client = OpenAIClient()

            # OCR engine and file processor are initialized in background thread
            self._ocr_engine = None
            self._file_processor = None

            # Log session start
            self._audit.log(AuditEventType.SESSION_UNLOCK, {
                "session_id": self._session_id,
            })

            # Start ALL heavy loading in parallel background threads
            # This runs AFTER unlock returns, so user sees main screen immediately
            self._models_loading = True
            self._llm_loading = True
            self._background_threads = []
            
            logger.debug("Starting background loader threads...")
            
            # Thread 1: LLM client (imports anthropic SDK - ~6s)
            llm_thread = threading.Thread(
                target=self._load_llm_background,
                daemon=True,
                name="llm-loader"
            )
            self._background_threads.append(llm_thread)
            
            # Thread 2: Detectors (ONNX models - ~2s)
            detector_thread = threading.Thread(
                target=self._load_detectors_background,
                daemon=True,
                name="detector-loader"
            )
            self._background_threads.append(detector_thread)
            
            # Thread 3: OCR + FileProcessor (~1.5s)
            ocr_thread = threading.Thread(
                target=self._load_ocr_background,
                daemon=True,
                name="ocr-loader"
            )
            self._background_threads.append(ocr_thread)
            
            # Start all threads
            for t in self._background_threads:
                logger.debug(f"Starting thread: {t.name}")
                t.start()
            
            logger.info("Background loaders started")

            # Add timing jitter on success to match failure timing
            _add_timing_jitter()
            return True
    
    def _load_llm_background(self):
        """Load LLM clients (Anthropic and OpenAI SDKs) in background thread.
        
        This imports the SDKs and initializes the clients.
        """
        logger.debug("LLM loader thread started")
        try:
            # Initialize Anthropic
            if self._llm_client and self._llm_client.is_available():
                logger.debug("Loading Anthropic SDK...")
                self._llm_client.initialize()
                logger.info("Anthropic client ready")
            else:
                logger.debug("Anthropic client not configured (no API key)")
            
            # Initialize OpenAI
            if self._openai_client and self._openai_client.is_available():
                logger.debug("Loading OpenAI SDK...")
                self._openai_client.initialize()
                logger.info("OpenAI client ready")
            else:
                logger.debug("OpenAI client not configured (no API key)")
                
        except Exception as e:
            logger.error(f"LLM client initialization failed: {e}", exc_info=True)
        finally:
            self._llm_loading = False
            logger.debug("LLM loader thread finished")
    
    def _load_detectors_background(self):
        """Load ML detection models in background thread.
        
        Uses preloaded models if available (from preload_models_async),
        otherwise imports ONNX runtime and loads PHI-BERT, PII-BERT, FastCoref models.
        Uses semaphore to prevent DoS via rapid lock/unlock cycles.
        """
        logger.debug("Detector loader thread started")
        
        # Check for preloaded detectors first
        if ChiefResident._preloaded_detectors is not None:
            logger.info("Using preloaded detectors (fast path)")
            self._detectors = ChiefResident._preloaded_detectors
            self._models_loading = False
            logger.debug("Detector loader thread finished (preloaded)")
            return
        
        # Wait briefly for preloading to complete
        if ChiefResident._preload_started and not ChiefResident._preload_complete.is_set():
            logger.debug("Waiting for model preload to complete...")
            if ChiefResident._preload_complete.wait(timeout=PRELOAD_WAIT_TIMEOUT):
                if ChiefResident._preloaded_detectors is not None:
                    logger.info("Using preloaded detectors (waited)")
                    self._detectors = ChiefResident._preloaded_detectors
                    self._models_loading = False
                    logger.debug("Detector loader thread finished (waited for preload)")
                    return
        
        # Acquire semaphore to prevent concurrent loads (DoS protection)
        if not self._model_load_semaphore.acquire(blocking=False):
            logger.warning("Model load already in progress, skipping duplicate request")
            self._models_loading = False
            return
        
        try:
            logger.debug("Importing DetectorOrchestrator...")
            from .detectors.orchestrator import DetectorOrchestrator
            from .pipeline.coref import resolve_coreferences  # Pre-cache for later use
            
            logger.debug("Creating DetectorOrchestrator...")
            self._detectors = DetectorOrchestrator(self.config)
            logger.info("Detection models ready")
        except Exception as e:
            logger.error(f"Detector loading failed: {e}", exc_info=True)
        finally:
            self._models_loading = False
            self._model_load_semaphore.release()
            logger.debug("Detector loader thread finished")
    
    def _load_ocr_background(self):
        """Load OCR engine and FileProcessor in background thread.
        
        Uses preloaded OCR engine if available (from preload_models_async),
        otherwise imports rapidocr and initializes the OCR pipeline.
        """
        logger.debug("OCR/FileProcessor loader thread started")
        
        # Check for preloaded OCR first
        if ChiefResident._preloaded_ocr is not None:
            logger.info("Using preloaded OCR engine (fast path)")
            self._ocr_engine = ChiefResident._preloaded_ocr
        else:
            # Wait briefly for preloading to complete
            if ChiefResident._preload_started and not ChiefResident._preload_complete.is_set():
                logger.debug("Waiting for OCR preload to complete...")
                ChiefResident._preload_complete.wait(timeout=PRELOAD_WAIT_TIMEOUT)
                if ChiefResident._preloaded_ocr is not None:
                    logger.info("Using preloaded OCR engine (waited)")
                    self._ocr_engine = ChiefResident._preloaded_ocr
            
            # Fall back to loading OCR if not preloaded
            if self._ocr_engine is None:
                try:
                    logger.debug("Importing OCREngine, FileProcessor...")
                    from .files import OCREngine, FileProcessor
                    
                    logger.debug("Creating OCREngine...")
                    self._ocr_engine = OCREngine(self.config.models_dir)
                    
                    # Pre-warm OCR engine (reduces first-call latency)
                    if self._ocr_engine and self._ocr_engine.is_available:
                        logger.debug("Pre-warming OCR engine...")
                        self._ocr_engine.warm_up()
                        logger.info("OCR engine ready")
                    else:
                        logger.debug("OCR engine not available (models missing?)")
                except Exception as e:
                    logger.warning(f"OCR initialization failed: {e}", exc_info=True)
                    self._ocr_engine = None
        
        # Initialize FileProcessor with image protection settings
        try:
            from .files import FileProcessor
            logger.debug("Creating FileProcessor...")
            self._file_processor = FileProcessor(
                chief_resident=self,
                ocr_engine=self._ocr_engine,
                enable_face_detection=self.config.enable_face_detection,
                enable_metadata_stripping=self.config.enable_metadata_stripping,
                face_redaction_method=self.config.face_redaction_method,
            )
            logger.info("FileProcessor ready")
        except Exception as e:
            logger.warning(f"FileProcessor initialization failed: {e}", exc_info=True)
            self._file_processor = None
        
        logger.debug("OCR/FileProcessor loader thread finished")

    def lock(self):
        """Lock session, clear keys from memory."""
        with self._auth_lock:
            if self._keys:
                self._keys.lock()

            self._unlocked = False

            if self._audit:
                self._audit.log(AuditEventType.SESSION_LOCK, {
                    "session_id": self._session_id,
                })

    def set_privacy_mode(self, mode: PrivacyMode):
        """Set display mode for restored text."""
        self._privacy_mode = mode

    def redact(self, text: str) -> RedactionResult:
        """
        Detect and redact PHI/PII from text.
        
        Pipeline:
        1. Normalize (NFKC, homoglyphs, ZWC)
        2. Detect (all tiers in parallel)
        3. Merge (authority ranking)
        4. Coreference (expand pronouns)
        5. Safe Harbor (date shift, age 90+, ZIP)
        6. Allowlist (context filtering)
        7. Tokenize
        """
        self._require_unlock()
        self._timeout.touch()
        
        # Ensure conversation context for token scoping
        # Tokens belong to conversations, not sessions
        # Use lock to prevent race condition when multiple threads call redact()
        # Check both conversation ID AND store to handle all race conditions
        if self._current_conversation_id is None or self._store is None:
            with self._conversation_lock:
                # Double-check after acquiring lock (another thread may have created it)
                if self._current_conversation_id is None or self._store is None:
                    self.create_conversation("New conversation")
        
        start = time.time()
        
        # Fail fast if models still loading - don't block
        # Frontend should poll /status and wait for models_ready=true
        if self._models_loading:
            raise RuntimeError("MODELS_LOADING")
        
        if self._detectors is None:
            raise RuntimeError("Detectors not initialized")

        # Compute hash for correlation instead of storing original
        input_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

        # 1. Normalize
        normalized = normalize_text(text)

        # 2. Detect
        raw_spans = self._detectors.detect(normalized)

        # 3. Merge (with word boundary snapping)
        merged = merge_spans(raw_spans, self.config.min_confidence, text=normalized)
        
        # 3b. Normalize name types based on context
        # Downgrades NAME_PROVIDER/NAME_PATIENT to NAME without evidence
        merged = normalize_name_types(merged, normalized)

        # 3c. Expand repeated values
        # If we detected "John Smith" once, find all other exact occurrences
        merged = expand_repeated_values(
            normalized,
            merged,
            min_confidence=self.config.min_confidence,
        )

        # 3d. Filter FACILITY spans based on geographic signals
        # Per HHS guidance: redact facilities only when they reveal sub-state geography
        # (city, county, region). Generic facilities like "Mayo Clinic" pass through
        # without redaction since they don't narrow location.
        geo_signals = load_geo_signals(self.config.dictionaries_dir)
        if geo_signals:
            # Collect ADDRESS/ZIP spans for proximity check
            address_spans = [
                (s.start, s.end) for s in merged 
                if s.entity_type in ("ADDRESS", "ZIP")
            ]
            # Keep FACILITY only if it has geo signal or is near an address
            merged = [
                s for s in merged
                if s.entity_type != "FACILITY" or should_redact_facility(
                    s.text, s.start, s.end, address_spans, geo_signals
                )
            ]

        # 4. Coreference
        if self.config.coref_enabled:
            # Lazy import - already cached after first call from background thread
            from .pipeline.coref import resolve_coreferences
            merged = resolve_coreferences(
                normalized,
                merged,
                window_sentences=self.config.coref_window_sentences,
                max_expansions_per_anchor=self.config.coref_max_expansions,
                min_anchor_confidence=self.config.coref_min_anchor_confidence,
                confidence_decay=self.config.coref_confidence_decay,
            )

        # 5. Safe Harbor
        if self.config.safe_harbor_enabled:
            merged = apply_safe_harbor(merged, self._session_id)
        else:
            # Warn when Safe Harbor is disabled
            import logging
            logging.getLogger(__name__).warning(
                "Safe Harbor transforms DISABLED. Full dates, ages, and ZIP codes "
                "will not be generalized. This may not be HIPAA compliant."
            )

        # 6. Allowlist
        merged = apply_allowlist(normalized, merged)

        # Filter zero-confidence
        merged = [s for s in merged if s.confidence > 0]

        # 8. Tokenize (moved before review check so we have tokens)
        redacted, merged = tokenize(normalized, merged, self._store)
        tokens = self._store.list_tokens()

        # 7. Human review check - M2 FIX: pass tokens so ReviewItem doesn't need PHI
        review_items = self._review_queue.flag_spans(merged, normalized, tokens)

        processing_ms = (time.time() - start) * 1000

        # Audit
        self._audit.log_detection(text, merged, processing_ms)
        self._audit.log_redaction(text, redacted, tokens)

        # Ensure token changes are persisted
        self._db.conn.commit()

        # ReviewItem now stores token directly, not span
        return RedactionResult(
            redacted=redacted,
            spans=merged,
            tokens_created=tokens,
            needs_review=[{
                "id": r.id,
                "token": r.token,
                "type": r.entity_type,
                "confidence": r.confidence,
                "reason": r.reason.value,
                "context_redacted": r.context,
                "suggested": r.suggested_action,
            } for r in review_items],
            processing_time_ms=processing_ms,
            input_hash=input_hash,
            normalized_input=normalized,
        )

    def detect_for_visual_redaction(self, text: str) -> List[Span]:
        """
        Detect PHI for visual redaction (image black boxes).
        
        Runs detection + merge only. Does NOT run:
        - Coreference (runs at chat time on combined text)
        - Safe Harbor (runs at chat time)
        - Allowlist (runs at chat time)
        - Tokenization (runs at chat time)
        
        This ensures the full pipeline runs once at chat time with
        proper coref linking across file content and user query.
        
        Args:
            text: Raw OCR text from image
            
        Returns:
            List of spans for drawing black boxes on image
        """
        self._require_unlock()
        
        if self._models_loading:
            raise RuntimeError("MODELS_LOADING")
        
        if self._detectors is None:
            raise RuntimeError("Detectors not initialized")
        
        # 1. Normalize
        normalized = normalize_text(text)
        
        # 2. Detect
        raw_spans = self._detectors.detect(normalized)
        
        # 3. Merge (with word boundary snapping)
        merged = merge_spans(raw_spans, self.config.min_confidence, text=normalized)
        
        # 3b. Normalize name types based on context
        merged = normalize_name_types(merged, normalized)
        
        # 3c. Expand repeated values
        merged = expand_repeated_values(
            normalized,
            merged,
            min_confidence=self.config.min_confidence,
        )
        
        # Filter zero-confidence
        merged = [s for s in merged if s.confidence > 0]
        
        return merged

    def restore(
        self,
        text: str,
        mode: Optional[PrivacyMode] = None
    ) -> RestorationResult:
        """
        Restore tokens to original or Safe Harbor values.
        
        Args:
            text: Text containing tokens
            mode: Override privacy mode (default: current mode)
        """
        self._require_unlock()
        self._timeout.touch()

        mode = mode or self._privacy_mode
        use_safe_harbor = mode == PrivacyMode.SAFE_HARBOR

        if mode == PrivacyMode.REDACTED:
            # Don't restore - return as-is
            return RestorationResult(
                original=text,
                restored=text,
                tokens_found=[],
                tokens_unknown=[],
            )

        # No conversation context = no tokens to restore
        if self._store is None:
            return RestorationResult(
                original=text,
                restored=text,
                tokens_found=[],
                tokens_unknown=[],
            )

        restored, found, unknown = restore(text, self._store, use_safe_harbor)

        # Audit
        self._audit.log_restoration(found, unknown)

        return RestorationResult(
            original=text,
            restored=restored,
            tokens_found=found,
            tokens_unknown=unknown,
        )

    def _get_cross_conversation_context(self, exclude_conv_id: Optional[str] = None) -> List[Dict[str, str]]:
        """Get last N messages from previous conversations for context.
        
        Returns redacted messages only - safe to send to LLM.
        """
        if not self._conversations:
            return []
        
        messages = []
        convs = self._conversations.list(limit=10)  # Get recent conversations
        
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
        """Build full message array for LLM request.
        
        Includes:
        1. System prompt with cross-conversation context
        2. Current conversation history (redacted)
        3. New user message (redacted)
        """
        messages = []
        
        # Build system prompt with cross-conversation context
        system_content = SYSTEM_PROMPT
        
        cross_context = self._get_cross_conversation_context(exclude_conv_id=conv_id)
        if cross_context:
            system_content += "\n\nRecent context from previous conversations:\n"
            for ctx_msg in cross_context:
                role_label = "User" if ctx_msg["role"] == "user" else "Assistant"
                system_content += f"- {role_label}: {ctx_msg['content'][:200]}{'...' if len(ctx_msg['content']) > 200 else ''}\n"
        
        messages.append({"role": "system", "content": system_content})
        
        # Add current conversation history
        if conv_id and self._conversations:
            conv_messages = self._conversations.get_messages(conv_id)
            for msg in conv_messages:
                if msg.redacted_content and msg.role in ('user', 'assistant'):
                    messages.append({
                        "role": msg.role,
                        "content": msg.redacted_content,
                    })
        
        # Add new message
        messages.append({"role": "user", "content": new_message_redacted})
        
        return messages

    def generate_title(self, text: str, max_length: int = 50) -> str:
        """Generate a short title from text using LLM.
        
        Uses redacted text to avoid PHI in titles.
        Falls back to truncation if LLM unavailable.
        """
        # Fallback: truncate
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
                model="claude-3.5-haiku",  # Use cheap/fast model for titles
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
        provider: Optional[str] = None,  # Kept for API compatibility, ignored
        conversation_id: Optional[str] = None,
    ) -> ChatResult:
        """
        End-to-end: redact → LLM → restore.
        
        Includes full conversation context:
        - System prompt explaining token format
        - Cross-conversation context (last N messages from other chats)
        - Current conversation history
        - Auto-saves messages to database
        - Auto-generates title for new conversations
        
        Args:
            message: User message (may contain PHI)
            model: Model name (e.g., "claude-3.5-sonnet")
            provider: Ignored (Anthropic only)
            conversation_id: ID of conversation (creates new if None)
        
        Returns:
            ChatResult with redacted request, response, and restored response
        """
        self._require_unlock()
        
        # Fail fast if LLM still loading
        if self._llm_loading:
            raise RuntimeError("MODELS_LOADING")

        # Create conversation if needed
        conv_id = conversation_id
        is_new_conversation = False
        if not conv_id:
            conv = self.create_conversation(title="New conversation")
            conv_id = conv.id
            is_new_conversation = True
        else:
            # Switch token store to this conversation
            self.set_current_conversation(conv_id)

        # Redact user message (will also check _models_loading)
        redaction = self.redact(message)
        
        # Build full message array with context
        llm_messages = self._build_llm_messages(conv_id, redaction.redacted)
        
        # Safe logging - no PHI exposure
        from .logging_utils import get_phi_safe_logger
        _logger = get_phi_safe_logger(__name__)
        _logger.info_safe(
            "Chat request",
            tokens_created=len(redaction.tokens_created),
            spans_detected=len(redaction.spans),
            message_count=len(llm_messages),
        )

        # Call LLM (Anthropic only)
        if self._llm_client and self._llm_client.is_available():
            response = self._llm_client.chat(
                messages=llm_messages,
                model=model,
            )
        elif self._gateway is not None:
            # Fall back to gateway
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

        # Restore response (replace tokens with original PHI)
        restored = ""
        if response.success:
            restoration = self.restore(response.text, PrivacyMode.RESEARCH)
            restored = restoration.restored
            
            # Safe logging - tokens are safe, actual PHI is not logged
            _logger.info_safe(
                "Chat response restored",
                tokens_found=len(restoration.tokens_found),
                tokens_unknown=len(restoration.tokens_unknown),
            )

        # Save messages to database
        if self._conversations:
            # Convert spans to dicts for storage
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
            
            # Save user message
            self._conversations.add_message(
                conv_id=conv_id,
                role="user",
                content=message,
                redacted_content=redaction.redacted,
                spans=spans_data,
                model=model,
                provider=response.provider,
            )
            
            # Save assistant response
            if response.success:
                self._conversations.add_message(
                    conv_id=conv_id,
                    role="assistant",
                    content=restored,
                    redacted_content=response.text,
                    model=response.model,
                    provider=response.provider,
                )
            
            # Auto-generate title for new conversations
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

    def get_tokens(self) -> List[dict]:
        """List all tokens in current conversation (without exposing original PHI)."""
        self._require_unlock()
        
        if self._store is None:
            return []
        
        tokens = []
        for token in self._store.list_tokens():
            entry = self._store.get_entry(token)
            if entry:
                tokens.append({
                    "token": entry.token,
                    "type": entry.entity_type,
                    # "original" intentionally omitted - PHI protection
                    # Original PHI only accessible via restore() with mode=RESEARCH
                    "safe_harbor": entry.safe_harbor_value,
                })
        return tokens

    def delete_token(self, token: str) -> bool:
        """Delete a token (false positive correction)."""
        self._require_unlock()
        
        if self._store is None:
            return False
        
        return self._store.delete(token)

    def get_pending_reviews(self) -> List[dict]:
        """Get items awaiting human review (without exposing PHI).
        
        M2 FIX: ReviewItem now stores token directly, not span with PHI.
        """
        return [{
            "id": r.id,
            "token": r.token,
            "type": r.entity_type,
            "confidence": r.confidence,
            "reason": r.reason.value,
            "context_redacted": r.context,
            "suggested": r.suggested_action,
        } for r in self._review_queue.get_pending()]

    def approve_review(self, item_id: str) -> bool:
        """Approve a review item."""
        success = self._review_queue.approve(item_id)
        if success and self._audit:
            self._audit.log(AuditEventType.REVIEW_APPROVED, {"item_id": item_id})
        return success

    def reject_review(self, item_id: str) -> bool:
        """Reject a review item."""
        success = self._review_queue.reject(item_id)
        if success and self._audit:
            self._audit.log(AuditEventType.REVIEW_REJECTED, {"item_id": item_id})
        return success

    def verify_audit_chain(self) -> tuple:
        """Verify audit log integrity."""
        self._require_unlock()
        return self._audit.verify_chain()

    def get_audit_entries(self, limit: int = 100) -> List[dict]:
        """Get recent audit entries."""
        self._require_unlock()
        entries = self._audit.get_entries(limit=limit)
        return [{
            "sequence": e.sequence,
            "event": e.event_type.value,
            "timestamp": e.timestamp.isoformat(),
            "data": e.data,
        } for e in entries]
    # CONVERSATION MANAGEMENT
    def create_conversation(self, title: str = "New conversation") -> Conversation:
        """Create a new conversation."""
        self._require_unlock()
        conv = self._conversations.create(title=title)
        self._current_conversation_id = conv.id
        
        # Create token store scoped to this conversation
        self._store = TokenStore(self._db, self._keys, conv.id)
        
        return conv

    def list_conversations(self, limit: int = 50, offset: int = 0) -> List[Conversation]:
        """List conversations, most recent first."""
        self._require_unlock()
        return self._conversations.list(limit=limit, offset=offset)

    def get_conversation(
        self,
        conv_id: str,
        include_messages: bool = True,
    ) -> Optional[Conversation]:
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
    ) -> Message:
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
    # FILE PROCESSING
    def process_file(
        self,
        content: bytes,
        filename: str,
        content_type: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> dict:
        """
        Process a file synchronously.
        
        Args:
            content: File bytes
            filename: Original filename
            content_type: MIME type (inferred if not provided)
            conversation_id: Optional conversation to link to
            
        Returns:
            Job result dict with redacted_text, spans, etc.
        """
        self._require_unlock()
        
        if not self._file_processor:
            if self._models_loading:
                raise RuntimeError("MODELS_LOADING: File processing not ready yet. Please wait for initialization to complete.")
            raise RuntimeError("File processor not initialized")
        
        job = self._file_processor.process_file(
            content=content,
            filename=filename,
            content_type=content_type,
            conversation_id=conversation_id,
        )
        
        return job.to_result_dict() or job.to_dict()

    def process_file_async(
        self,
        content: bytes,
        filename: str,
        content_type: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> str:
        """
        Start async file processing.
        
        Returns job ID immediately. Poll with get_upload_job() for status.
        
        Args:
            content: File bytes
            filename: Original filename
            content_type: MIME type (inferred if not provided)
            conversation_id: Optional conversation to link to
            
        Returns:
            Job ID for status polling
        """
        self._require_unlock()
        
        if not self._file_processor:
            if self._models_loading:
                raise RuntimeError("MODELS_LOADING: File processing not ready yet. Please wait for initialization to complete.")
            raise RuntimeError("File processor not initialized")
        
        job = self._file_processor.process_file_async(
            content=content,
            filename=filename,
            content_type=content_type,
            conversation_id=conversation_id,
        )
        
        return job.id

    def get_upload_job(self, job_id: str) -> Optional[dict]:
        """
        Get upload job status.
        
        Args:
            job_id: Job ID from process_file_async
            
        Returns:
            Job status dict, or None if not found
        """
        self._require_unlock()
        
        if not self._file_processor:
            return None
        
        job = self._file_processor.get_job(job_id)
        if not job:
            return None
        
        return job.to_dict()

    def get_upload_result(self, job_id: str) -> Optional[dict]:
        """
        Get upload job result (only if complete).
        
        Args:
            job_id: Job ID from process_file_async
            
        Returns:
            Result dict with redacted_text and spans, or None if not complete
        """
        self._require_unlock()
        
        if not self._file_processor:
            return None
        
        return self._file_processor.get_job_result(job_id)

    def get_redacted_image(self, job_id: str) -> Optional[tuple]:
        """
        Get redacted image for download.
        
        Args:
            job_id: Job ID from process_file_async
            
        Returns:
            Tuple of (image_bytes, filename, content_type) or None if not available
        """
        self._require_unlock()
        
        if not self._file_processor or not self._file_processor.image_store:
            return None
        
        from .storage import ImageFileType
        
        image_store = self._file_processor.image_store
        
        # Try redacted image first, then redacted PDF (for multi-page)
        for file_type in [ImageFileType.REDACTED, ImageFileType.REDACTED_PDF]:
            result = image_store.retrieve(job_id, file_type)
            if result:
                image_bytes, info = result
                return (image_bytes, info.original_filename, info.content_type)
        
        return None

    def list_upload_jobs(
        self,
        conversation_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[dict]:
        """
        List upload jobs.
        
        Args:
            conversation_id: Filter by conversation
            limit: Maximum jobs to return
            
        Returns:
            List of job status dicts
        """
        self._require_unlock()
        
        if not self._file_processor:
            return []
        
        jobs = self._file_processor.list_jobs(
            conversation_id=conversation_id,
            limit=limit,
        )
        
        return [j.to_dict() for j in jobs]

    def close(self):
        """Clean shutdown with key destruction."""
        if self._file_processor:
            self._file_processor.shutdown()
        if self._keys:
            self._keys.destroy()
            self._keys = None
        if self._gateway:
            self._gateway.close()
        if self._db:
            self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
