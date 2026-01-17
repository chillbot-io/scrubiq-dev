"""Chief Resident core orchestrator."""

import hashlib
import logging
import secrets
import threading
import time

from typing import Optional, List, Dict

from .config import Config
from .types import (
    Span, PrivacyMode, AuditEventType, UploadResult,
    RedactionResult, RestorationResult, ChatResult,
)
from .prompts import SYSTEM_PROMPT
from .constants import (
    MAX_TEXT_LENGTH,
    MIN_RESPONSE_TIME_MS,
    PRELOAD_WAIT_TIMEOUT,
    MEMORY_EXTRACTION_ENABLED,
)
from .mixins import (
    ConversationMixin,
    TokenMixin,
    FileMixin,
    ChatMixin,
    LLMMixin,
)

# Re-export for backward compatibility (tests import from core)
__all__ = [
    "ChiefResident",
    "RedactionResult",
    "RestorationResult",
    "ChatResult",
    "SYSTEM_PROMPT",
]

logger = logging.getLogger(__name__)

# Imports for core functionality
from .crypto import KeyManager
from .crypto.kdf import SCRYPT_N_MAX
from .storage import (
    Database, TokenStore, AuditLog, ConversationStore, 
    Conversation, Message, MemoryStore, MemoryExtractor,
)
from .auth.pin import PinManager
from .auth.timeout import SessionTimeout
from .pipeline.normalizer import normalize_text
from .pipeline.merger import merge_spans, normalize_name_types
from .pipeline.repeats import expand_repeated_values
from .pipeline.geo_signals import load_geo_signals, should_redact_facility
from .pipeline.safe_harbor import apply_safe_harbor
from .pipeline.allowlist import apply_allowlist
from .pipeline.tokenizer import tokenize
from .pipeline.restorer import restore
from .pipeline.entity_graph import EntityGraph
from .pipeline.gender import infer_gender, is_name_entity_type
from .gateway import GatewayClient
from .llm_client import OpenAIClient, AnthropicClient, LLMResponse
from .review import ReviewQueue

# Type hints for lazy-loaded classes
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .detectors.orchestrator import DetectorOrchestrator
    from .files import FileProcessor, OCREngine


class ChiefResident(LLMMixin, ChatMixin, ConversationMixin, TokenMixin, FileMixin):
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
    8. Entity graph registration
    9. Restoration
    
    Also manages:
    - Encrypted token storage
    - Hash-chained audit logging
    - Human review queue
    - Session authentication
    - Memory system (Claude-like recall)
    - Entity graph (pronoun resolution, relationships)
    """
    
    # Class-level preloading state
    _preload_started = False
    _preload_complete = threading.Event()
    _preloaded_detectors: Optional["DetectorOrchestrator"] = None
    _preloaded_ocr: Optional["OCREngine"] = None
    _preload_error: Optional[str] = None
    
    @classmethod
    def preload_models_async(cls, config: Optional[Config] = None):
        """Start loading ML models in background during app startup."""
        if cls._preload_started:
            return
        cls._preload_started = True
        
        def _preload():
            try:
                cfg = config or Config()

                print("[preload] Starting DetectorOrchestrator load...", flush=True)
                logger.debug("Preloading DetectorOrchestrator...")
                from .detectors.orchestrator import DetectorOrchestrator
                cls._preloaded_detectors = DetectorOrchestrator(cfg)
                print("[preload] DetectorOrchestrator loaded", flush=True)

                print("[preload] Starting OCREngine load...", flush=True)
                logger.debug("Preloading OCREngine...")
                try:
                    from .files import OCREngine
                    cls._preloaded_ocr = OCREngine(cfg.models_dir)
                    if cls._preloaded_ocr and cls._preloaded_ocr.is_available:
                        print("[preload] Warming up OCR...", flush=True)
                        cls._preloaded_ocr.warm_up()
                        print("[preload] OCR warm-up complete", flush=True)
                except Exception as e:
                    print(f"[preload] OCR preload failed: {e}", flush=True)
                    logger.warning(f"OCR preload failed: {e}")
                    cls._preloaded_ocr = None

                print("[preload] Model preloading complete", flush=True)
                logger.info("Model preloading complete")
            except Exception as e:
                print(f"[preload] FAILED: {e}", flush=True)
                cls._preload_error = str(e)
                logger.error(f"Model preloading failed: {e}", exc_info=True)
            finally:
                print("[preload] Setting preload complete event", flush=True)
                cls._preload_complete.set()
        
        thread = threading.Thread(target=_preload, daemon=True, name="model-preloader")
        thread.start()

    @classmethod
    def is_preload_complete(cls) -> bool:
        """Check if model preloading is complete."""
        return cls._preload_complete.is_set()

    @classmethod
    def wait_for_preload(cls, timeout: float = 30.0) -> bool:
        """Wait for model preloading to complete."""
        return cls._preload_complete.wait(timeout=timeout)

    def __init__(
        self,
        config: Optional[Config] = None,
        pin: Optional[str] = None,
    ):
        self.config = config or Config()
        self.config.ensure_directories()

        self._session_id = secrets.token_hex(16)
        self._db = Database(self.config.db_path)
        self._db.connect()

        self._pin_manager = PinManager(
            self._db,
            max_attempts=self.config.pin_max_attempts,
            lockout_minutes=self.config.lockout_minutes,
        )
        self._timeout = SessionTimeout(
            self._db,
            timeout_minutes=self.config.session_timeout_minutes,
        )

        self._keys: Optional[KeyManager] = None
        self._unlocked = False

        # Components (initialized on unlock)
        self._store: Optional[TokenStore] = None
        self._entity_graph: Optional[EntityGraph] = None  # NEW: Entity tracking graph
        self._audit: Optional[AuditLog] = None
        self._detectors: Optional["DetectorOrchestrator"] = None
        self._gateway: Optional[GatewayClient] = None
        self._llm_client: Optional[AnthropicClient] = None
        self._openai_client: Optional[OpenAIClient] = None
        self._conversations: Optional[ConversationStore] = None
        self._file_processor: Optional["FileProcessor"] = None
        self._ocr_engine: Optional["OCREngine"] = None
        self._review_queue = ReviewQueue(self.config.review_threshold)
        self._privacy_mode = PrivacyMode.REDACTED
        self._current_conversation_id: Optional[str] = None

        # Memory system (Claude-like recall)
        self._memory: Optional[MemoryStore] = None
        self._memory_extractor: Optional[MemoryExtractor] = None

        self._uploads: Dict[str, UploadResult] = {}
        self._auth_lock = threading.Lock()
        # Use RLock (reentrant) because redact() acquires lock then calls create_conversation()
        self._conversation_lock = threading.RLock()
        self._models_loading = False
        self._llm_loading = False
        self._background_threads: List[threading.Thread] = []
        self._model_load_semaphore = threading.Semaphore(1)

        # Cached geo signals (loaded once on first redact)
        self._geo_signals_cache = None
        self._geo_signals_loaded = False

        if pin:
            self.unlock(pin)

    # =========================================================================
    # PROPERTIES
    # =========================================================================
    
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
        return self._db.has_keys()

    @property
    def has_gateway(self) -> bool:
        return self._gateway is not None

    @property
    def vault_needs_upgrade(self) -> bool:
        if not self.has_keys_stored:
            return False
        stored_n = self._db.get_stored_scrypt_n()
        if stored_n is None:
            return True
        return stored_n > SCRYPT_N_MAX

    @property
    def is_new_vault(self) -> bool:
        return not self.has_keys_stored

    @property
    def entity_graph(self) -> Optional[EntityGraph]:
        """Get the current entity graph (for pronoun resolution, etc.)."""
        return self._entity_graph

    def get_timeout_remaining(self) -> Optional[int]:
        return self._timeout.get_remaining_seconds()

    def is_models_ready(self) -> bool:
        detectors_ok = self._detectors is not None
        not_loading = not self._models_loading
        result = detectors_ok and not_loading
        # Debug: only print when not ready to avoid spam
        if not result:
            print(f"[is_models_ready] detectors={detectors_ok}, not_loading={not_loading}, result={result}", flush=True)
        return result

    def is_models_loading(self) -> bool:
        return self._models_loading or self._llm_loading

    def _wait_for_models(self, timeout: float = None) -> bool:
        """
        Block until models are loaded or timeout.
        
        Args:
            timeout: Seconds to wait (default: config.model_timeout_seconds)
            
        Returns:
            True if models ready, False if degraded mode
            
        Raises:
            TimeoutError: If timeout and on_model_timeout == "error"
        """
        if timeout is None:
            timeout = self.config.model_timeout_seconds
        
        if not self._models_loading:
            return True
        
        start = time.time()
        poll_interval = 0.1  # 100ms
        
        while self._models_loading:
            elapsed = time.time() - start
            if elapsed >= timeout:
                if self.config.on_model_timeout == "error":
                    raise TimeoutError(
                        f"Models failed to load within {timeout}s. "
                        "Set on_model_timeout='degraded' to continue with pattern-based detection."
                    )
                else:
                    logger.warning(
                        f"Models not loaded after {timeout}s, continuing in degraded mode "
                        "(pattern-based detection only)"
                    )
                    return False
            time.sleep(poll_interval)
        
        return True

    def get_token_count(self) -> int:
        if self._store is None:
            return 0
        return self._store.count()

    def get_review_count(self) -> int:
        return len(self._review_queue)

    def _require_unlock(self):
        if not self.is_unlocked:
            raise RuntimeError("Session not unlocked - call unlock() first")

    def _clear_redaction_cache(self):
        """
        Clear any cached redaction-related state for PHI isolation.

        SECURITY: Called when switching conversations to ensure PHI from one
        conversation doesn't leak into another through cached state.

        Currently no redaction caching is implemented, but this method
        provides a hook for future caching mechanisms.
        """
        # Currently no-op - implement cache clearing when caching is added
        pass

    # =========================================================================
    # AUTHENTICATION
    # =========================================================================

    def unlock(self, pin: str) -> bool:
        """Unlock session with PIN."""
        start_time = time.monotonic()
        
        def _add_timing_jitter():
            elapsed_ms = (time.monotonic() - start_time) * 1000
            remaining_ms = MIN_RESPONSE_TIME_MS - elapsed_ms
            if remaining_ms > 0:
                jitter_ms = secrets.randbelow(100)
                time.sleep((remaining_ms + jitter_ms) / 1000)
        
        with self._auth_lock:
            locked, remaining = self._pin_manager.is_locked()
            if locked:
                _add_timing_jitter()
                raise RuntimeError(f"Locked out for {remaining} seconds")

            valid, error = self._pin_manager.validate_format(pin)
            if not valid:
                self._pin_manager.record_failure()
                _add_timing_jitter()
                raise ValueError(error)

            stored = self._db.load_keys()

            if stored is None:
                self._keys = KeyManager(pin, memory_mb=self.config.scrypt_memory_mb)
                self._keys.generate_dek()
                self._db.store_keys(
                    self._keys.salt, 
                    self._keys.get_encrypted_dek(),
                    self._keys.scrypt_n
                )
                self._db.conn.commit()
            else:
                salt, encrypted_dek, stored_n = stored
                scrypt_n = stored_n if stored_n else 131072
                
                try:
                    self._keys = KeyManager(
                        pin, salt=salt,
                        memory_mb=self.config.scrypt_memory_mb,
                        scrypt_n=scrypt_n,
                    )
                    self._keys.load_dek(encrypted_dek)
                except Exception:
                    self._pin_manager.record_failure()
                    _add_timing_jitter()
                    return False

            self._pin_manager.record_success()
            self._timeout.reset()
            self._unlocked = True

            if self._keys.needs_kdf_upgrade(SCRYPT_N_MAX):
                logger.info(f"Upgrading vault KDF parameters...")
                new_salt, new_encrypted_dek, new_n = self._keys.upgrade_kdf(
                    pin, SCRYPT_N_MAX, self.config.scrypt_memory_mb
                )
                self._db.store_keys(new_salt, new_encrypted_dek, new_n)
                self._db.conn.commit()

            self._audit = AuditLog(self._db, self._session_id)
            self._conversations = ConversationStore(self._db)
            
            # Save previous conversation to restore after unlock
            _prev_conv_id = self._current_conversation_id
            
            self._current_conversation_id = None
            self._store = None
            self._entity_graph = None  # Reset entity graph

            # Initialize memory system (Claude-like recall)
            self._memory = MemoryStore(self._db)
            self._memory_extractor = None  # Initialized after LLM loads

            if self.config.gateway_url:
                self._gateway = GatewayClient(
                    self.config.gateway_url,
                    timeout_seconds=self.config.gateway_timeout_seconds,
                )

            self._llm_client = AnthropicClient()
            self._openai_client = OpenAIClient()
            self._ocr_engine = None
            self._file_processor = None

            self._audit.log(AuditEventType.SESSION_UNLOCK, {"session_id": self._session_id})

            self._models_loading = True
            self._llm_loading = True
            self._background_threads = []
            
            for name, target in [
                ("llm-loader", self._load_llm_background),
                ("detector-loader", self._load_detectors_background),
                ("ocr-loader", self._load_ocr_background),
            ]:
                t = threading.Thread(target=target, daemon=True, name=name)
                self._background_threads.append(t)
                t.start()

            # Restore previous conversation if there was one
            if _prev_conv_id is not None:
                try:
                    self.set_current_conversation(_prev_conv_id)
                except Exception:
                    pass  # Conversation may have been deleted

            _add_timing_jitter()
            return True

    def lock(self):
        """Lock session, clear keys from memory."""
        with self._auth_lock:
            if self._keys:
                self._keys.lock()
            self._unlocked = False
            
            # Clear entity graph
            self._entity_graph = None
            
            # Clear memory system
            self._memory = None
            self._memory_extractor = None
            
            if self._audit:
                self._audit.log(AuditEventType.SESSION_LOCK, {"session_id": self._session_id})

    def set_privacy_mode(self, mode: PrivacyMode):
        """Set display mode for restored text."""
        self._privacy_mode = mode

    # =========================================================================
    # BACKGROUND LOADERS
    # =========================================================================

    def _load_llm_background(self):
        try:
            if self._llm_client and self._llm_client.is_available():
                self._llm_client.initialize()
            if self._openai_client and self._openai_client.is_available():
                self._openai_client.initialize()
            
            # Initialize memory extractor after LLM is ready
            if MEMORY_EXTRACTION_ENABLED and self._llm_client and self._llm_client.is_available():
                if self._memory:
                    self._memory_extractor = MemoryExtractor(self._memory, self._llm_client)
                    logger.info("Memory extractor initialized")
        except Exception as e:
            logger.error(f"LLM init failed: {e}", exc_info=True)
        finally:
            self._llm_loading = False

    def _load_detectors_background(self):
        try:
            # Debug: log state at entry
            print(f"[bg-detector] Entry: preloaded={ChiefResident._preloaded_detectors is not None}, started={ChiefResident._preload_started}, complete={ChiefResident._preload_complete.is_set()}", flush=True)
            logger.debug(
                f"_load_detectors_background: preloaded={ChiefResident._preloaded_detectors is not None}, "
                f"preload_started={ChiefResident._preload_started}, "
                f"preload_complete={ChiefResident._preload_complete.is_set()}"
            )

            if ChiefResident._preloaded_detectors is not None:
                print("[bg-detector] Using preloaded detectors", flush=True)
                self._detectors = ChiefResident._preloaded_detectors
                self._models_loading = False
                logger.debug("Using preloaded detectors")
                return

            # Preload was started but detectors not available - wait or check event
            if ChiefResident._preload_started:
                if not ChiefResident._preload_complete.is_set():
                    print("[bg-detector] Waiting for preload event...", flush=True)
                    logger.debug("Waiting for preload to complete...")
                    ChiefResident._preload_complete.wait(timeout=PRELOAD_WAIT_TIMEOUT)

                # Check again after event is set
                if ChiefResident._preloaded_detectors is not None:
                    print("[bg-detector] Using preloaded detectors after wait", flush=True)
                    self._detectors = ChiefResident._preloaded_detectors
                    self._models_loading = False
                    logger.debug("Using preloaded detectors after wait")
                    return
                else:
                    print(f"[bg-detector] Preload complete but detectors None! Error: {ChiefResident._preload_error}", flush=True)
                    logger.warning(
                        f"Preload complete but _preloaded_detectors is None. "
                        f"Error: {ChiefResident._preload_error}"
                    )

            # Try to acquire semaphore with timeout to avoid deadlock
            SEMAPHORE_TIMEOUT = 60.0  # 60 seconds max wait
            print("[bg-detector] Attempting fresh detector load...", flush=True)
            logger.debug("Attempting fresh detector load (no preload available)...")
            acquired = self._model_load_semaphore.acquire(blocking=True, timeout=SEMAPHORE_TIMEOUT)
            if not acquired:
                logger.warning(
                    f"Failed to acquire model load semaphore after {SEMAPHORE_TIMEOUT}s - "
                    "another load may be stuck"
                )
                self._models_loading = False
                return

            try:
                logger.debug("Loading detectors...")
                from .detectors.orchestrator import DetectorOrchestrator
                from .pipeline.coref import resolve_coreferences
                self._detectors = DetectorOrchestrator(self.config)
                logger.info("Detectors loaded successfully")
            except Exception as e:
                logger.error(f"Detector load failed: {e}", exc_info=True)
            finally:
                self._models_loading = False
                self._model_load_semaphore.release()
        except Exception as e:
            # Catch any unexpected exception in the entire method
            logger.error(f"_load_detectors_background crashed: {e}", exc_info=True)
            self._models_loading = False

    def _load_ocr_background(self):
        if ChiefResident._preloaded_ocr is not None:
            self._ocr_engine = ChiefResident._preloaded_ocr
        else:
            if ChiefResident._preload_started and not ChiefResident._preload_complete.is_set():
                ChiefResident._preload_complete.wait(timeout=PRELOAD_WAIT_TIMEOUT)
                if ChiefResident._preloaded_ocr is not None:
                    self._ocr_engine = ChiefResident._preloaded_ocr
            
            if self._ocr_engine is None:
                try:
                    from .files import OCREngine
                    self._ocr_engine = OCREngine(self.config.models_dir)
                    if self._ocr_engine and self._ocr_engine.is_available:
                        self._ocr_engine.warm_up()
                except Exception as e:
                    logger.warning(f"OCR init failed: {e}")
                    self._ocr_engine = None
        
        try:
            from .files import FileProcessor
            self._file_processor = FileProcessor(
                chief_resident=self,
                ocr_engine=self._ocr_engine,
                enable_face_detection=self.config.enable_face_detection,
                enable_metadata_stripping=self.config.enable_metadata_stripping,
                face_redaction_method=self.config.face_redaction_method,
            )
        except Exception as e:
            logger.warning(f"FileProcessor init failed: {e}")
            self._file_processor = None

    # =========================================================================
    # ENTITY GRAPH MANAGEMENT
    # =========================================================================

    def _ensure_entity_graph(self):
        """Ensure entity graph is initialized for current conversation."""
        if self._entity_graph is None and self._store is not None:
            self._entity_graph = EntityGraph(
                session_id=self._current_conversation_id,
                token_store=self._store,
            )

    def _register_entities_in_graph(self, spans: List[Span], text: str):
        """
        Register detected entities in the entity graph.
        
        This enables:
        - Pronoun resolution (he → [NAME_1])
        - Relationship tracking
        - Focus slot management
        """
        if self._entity_graph is None:
            return
        
        for span in spans:
            if not hasattr(span, 'token') or not span.token:
                continue
            
            # Build metadata
            metadata = {
                "detector": span.detector if hasattr(span, 'detector') else None,
                "confidence": span.confidence,
            }
            
            # Infer gender for name types
            if is_name_entity_type(span.entity_type):
                gender = infer_gender(span.text)
                if gender:
                    metadata["gender"] = gender
            
            # Register in graph (graph.register delegates to token_store internally,
            # but since we already have the token, we just update graph state)
            if span.token not in self._entity_graph.tokens:
                self._entity_graph.tokens.add(span.token)
                self._entity_graph.token_metadata[span.token] = {
                    "type": span.entity_type,
                    "turn": self._entity_graph.current_turn,
                    **{k: v for k, v in metadata.items() if v is not None}
                }
            
            # Update focus slots
            self._entity_graph._update_focus(span.token, span.entity_type)

    def advance_conversation_turn(self):
        """Advance entity graph turn counter (call between user messages)."""
        with self._conversation_lock:
            entity_graph = self._entity_graph
        if entity_graph:
            entity_graph.advance_turn()

    def resolve_pronoun(self, pronoun: str) -> Optional[str]:
        """
        Resolve a pronoun to a token.
        
        Args:
            pronoun: "he", "she", "they", "it", etc.
            
        Returns:
            Token like [NAME_1] or None
        """
        if self._entity_graph is None:
            return None
        return self._entity_graph.resolve_pronoun(pronoun)

    def get_entity_graph_state(self) -> Optional[dict]:
        """Get serialized entity graph state (zero PHI)."""
        if self._entity_graph is None:
            return None
        return self._entity_graph.to_dict()

    # =========================================================================
    # CORE PIPELINE: REDACT
    # =========================================================================

    def _get_geo_signals(self):
        """Get cached geo signals (loaded once on first call)."""
        if not self._geo_signals_loaded:
            self._geo_signals_cache = load_geo_signals(self.config.dictionaries_dir)
            self._geo_signals_loaded = True
        return self._geo_signals_cache

    def redact(self, text: str) -> RedactionResult:
        """Detect and redact PHI/PII from text."""
        self._require_unlock()
        self._timeout.touch()
        
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(
                f"Text length {len(text):,} exceeds maximum of {MAX_TEXT_LENGTH:,} characters."
            )
        
        if self._current_conversation_id is None or self._store is None:
            with self._conversation_lock:
                if self._current_conversation_id is None or self._store is None:
                    self.create_conversation("New conversation")
        
        # Ensure entity graph exists
        self._ensure_entity_graph()
        
        start = time.time()
        
        self._wait_for_models()
        if self._detectors is None:
            raise RuntimeError("Detectors not initialized")

        input_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
        normalized = normalize_text(text)
        raw_spans = self._detectors.detect(normalized)
        merged = merge_spans(raw_spans, self.config.min_confidence, text=normalized)
        merged = normalize_name_types(merged, normalized)
        merged = expand_repeated_values(normalized, merged, min_confidence=self.config.min_confidence)

        geo_signals = self._get_geo_signals()
        if geo_signals:
            address_spans = [(s.start, s.end) for s in merged if s.entity_type in ("ADDRESS", "ZIP")]
            merged = [
                s for s in merged
                if s.entity_type != "FACILITY" or should_redact_facility(
                    s.text, s.start, s.end, address_spans, geo_signals
                )
            ]

        if self.config.coref_enabled:
            from .pipeline.coref import resolve_coreferences
            merged = resolve_coreferences(
                normalized, merged,
                window_sentences=self.config.coref_window_sentences,
                max_expansions_per_anchor=self.config.coref_max_expansions,
                min_anchor_confidence=self.config.coref_min_anchor_confidence,
                confidence_decay=self.config.coref_confidence_decay,
            )

        if self.config.safe_harbor_enabled:
            merged = apply_safe_harbor(merged, self._session_id)

        merged = apply_allowlist(normalized, merged)
        merged = [s for s in merged if s.confidence > 0]
        redacted, merged = tokenize(normalized, merged, self._store)
        
        # Register entities in graph for pronoun resolution
        self._register_entities_in_graph(merged, normalized)
        
        tokens = self._store.list_tokens()
        review_items = self._review_queue.flag_spans(merged, normalized, tokens)
        processing_ms = (time.time() - start) * 1000

        self._audit.log_detection(text, merged, processing_ms)
        self._audit.log_redaction(text, redacted, tokens)
        self._db.conn.commit()

        return RedactionResult(
            redacted=redacted,
            spans=merged,
            tokens_created=tokens,
            needs_review=[{
                "id": r.id, "token": r.token, "type": r.entity_type,
                "confidence": r.confidence, "reason": r.reason.value,
                "context_redacted": r.context, "suggested": r.suggested_action,
            } for r in review_items],
            processing_time_ms=processing_ms,
            input_hash=input_hash,
            normalized_input=normalized,
        )

    def detect_for_visual_redaction(self, text: str) -> List[Span]:
        """Detect PHI for visual redaction (image black boxes)."""
        self._require_unlock()
        
        self._wait_for_models()
        if self._detectors is None:
            raise RuntimeError("Detectors not initialized")
        
        normalized = normalize_text(text)
        raw_spans = self._detectors.detect(normalized)
        merged = merge_spans(raw_spans, self.config.min_confidence, text=normalized)
        merged = normalize_name_types(merged, normalized)
        merged = expand_repeated_values(normalized, merged, min_confidence=self.config.min_confidence)
        return [s for s in merged if s.confidence > 0]

    # =========================================================================
    # CORE PIPELINE: RESTORE
    # =========================================================================

    def restore(self, text: str, mode: Optional[PrivacyMode] = None) -> RestorationResult:
        """Restore tokens to original or Safe Harbor values."""
        self._require_unlock()
        self._timeout.touch()

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        mode = mode or self._privacy_mode
        use_safe_harbor = mode == PrivacyMode.SAFE_HARBOR

        if mode == PrivacyMode.REDACTED:
            return RestorationResult(
                original=text, restored=text,
                tokens_found=[], tokens_unknown=[],
            )

        if self._store is None:
            return RestorationResult(
                original=text, restored=text,
                tokens_found=[], tokens_unknown=[],
            )

        restored, found, unknown = restore(text, self._store, use_safe_harbor)
        self._audit.log_restoration(found, unknown)

        return RestorationResult(
            original=text, restored=restored,
            tokens_found=found, tokens_unknown=unknown,
        )

    # =========================================================================
    # LIFECYCLE
    # =========================================================================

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
        
        # Clear entity graph
        self._entity_graph = None
        
        # Clear memory system
        self._memory = None
        self._memory_extractor = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
