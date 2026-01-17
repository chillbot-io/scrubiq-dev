"""Detector orchestrator - runs all detectors in parallel.

Detectors are organized by domain:
- checksum.py: Checksum-validated identifiers (SSN, CC, NPI, DEA, VIN, IBAN, ABA)
- patterns.py: PII/PHI patterns (names, dates, addresses, phones, medical IDs)
- additional_patterns.py: EMPLOYER, AGE, HEALTH_PLAN_ID patterns
- secrets.py: API keys, tokens, credentials, private keys
- financial.py: Security identifiers (CUSIP, ISIN, SWIFT) and crypto
- government.py: Classification markings, CAGE codes, contracts
- dictionaries.py: Dictionary-based detection
- ml.py / ml_onnx.py: ML-based detection (PHI-BERT, PII-BERT)
"""

import atexit
from concurrent.futures import ThreadPoolExecutor, TimeoutError, Future
from typing import List, Optional, Dict, Tuple
import logging

from ..types import Span
from ..config import Config
from ..constants import DETECTOR_TIMEOUT, MAX_DETECTOR_WORKERS
from .base import BaseDetector
from .checksum import ChecksumDetector
from .patterns import PatternDetector
from .additional_patterns import AdditionalPatternDetector  # NEW
from .ml import PHIBertDetector, PIIBertDetector
from .ml_onnx import PHIBertONNXDetector, PIIBertONNXDetector
from .dictionaries import DictionaryDetector
from .structured import extract_structured_phi, StructuredExtractionResult, post_process_ocr, map_span_to_original
from ..pipeline.merger import filter_tracking_numbers

# New domain-specific detectors
from .secrets import SecretsDetector
from .financial import FinancialDetector
from .government import GovernmentDetector


logger = logging.getLogger(__name__)

# Module-level thread pool for reuse
# Created lazily on first use, shared across all DetectorOrchestrator instances
_SHARED_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_executor() -> ThreadPoolExecutor:
    """Get or create the shared thread pool."""
    global _SHARED_EXECUTOR
    if _SHARED_EXECUTOR is None:
        _SHARED_EXECUTOR = ThreadPoolExecutor(
            max_workers=MAX_DETECTOR_WORKERS,
            thread_name_prefix="detector_"
        )
        # Ensure cleanup on process exit
        atexit.register(_shutdown_executor)
    return _SHARED_EXECUTOR


def _shutdown_executor():
    """Shutdown the shared executor on process exit."""
    global _SHARED_EXECUTOR
    if _SHARED_EXECUTOR is not None:
        _SHARED_EXECUTOR.shutdown(wait=False)
        _SHARED_EXECUTOR = None


class DetectorOrchestrator:
    """
    Runs all detectors and combines results.
    
    Pipeline:
    1. Structured extractor (OCR post-processing + label-based extraction)
    2. All other detectors in parallel on processed text
    3. Combine results with structured spans getting higher tier
    
    Detector Categories:
    - Core PII/PHI: ChecksumDetector, PatternDetector, AdditionalPatternDetector, DictionaryDetector
    - ML Models: PHIBertDetector, PIIBertDetector (ONNX preferred)
    - Secrets: SecretsDetector (API keys, tokens, credentials)
    - Financial: FinancialDetector (CUSIP, ISIN, crypto)
    - Government: GovernmentDetector (classification, contracts)
    
    Features:
    - Parallel execution via shared ThreadPoolExecutor
    - Timeout per detector (graceful degradation)
    - Failures don't affect other detectors
    - Prefers ONNX models (fast) over PyTorch (slow)
    - Selective detector enablement via config
    """

    def __init__(
        self, 
        config: Optional[Config] = None, 
        parallel: bool = True, 
        enable_structured: bool = True,
        enable_secrets: bool = True,
        enable_financial: bool = True,
        enable_government: bool = True,
    ):
        """
        Initialize the detector orchestrator.
        
        Args:
            config: Configuration object
            parallel: Run detectors in parallel (recommended)
            enable_structured: Enable OCR post-processing and label extraction
            enable_secrets: Enable secrets detection (API keys, tokens)
            enable_financial: Enable financial identifier detection (CUSIP, crypto)
            enable_government: Enable government/classification detection
        """
        self.config = config or Config()
        self.parallel = parallel
        self.enable_structured = enable_structured

        # Get disabled detectors from config
        disabled = self.config.disabled_detectors if self.config else set()

        # Initialize core detectors (unless disabled)
        self._detectors: List[BaseDetector] = []
        
        if "checksum" not in disabled:
            self._detectors.append(ChecksumDetector())
        if "patterns" not in disabled:
            self._detectors.append(PatternDetector())
        if "additional_patterns" not in disabled:
            self._detectors.append(AdditionalPatternDetector())
        
        # Add domain-specific detectors based on configuration
        if enable_secrets and "secrets" not in disabled:
            self._detectors.append(SecretsDetector())
            logger.info("SecretsDetector enabled (API keys, tokens, credentials)")
        
        if enable_financial and "financial" not in disabled:
            self._detectors.append(FinancialDetector())
            logger.info("FinancialDetector enabled (CUSIP, ISIN, crypto)")
        
        if enable_government and "government" not in disabled:
            self._detectors.append(GovernmentDetector())
            logger.info("GovernmentDetector enabled (classification, contracts)")

        # Add ML detectors - prefer ONNX over PyTorch
        self._add_ml_detectors()

        # Add dictionary detector if dictionaries exist
        if "dictionaries" not in disabled and self.config.dictionaries_dir.exists():
            self._detectors.append(DictionaryDetector(self.config.dictionaries_dir))
            logger.info(f"DictionaryDetector enabled ({self.config.dictionaries_dir})")
        
        # Cache available detectors (checked once at init, not on every detect call)
        # Detector availability doesn't change after loading
        self._available_detectors: List[BaseDetector] = [
            d for d in self._detectors if d.is_available()
        ]

        # Log detector summary
        logger.info(
            f"DetectorOrchestrator initialized with {len(self._detectors)} detectors "
            f"({len(self._available_detectors)} available)"
        )

    def _add_ml_detectors(self):
        """Add ML detectors, preferring ONNX over PyTorch."""
        disabled = self.config.disabled_detectors if self.config else set()
        models_dir = self.config.models_dir
        device = self.config.device
        cuda_device_id = self.config.cuda_device_id
        
        # PHI-BERT: Try ONNX first, then PyTorch
        if "phi_bert" not in disabled:
            phi_bert_added = False
            # Check for either regular or INT8 quantized ONNX model
            phi_onnx_exists = (
                (models_dir / "phi_bert.onnx").exists() or
                (models_dir / "phi_bert_int8.onnx").exists()
            )
            if phi_onnx_exists:
                detector = PHIBertONNXDetector(models_dir)
                # Must call load() before is_available() - load() sets _loaded=True
                if detector.load() and detector.is_available():
                    self._detectors.append(detector)
                    phi_bert_added = True
                    logger.info("PHI-BERT: Using ONNX model (fast)")
                else:
                    logger.warning("PHI-BERT ONNX model exists but failed to load")

            if not phi_bert_added and self.config.phi_bert_path.exists():
                detector = PHIBertDetector(
                    self.config.phi_bert_path,
                    device=device,
                    cuda_device_id=cuda_device_id,
                )
                # Must call load() before is_available()
                if detector.load() and detector.is_available():
                    self._detectors.append(detector)
                    logger.info(f"PHI-BERT: Using PyTorch model on {detector.get_device_used()}")
                else:
                    logger.warning("PHI-BERT PyTorch model exists but failed to load")

        # PII-BERT: Try ONNX first, then PyTorch
        if "pii_bert" not in disabled:
            pii_bert_added = False
            # Check for either regular or INT8 quantized ONNX model
            pii_onnx_exists = (
                (models_dir / "pii_bert.onnx").exists() or
                (models_dir / "pii_bert_int8.onnx").exists()
            )
            if pii_onnx_exists:
                detector = PIIBertONNXDetector(models_dir)
                # Must call load() before is_available() - load() sets _loaded=True
                if detector.load() and detector.is_available():
                    self._detectors.append(detector)
                    pii_bert_added = True
                    logger.info("PII-BERT: Using ONNX model (fast)")
                else:
                    logger.warning("PII-BERT ONNX model exists but failed to load")

            if not pii_bert_added and self.config.pii_bert_path.exists():
                detector = PIIBertDetector(
                    self.config.pii_bert_path,
                    device=device,
                    cuda_device_id=cuda_device_id,
                )
                # Must call load() before is_available()
                if detector.load() and detector.is_available():
                    self._detectors.append(detector)
                    logger.info(f"PII-BERT: Using PyTorch model on {detector.get_device_used()}")
                else:
                    logger.warning("PII-BERT PyTorch model exists but failed to load")

    def detect(self, text: str, timeout: float = DETECTOR_TIMEOUT) -> List[Span]:
        """
        Run all detectors on text.
        
        Args:
            text: Normalized input text
            timeout: Max seconds per detector
        
        Returns:
            Combined spans from all detectors (may overlap), in original text coordinates
        """
        if not text:
            return []

        all_spans: List[Span] = []
        processed_text = text
        char_map: List[int] = []  # For mapping processed positions back to original
        
        # Step 1: Run structured extractor first (if enabled)
        # This does OCR post-processing and label-based extraction
        if self.enable_structured:
            try:
                # Get the char_map for position mapping
                processed_text, char_map = post_process_ocr(text)
                
                structured_result = extract_structured_phi(text)
                all_spans.extend(structured_result.spans)
                
                if structured_result.spans:
                    logger.debug(
                        f"Structured extractor: {structured_result.fields_extracted} fields, "
                        f"{len(structured_result.spans)} spans"
                    )
            except Exception as e:
                logger.error(f"Structured extractor failed: {e}")
                # Continue with original text
                processed_text = text
                char_map = []

        # Step 2: Run all other detectors on (possibly processed) text
        # Use cached available detectors (checked once at init, not every call)
        available = self._available_detectors

        if not available:
            logger.warning("No traditional detectors available, using only structured extraction")
            return all_spans

        if self.parallel and len(available) > 1:
            other_spans = self._detect_parallel(processed_text, available, timeout)
        else:
            other_spans = self._detect_sequential(processed_text, available)
        
        # Step 3: Map pattern/ML spans back to original text coordinates
        if char_map and processed_text != text:
            mapped_spans = []
            for span in other_spans:
                orig_start, orig_end = map_span_to_original(
                    span.start, span.end, span.text, char_map, text
                )
                # Get actual text at original position
                orig_text = text[orig_start:orig_end] if orig_start < len(text) else span.text
                
                mapped_spans.append(Span(
                    start=orig_start,
                    end=orig_end,
                    text=orig_text,
                    entity_type=span.entity_type,
                    confidence=span.confidence,
                    detector=span.detector,
                    tier=span.tier,
                ))
            all_spans.extend(mapped_spans)
        else:
            all_spans.extend(other_spans)
        
        # Deduplicate spans (same position + text = duplicate)
        deduped = self._dedupe_spans(all_spans)

        # Filter ML false positives: carrier names/tracking numbers detected as MRN
        deduped = filter_tracking_numbers(deduped, text)

        return deduped

    def detect_with_processed_text(self, text: str, timeout: float = DETECTOR_TIMEOUT) -> Tuple[List[Span], str]:
        """
        Run all detectors and return both spans and processed text.
        
        Useful when caller needs the OCR-corrected text.
        
        Returns:
            Tuple of (spans, processed_text)
        """
        if not text:
            return [], text

        all_spans: List[Span] = []
        processed_text = text
        
        # Step 1: Run structured extractor first
        if self.enable_structured:
            try:
                structured_result = extract_structured_phi(text)
                all_spans.extend(structured_result.spans)
                processed_text = structured_result.processed_text
            except Exception as e:
                logger.error(f"Structured extractor failed: {e}")

        # Step 2: Run all other detectors (use cached availability for performance)
        available = self._available_detectors

        if available:
            if self.parallel and len(available) > 1:
                other_spans = self._detect_parallel(processed_text, available, timeout)
            else:
                other_spans = self._detect_sequential(processed_text, available)
            all_spans.extend(other_spans)
        
        return self._dedupe_spans(all_spans), processed_text

    def _dedupe_spans(self, spans: List[Span]) -> List[Span]:
        """
        Remove duplicate spans (same position and text).
        
        When multiple detectors find the same span, keep the one with:
        1. Higher tier (more authoritative)
        2. Higher confidence (if same tier)
        """
        if not spans:
            return spans
        
        # Group by (start, end, text)
        seen: Dict[Tuple[int, int, str], Span] = {}
        
        for span in spans:
            key = (span.start, span.end, span.text)
            
            if key not in seen:
                seen[key] = span
            else:
                existing = seen[key]
                # Prefer higher tier, then higher confidence
                if (span.tier.value > existing.tier.value or 
                    (span.tier.value == existing.tier.value and 
                     span.confidence > existing.confidence)):
                    seen[key] = span
        
        return list(seen.values())

    def _detect_sequential(self, text: str, detectors: List[BaseDetector]) -> List[Span]:
        """Run detectors sequentially."""
        all_spans = []

        for detector in detectors:
            try:
                spans = detector.detect(text)
                all_spans.extend(spans)
                logger.debug(f"Detector {detector.name}: {len(spans)} spans")
            except Exception as e:
                logger.error(f"Detector {detector.name} failed: {e}")

        return all_spans

    def _detect_parallel(
        self,
        text: str,
        detectors: List[BaseDetector],
        timeout: float
    ) -> List[Span]:
        """Run detectors in parallel with timeout."""
        all_spans = []
        executor = _get_executor()

        # Submit all tasks
        futures: Dict[Future, BaseDetector] = {
            executor.submit(d.detect, text): d
            for d in detectors
        }

        # Collect results with timeout
        for future in futures:
            detector = futures[future]
            try:
                spans = future.result(timeout=timeout)
                all_spans.extend(spans)
                logger.debug(f"Detector {detector.name}: {len(spans)} spans")
            except TimeoutError:
                # Cancel the future (best effort - thread may still run)
                # Python threads can't be forcibly killed, but we can:
                # 1. Cancel if not yet started
                # 2. Log the timeout for monitoring
                # 3. The thread will eventually complete and its result discarded
                cancelled = future.cancel()
                logger.warning(
                    f"Detector {detector.name} timed out after {timeout}s "
                    f"(cancelled={cancelled})"
                )
            except Exception as e:
                logger.error(f"Detector {detector.name} failed: {e}")

        return all_spans

    def get_detector_info(self) -> List[Dict]:
        """Get information about loaded detectors."""
        return [
            {
                "name": d.name,
                "tier": d.tier.name,
                "available": d.is_available(),
            }
            for d in self._detectors
        ]


def detect_all(
    text: str, 
    config: Optional[Config] = None,
    enable_secrets: bool = True,
    enable_financial: bool = True,
    enable_government: bool = True,
) -> List[Span]:
    """
    Convenience function to detect all PHI/PII.
    
    Creates orchestrator, runs detection, returns spans.
    
    Args:
        text: Text to analyze
        config: Optional configuration
        enable_secrets: Enable API key/token detection
        enable_financial: Enable financial identifier detection
        enable_government: Enable classification/government detection
    
    Returns:
        List of detected spans
    """
    orchestrator = DetectorOrchestrator(
        config=config,
        enable_secrets=enable_secrets,
        enable_financial=enable_financial,
        enable_government=enable_government,
    )
    return orchestrator.detect(text)
