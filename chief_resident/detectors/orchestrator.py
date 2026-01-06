"""Detector orchestrator - runs all detectors in parallel."""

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
from .ml import PHIBertDetector, PIIBertDetector
from .ml_onnx import PHIBertONNXDetector, PIIBertONNXDetector
from .dictionaries import DictionaryDetector
from .structured import extract_structured_phi, StructuredExtractionResult, post_process_ocr, map_span_to_original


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
    
    - Parallel execution via shared ThreadPoolExecutor
    - Timeout per detector (graceful degradation)
    - Failures don't affect other detectors
    - Prefers ONNX models (fast) over PyTorch (slow)
    """

    def __init__(self, config: Optional[Config] = None, parallel: bool = True, enable_structured: bool = True):
        self.config = config or Config()
        self.parallel = parallel
        self.enable_structured = enable_structured

        # Initialize detectors
        self._detectors: List[BaseDetector] = [
            ChecksumDetector(),
            PatternDetector(),
        ]

        # Add ML detectors - prefer ONNX over PyTorch
        self._add_ml_detectors()

        # Add dictionary detector if dictionaries exist
        if self.config.dictionaries_dir.exists():
            self._detectors.append(DictionaryDetector(self.config.dictionaries_dir))

    def _add_ml_detectors(self):
        """Add ML detectors, preferring ONNX over PyTorch."""
        models_dir = self.config.models_dir
        device = self.config.device
        cuda_device_id = self.config.cuda_device_id
        
        # PHI-BERT: Try ONNX first, then PyTorch
        phi_bert_added = False
        if (models_dir / "phi_bert.onnx").exists():
            detector = PHIBertONNXDetector(models_dir)
            if detector.is_available():
                self._detectors.append(detector)
                phi_bert_added = True
                logger.info("PHI-BERT: Using ONNX model (fast)")
        
        if not phi_bert_added and self.config.phi_bert_path.exists():
            detector = PHIBertDetector(
                self.config.phi_bert_path,
                device=device,
                cuda_device_id=cuda_device_id,
            )
            if detector.is_available():
                self._detectors.append(detector)
                logger.info(f"PHI-BERT: Using PyTorch model on {detector.get_device_used()}")
        
        # PII-BERT: Try ONNX first, then PyTorch
        pii_bert_added = False
        if (models_dir / "pii_bert.onnx").exists():
            detector = PIIBertONNXDetector(models_dir)
            if detector.is_available():
                self._detectors.append(detector)
                pii_bert_added = True
                logger.info("PII-BERT: Using ONNX model (fast)")
        
        if not pii_bert_added and self.config.pii_bert_path.exists():
            detector = PIIBertDetector(
                self.config.pii_bert_path,
                device=device,
                cuda_device_id=cuda_device_id,
            )
            if detector.is_available():
                self._detectors.append(detector)
                logger.info(f"PII-BERT: Using PyTorch model on {detector.get_device_used()}")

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
                    logger.info(
                        f"Structured extractor: {structured_result.fields_extracted} fields, "
                        f"{len(structured_result.spans)} spans"
                    )
            except Exception as e:
                logger.error(f"Structured extractor failed: {e}")
                # Continue with original text
                processed_text = text
                char_map = []

        # Step 2: Run all other detectors on (possibly processed) text
        available = [d for d in self._detectors if d.is_available()]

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
        return self._dedupe_spans(all_spans)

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

        # Step 2: Run all other detectors
        available = [d for d in self._detectors if d.is_available()]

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


def detect_all(text: str, config: Optional[Config] = None) -> List[Span]:
    """
    Convenience function to detect all PHI/PII.
    
    Creates orchestrator, runs detection, returns spans.
    """
    orchestrator = DetectorOrchestrator(config)
    return orchestrator.detect(text)
