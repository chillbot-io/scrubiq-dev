"""Detector orchestrator - runs all detectors in parallel."""

import atexit
from concurrent.futures import ThreadPoolExecutor, TimeoutError, Future
from typing import List, Optional, Dict
import logging

from ..types import Span
from ..config import Config
from .base import BaseDetector
from .checksum import ChecksumDetector
from .patterns import PatternDetector
from .ml import PHIBertDetector, PIIBertDetector
from .ml_onnx import PHIBertONNXDetector, PIIBertONNXDetector
from .dictionaries import DictionaryDetector


logger = logging.getLogger(__name__)

# Default timeout per detector (seconds)
# ONNX models are fast, but keep high for PyTorch fallback
DETECTOR_TIMEOUT = 120.0

# L12 FIX: Module-level thread pool for reuse
# Created lazily on first use, shared across all DetectorOrchestrator instances
_SHARED_EXECUTOR: Optional[ThreadPoolExecutor] = None
_MAX_WORKERS = 8  # Cap workers regardless of detector count


def _get_executor() -> ThreadPoolExecutor:
    """Get or create the shared thread pool."""
    global _SHARED_EXECUTOR
    if _SHARED_EXECUTOR is None:
        _SHARED_EXECUTOR = ThreadPoolExecutor(
            max_workers=_MAX_WORKERS,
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
    
    - Parallel execution via shared ThreadPoolExecutor
    - Timeout per detector (graceful degradation)
    - Failures don't affect other detectors
    - Prefers ONNX models (fast) over PyTorch (slow)
    """

    def __init__(self, config: Optional[Config] = None, parallel: bool = True):
        self.config = config or Config()
        self.parallel = parallel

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
        
        # PHI-BERT: Try ONNX first, then PyTorch
        phi_bert_added = False
        if (models_dir / "phi_bert.onnx").exists():
            detector = PHIBertONNXDetector(models_dir)
            if detector.is_available():
                self._detectors.append(detector)
                phi_bert_added = True
                logger.info("PHI-BERT: Using ONNX model (fast)")
        
        if not phi_bert_added and self.config.phi_bert_path.exists():
            detector = PHIBertDetector(self.config.phi_bert_path)
            if detector.is_available():
                self._detectors.append(detector)
                logger.info("PHI-BERT: Using PyTorch model (slow - run convert_to_onnx.py)")
        
        # PII-BERT: Try ONNX first, then PyTorch
        pii_bert_added = False
        if (models_dir / "pii_bert.onnx").exists():
            detector = PIIBertONNXDetector(models_dir)
            if detector.is_available():
                self._detectors.append(detector)
                pii_bert_added = True
                logger.info("PII-BERT: Using ONNX model (fast)")
        
        if not pii_bert_added and self.config.pii_bert_path.exists():
            detector = PIIBertDetector(self.config.pii_bert_path)
            if detector.is_available():
                self._detectors.append(detector)
                logger.info("PII-BERT: Using PyTorch model (slow - run convert_to_onnx.py)")

    def detect(self, text: str, timeout: float = DETECTOR_TIMEOUT) -> List[Span]:
        """
        Run all detectors on text.
        
        Args:
            text: Normalized input text
            timeout: Max seconds per detector
        
        Returns:
            Combined spans from all detectors (may overlap)
        """
        if not text:
            return []

        available = [d for d in self._detectors if d.is_available()]

        if not available:
            logger.critical("No detectors available")
            return []

        if self.parallel and len(available) > 1:
            return self._detect_parallel(text, available, timeout)
        else:
            return self._detect_sequential(text, available)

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
                # P2 FIX: Cancel the future (best effort - thread may still run)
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
