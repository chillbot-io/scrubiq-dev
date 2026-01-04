"""
Shared detection pipeline.

Used by both ChiefResident (full-featured) and Redactor (lightweight SDK).
Ensures consistent detection behavior across all modes.
"""

import logging
from typing import List, Optional, Tuple, Set
from dataclasses import dataclass, field

from ..types import Span
from ..config import Config

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for pipeline execution."""
    # Confidence filtering
    min_confidence: float = 0.5
    confidence_thresholds: Optional[dict] = None  # Per-type thresholds
    
    # Type filtering
    entity_types: Optional[List[str]] = None  # Include only these
    exclude_types: Optional[List[str]] = None  # Exclude these
    
    # Allowlist
    allowlist: Set[str] = field(default_factory=set)
    
    # Feature flags
    normalize_names: bool = True
    expand_repeats: bool = True
    geo_filter_facilities: bool = True
    coreference: bool = True
    safe_harbor: bool = True
    apply_allowlist: bool = True
    
    # Coreference settings
    coref_window_sentences: int = 3
    coref_max_expansions: int = 10
    coref_min_anchor_confidence: float = 0.85
    coref_confidence_decay: float = 0.1


def run_detection(
    text: str,
    detectors,  # DetectorOrchestrator
    config: Optional[PipelineConfig] = None,
) -> Tuple[str, List[Span]]:
    """
    Run the detection portion of the pipeline.
    
    Steps:
        1. Normalize text
        2. Detect entities
        3. Merge overlapping spans
    
    Args:
        text: Raw input text
        detectors: DetectorOrchestrator instance
        config: Pipeline configuration
    
    Returns:
        (normalized_text, spans) - normalized text and detected spans
    """
    from .normalizer import normalize_text
    from .merger import merge_spans
    
    config = config or PipelineConfig()
    
    # 1. Normalize
    normalized = normalize_text(text)
    
    # 2. Detect
    raw_spans = detectors.detect(normalized)
    
    # 3. Merge overlapping spans
    merged = merge_spans(raw_spans, config.min_confidence, text=normalized)
    
    return normalized, merged


def run_post_processing(
    text: str,
    spans: List[Span],
    config: Optional[PipelineConfig] = None,
    session_id: Optional[str] = None,
    dictionaries_dir: Optional[str] = None,
) -> List[Span]:
    """
    Run post-processing steps on detected spans.
    
    Steps (configurable):
        1. Normalize name types
        2. Expand repeated values
        3. Filter facilities by geo signals
        4. Coreference resolution
        5. Safe Harbor transforms
        6. Allowlist filtering
    
    Args:
        text: Normalized text
        spans: Detected spans from run_detection
        config: Pipeline configuration
        session_id: Session ID for safe harbor date shifting
        dictionaries_dir: Path to dictionaries for geo signals
    
    Returns:
        Post-processed spans
    """
    config = config or PipelineConfig()
    result = spans.copy()
    
    # 1. Normalize name types
    if config.normalize_names:
        from .merger import normalize_name_types
        result = normalize_name_types(result, text)
    
    # 2. Expand repeated values
    if config.expand_repeats:
        from .repeats import expand_repeated_values
        result = expand_repeated_values(
            text, result, min_confidence=config.min_confidence
        )
    
    # 3. Filter facilities by geo signals
    if config.geo_filter_facilities and dictionaries_dir:
        from .geo_signals import load_geo_signals, should_redact_facility
        geo_signals = load_geo_signals(dictionaries_dir)
        if geo_signals:
            address_spans = [
                (s.start, s.end) for s in result 
                if s.entity_type in ("ADDRESS", "ZIP")
            ]
            result = [
                s for s in result
                if s.entity_type != "FACILITY" or should_redact_facility(
                    s.text, s.start, s.end, address_spans, geo_signals
                )
            ]
    
    # 4. Coreference resolution
    if config.coreference:
        try:
            from .coref import resolve_coreferences
            result = resolve_coreferences(
                text,
                result,
                window_sentences=config.coref_window_sentences,
                max_expansions_per_anchor=config.coref_max_expansions,
                min_anchor_confidence=config.coref_min_anchor_confidence,
                confidence_decay=config.coref_confidence_decay,
            )
        except ImportError:
            logger.debug("Coreference not available, skipping")
    
    # 5. Safe Harbor transforms
    if config.safe_harbor:
        from .safe_harbor import apply_safe_harbor
        result = apply_safe_harbor(result, session_id)
    
    # 6. Allowlist filtering
    if config.apply_allowlist:
        from .allowlist import apply_allowlist
        result = apply_allowlist(text, result)
    
    # Filter zero-confidence spans
    result = [s for s in result if s.confidence > 0]
    
    return result


def filter_spans(
    spans: List[Span],
    config: PipelineConfig,
) -> List[Span]:
    """
    Filter spans by confidence, type, and allowlist.
    
    This is a simplified filter for SDK mode where we don't need
    the full post-processing pipeline.
    
    Args:
        spans: Detected spans
        config: Pipeline configuration
    
    Returns:
        Filtered spans
    """
    result = []
    allowlist_lower = {a.lower() for a in config.allowlist}
    
    for span in spans:
        # Confidence filter
        if span.confidence < config.min_confidence:
            continue
        
        # Per-type threshold
        if config.confidence_thresholds:
            type_threshold = config.confidence_thresholds.get(span.entity_type)
            if type_threshold and span.confidence < type_threshold:
                continue
        
        # Type filter (include)
        if config.entity_types and span.entity_type not in config.entity_types:
            continue
        
        # Type filter (exclude)
        if config.exclude_types and span.entity_type in config.exclude_types:
            continue
        
        # Allowlist filter
        if span.text.lower() in allowlist_lower:
            continue
        
        result.append(span)
    
    return result


def run_full_pipeline(
    text: str,
    detectors,
    config: Optional[PipelineConfig] = None,
    session_id: Optional[str] = None,
    dictionaries_dir: Optional[str] = None,
) -> Tuple[str, List[Span]]:
    """
    Run the complete detection pipeline.
    
    Convenience function that combines run_detection and run_post_processing.
    
    Args:
        text: Raw input text
        detectors: DetectorOrchestrator instance
        config: Pipeline configuration
        session_id: Session ID for safe harbor
        dictionaries_dir: Path to dictionaries
    
    Returns:
        (normalized_text, processed_spans)
    """
    config = config or PipelineConfig()
    
    # Detection
    normalized, spans = run_detection(text, detectors, config)
    
    # Post-processing
    processed = run_post_processing(
        normalized, spans, config, session_id, dictionaries_dir
    )
    
    return normalized, processed
