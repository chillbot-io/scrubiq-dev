"""Coreference resolution for NAME-family entities.

Per Reference Architecture v2.3, Stage 4:
- Expands NAME-family detections to include pronouns and possessives
- Runs AFTER merger on clean, non-overlapping spans
- Uses FastCoref when available, falls back to rule-based matching

Scope:
- Only NAME types: NAME, NAME_PATIENT, NAME_PROVIDER, NAME_RELATIVE
- Pronouns expanded: he, she, they, him, her, them, his, her, their
- NOT applied to: SSN, phone numbers, dates, or other non-name entities

Constraints:
- Window limit: ±2 sentences from anchor
- Cap per anchor: Maximum 3 pronoun expansions
- Confidence floor: anchor.confidence >= 0.85
- New span confidence = anchor.confidence × 0.90
"""

import logging
import re
from typing import List, Set, Optional, Tuple, Dict

from ..types import Span, Tier


logger = logging.getLogger(__name__)

# NAME-family types eligible for coreference expansion
NAME_TYPES = frozenset([
    "NAME",
    "NAME_PATIENT",
    "NAME_PROVIDER",
    "NAME_RELATIVE",
])

# Pronouns to expand (per architecture spec)
PRONOUNS = frozenset([
    "he", "she", "they",
    "him", "her", "them",
    "his", "hers", "their", "theirs",
])

# =============================================================================
# FASTCOREF INTEGRATION
# =============================================================================

_FASTCOREF_MODEL = None
_FASTCOREF_AVAILABLE = None


def _check_fastcoref_available() -> bool:
    """Check if fastcoref is installed."""
    global _FASTCOREF_AVAILABLE
    if _FASTCOREF_AVAILABLE is not None:
        return _FASTCOREF_AVAILABLE
    
    try:
        from fastcoref import FCoref
        _FASTCOREF_AVAILABLE = True
        logger.info("FastCoref available")
    except ImportError:
        _FASTCOREF_AVAILABLE = False
        logger.warning(
            "FastCoref not installed - using rule-based fallback. "
            "Install with: pip install fastcoref"
        )
    return _FASTCOREF_AVAILABLE


def _get_fastcoref_model():
    """Lazy-load FastCoref model."""
    global _FASTCOREF_MODEL
    if _FASTCOREF_MODEL is None:
        from fastcoref import FCoref
        _FASTCOREF_MODEL = FCoref(device='cpu')
        logger.info("FastCoref model loaded")
    return _FASTCOREF_MODEL


def _resolve_with_fastcoref(
    text: str,
    spans: List[Span],
    window_sentences: int,
    max_expansions_per_anchor: int,
    min_anchor_confidence: float,
    confidence_decay: float,
) -> List[Span]:
    """
    Resolve coreferences using FastCoref neural model.
    
    Algorithm:
    1. Run FastCoref to get coreference clusters
    2. Find clusters containing our NAME anchors
    3. Expand to other mentions in those clusters (with constraints)
    """
    model = _get_fastcoref_model()
    preds = model.predict(texts=[text])
    
    if not preds or not preds[0].get_clusters():
        return list(spans)
    
    # Get clusters with character offsets
    clusters_offsets = preds[0].get_clusters(as_strings=False)
    clusters_strings = preds[0].get_clusters(as_strings=True)
    
    # Build anchor lookup: (start, end) -> Span
    name_anchors: Dict[Tuple[int, int], Span] = {}
    for s in spans:
        if s.entity_type in NAME_TYPES and s.confidence >= min_anchor_confidence:
            name_anchors[(s.start, s.end)] = s
    
    if not name_anchors:
        return list(spans)
    
    def find_overlapping_anchor(start: int, end: int) -> Optional[Span]:
        """Find anchor that overlaps with given span."""
        for (a_start, a_end), anchor in name_anchors.items():
            # Check overlap
            if start < a_end and end > a_start:
                return anchor
        return None
    
    # Split text into sentences for window checking
    sentences = _split_sentences(text)
    
    # Track covered positions and expansions
    covered: Set[Tuple[int, int]] = {(s.start, s.end) for s in spans}
    anchor_expansion_count: Dict[int, int] = {}  # anchor_id -> count
    new_spans = []
    
    def overlaps_covered(start: int, end: int) -> bool:
        """Check if span overlaps with any covered span."""
        for (c_start, c_end) in covered:
            if start < c_end and end > c_start:
                return True
        return False
    
    # Process each cluster
    for cluster_offsets, cluster_strings in zip(clusters_offsets, clusters_strings):
        # Find anchor in this cluster (using overlap matching)
        anchor_span = None
        for (start, end), mention_text in zip(cluster_offsets, cluster_strings):
            anchor_span = find_overlapping_anchor(start, end)
            if anchor_span:
                break
        
        if anchor_span is None:
            continue
        
        anchor_id = id(anchor_span)
        if anchor_id not in anchor_expansion_count:
            anchor_expansion_count[anchor_id] = 0
        
        anchor_sent_idx = _get_sentence_index(anchor_span.start, sentences)
        
        # Expand to other mentions (only pronouns per architecture spec)
        for (start, end), mention_text in zip(cluster_offsets, cluster_strings):
            # Skip if overlaps with any existing span
            if overlaps_covered(start, end):
                continue
            
            # Only expand to pronouns, not other name mentions
            if mention_text.lower() not in PRONOUNS:
                continue
            
            # Check expansion cap
            if anchor_expansion_count[anchor_id] >= max_expansions_per_anchor:
                break
            
            # Check window constraint
            mention_sent_idx = _get_sentence_index(start, sentences)
            if abs(mention_sent_idx - anchor_sent_idx) > window_sentences:
                continue
            
            # Create expanded span with anchor link for token sharing
            new_span = Span(
                start=start,
                end=end,
                text=mention_text,
                entity_type=anchor_span.entity_type,
                confidence=anchor_span.confidence * confidence_decay,
                detector="fastcoref",
                tier=Tier.ML,
                coref_anchor_value=anchor_span.text,  # Link to anchor for same token
            )
            
            new_spans.append(new_span)
            covered.add((start, end))
            anchor_expansion_count[anchor_id] += 1
    
    result = list(spans) + new_spans
    result.sort(key=lambda s: s.start)
    return result


# =============================================================================
# RULE-BASED FALLBACK
# =============================================================================

# Gender heuristics for rule-based matching
MALE_PRONOUNS = frozenset(["he", "him", "his"])
FEMALE_PRONOUNS = frozenset(["she", "her", "hers"])
NEUTRAL_PRONOUNS = frozenset(["they", "them", "their", "theirs"])

PRONOUN_PATTERN = re.compile(
    r'\b(' + '|'.join(PRONOUNS) + r')\b',
    re.IGNORECASE
)

ABBREVIATIONS = {'Dr', 'Mr', 'Mrs', 'Ms', 'Jr', 'Sr', 'Prof', 'Rev', 'vs', 'etc', 'Inc', 'Ltd', 'Corp'}
SENTENCE_PATTERN = re.compile(r'[.!?]+\s+')

FEMALE_NAMES = frozenset([
    'mary', 'patricia', 'jennifer', 'linda', 'elizabeth', 'barbara', 'susan',
    'jessica', 'sarah', 'karen', 'nancy', 'lisa', 'betty', 'helen', 'sandra',
    'donna', 'carol', 'ruth', 'sharon', 'michelle', 'laura', 'jane', 'anna',
])
MALE_NAMES = frozenset([
    'james', 'john', 'robert', 'michael', 'william', 'david', 'richard',
    'joseph', 'thomas', 'charles', 'christopher', 'daniel', 'matthew', 'anthony',
    'mark', 'donald', 'steven', 'paul', 'andrew', 'joshua', 'kenneth', 'kevin',
])


def _split_sentences(text: str) -> List[Tuple[int, int, str]]:
    """Split text into sentences with positions."""
    sentences = []
    pos = 0
    
    for match in SENTENCE_PATTERN.finditer(text):
        end = match.end()
        preceding = text[max(0, match.start()-10):match.start()].split()
        if preceding and preceding[-1].rstrip('.') in ABBREVIATIONS:
            continue
        sentences.append((pos, end, text[pos:end]))
        pos = end
    
    if pos < len(text):
        sentences.append((pos, len(text), text[pos:]))
    
    return sentences


def _get_sentence_index(pos: int, sentences: List[Tuple[int, int, str]]) -> int:
    """Get sentence index for a character position."""
    for i, (start, end, _) in enumerate(sentences):
        if start <= pos < end:
            return i
    return len(sentences) - 1


def _infer_gender(name: str) -> Optional[str]:
    """Infer likely gender from name."""
    first = name.split()[0].lower().rstrip('.')
    if first in FEMALE_NAMES:
        return 'F'
    if first in MALE_NAMES:
        return 'M'
    return None


def _pronoun_matches_gender(pronoun: str, gender: Optional[str]) -> bool:
    """Check if pronoun is compatible with inferred gender."""
    p = pronoun.lower()
    if p in NEUTRAL_PRONOUNS:
        return True
    if gender is None:
        return True
    if gender == 'M' and p in MALE_PRONOUNS:
        return True
    if gender == 'F' and p in FEMALE_PRONOUNS:
        return True
    return False


def _resolve_with_rules(
    text: str,
    spans: List[Span],
    window_sentences: int,
    max_expansions_per_anchor: int,
    min_anchor_confidence: float,
    confidence_decay: float,
) -> List[Span]:
    """Rule-based pronoun resolution (fallback)."""
    if not spans:
        return []
    
    # Find NAME anchors
    anchors = []
    for s in spans:
        if s.entity_type in NAME_TYPES and s.confidence >= min_anchor_confidence:
            anchors.append((s, _infer_gender(s.text)))
    
    if not anchors:
        return list(spans)
    
    sentences = _split_sentences(text)
    if not sentences:
        return list(spans)
    
    pronoun_matches = list(PRONOUN_PATTERN.finditer(text))
    if not pronoun_matches:
        return list(spans)
    
    covered: Set[Tuple[int, int]] = {(s.start, s.end) for s in spans}
    new_spans = []
    anchor_expansions = {id(a): 0 for a, _ in anchors}
    
    for match in pronoun_matches:
        pstart, pend = match.start(), match.end()
        pronoun = match.group(0)
        
        if (pstart, pend) in covered:
            continue
        
        pronoun_sent_idx = _get_sentence_index(pstart, sentences)
        
        # Find compatible anchor
        compatible = []
        for anchor, gender in anchors:
            if anchor_expansions[id(anchor)] >= max_expansions_per_anchor:
                continue
            
            anchor_sent_idx = _get_sentence_index(anchor.start, sentences)
            if abs(pronoun_sent_idx - anchor_sent_idx) > window_sentences:
                continue
            if pstart <= anchor.end:
                continue
            if not _pronoun_matches_gender(pronoun, gender):
                continue
            
            compatible.append((anchor, gender))
        
        if not compatible:
            continue
        
        # Use closest anchor
        if len(compatible) == 1:
            anchor, _ = compatible[0]
            conf = anchor.confidence * confidence_decay
        else:
            anchor, _ = min(compatible, key=lambda x: pstart - x[0].end)
            conf = anchor.confidence * confidence_decay * 0.8  # Ambiguity penalty
        
        new_span = Span(
            start=pstart,
            end=pend,
            text=pronoun,
            entity_type=anchor.entity_type,
            confidence=conf,
            detector="coref_rules",
            tier=Tier.ML,
            coref_anchor_value=anchor.text,  # Link to anchor for same token
        )
        
        new_spans.append(new_span)
        covered.add((pstart, pend))
        anchor_expansions[id(anchor)] += 1
    
    result = list(spans) + new_spans
    result.sort(key=lambda s: s.start)
    return result


# =============================================================================
# PUBLIC API
# =============================================================================

def resolve_coreferences(
    text: str,
    spans: List[Span],
    window_sentences: int = 2,
    max_expansions_per_anchor: int = 3,
    min_anchor_confidence: float = 0.85,
    confidence_decay: float = 0.90,
    use_fastcoref: Optional[bool] = None,
) -> List[Span]:
    """
    Expand NAME-family detections to include coreferent pronouns.
    
    Per Reference Architecture v2.3:
    - Pronouns (he/she/they/etc.) linked to NAME anchors become spans
    - New spans inherit entity_type from anchor
    - New span confidence = anchor.confidence × 0.90
    
    Args:
        text: Original text
        spans: Non-overlapping spans from merger
        window_sentences: Max sentences from anchor (default: 2)
        max_expansions_per_anchor: Cap on expansions (default: 3)
        min_anchor_confidence: Anchor floor (default: 0.85)
        confidence_decay: Multiplier for expanded spans (default: 0.90)
        use_fastcoref: Force fastcoref (True), rules (False), or auto (None)
    
    Returns:
        Original spans + expanded pronoun spans
    """
    if not text or not spans:
        return list(spans) if spans else []
    
    # Determine resolver
    if use_fastcoref is None:
        use_fastcoref = _check_fastcoref_available()
    elif use_fastcoref and not _check_fastcoref_available():
        logger.warning("FastCoref requested but unavailable, using rules")
        use_fastcoref = False
    
    if use_fastcoref:
        try:
            return _resolve_with_fastcoref(
                text, spans, window_sentences, max_expansions_per_anchor,
                min_anchor_confidence, confidence_decay
            )
        except Exception as e:
            logger.error(f"FastCoref failed: {e}, falling back to rules")
    
    return _resolve_with_rules(
        text, spans, window_sentences, max_expansions_per_anchor,
        min_anchor_confidence, confidence_decay
    )


def is_fastcoref_available() -> bool:
    """Check if FastCoref is available."""
    return _check_fastcoref_available()
