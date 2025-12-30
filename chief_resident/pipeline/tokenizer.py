"""PHI tokenization - replace spans with tokens."""

from typing import List, Tuple, Dict

from ..types import Span
from ..storage.tokens import TokenStore


def tokenize(text: str, spans: List[Span], store: TokenStore) -> Tuple[str, List[Span]]:
    """
    Replace PHI spans with tokens.
    
    Preconditions:
    - Spans are non-overlapping and sorted by position
    - Spans have safe_harbor_value set
    
    Postconditions:
    - All spans replaced with tokens
    - Token store updated with new mappings
    - Each span has token field populated
    - Tokens are numbered in text order (first occurrence = _1)
    
    Returns:
        Tuple of (redacted_text, spans_with_tokens)
    """
    if not spans:
        return text, spans

    # Step 1: Assign tokens in text order (by first occurrence)
    # This ensures NAME_1 is the first name to appear, NAME_2 is second, etc.
    token_map = _assign_tokens_in_text_order(spans, store)
    
    # Step 2: Apply tokens to spans and build replacement map
    for span in spans:
        lookup_value = span.coref_anchor_value if span.coref_anchor_value else span.text
        lookup_key = (lookup_value.lower().strip(), span.entity_type)
        span.token = token_map[lookup_key]

    # Step 3: Replace in reverse order (end-to-start) to preserve positions
    sorted_spans = sorted(spans, key=lambda s: s.end, reverse=True)
    result = text
    
    for span in sorted_spans:
        result = result[:span.start] + span.token + result[span.end:]

    return result, spans


def _assign_tokens_in_text_order(spans: List[Span], store: TokenStore) -> Dict[Tuple[str, str], str]:
    """
    Assign tokens to unique (value, entity_type) pairs in text order.
    
    Includes validation to prevent the same token being assigned to different values.
    
    Returns:
        Dict mapping (normalized_value, entity_type) to token string
    """
    # Sort spans by start position
    sorted_by_position = sorted(spans, key=lambda s: s.start)
    
    # Track first occurrence of each unique value
    first_occurrence: Dict[Tuple[str, str], int] = {}  # (value, type) -> position
    span_for_value: Dict[Tuple[str, str], Span] = {}  # (value, type) -> first span
    
    for span in sorted_by_position:
        lookup_value = span.coref_anchor_value if span.coref_anchor_value else span.text
        lookup_key = (lookup_value.lower().strip(), span.entity_type)
        
        if lookup_key not in first_occurrence:
            first_occurrence[lookup_key] = span.start
            span_for_value[lookup_key] = span
    
    # Sort unique values by their first occurrence position
    ordered_keys = sorted(first_occurrence.keys(), key=lambda k: first_occurrence[k])
    
    # Assign tokens in order
    token_map: Dict[Tuple[str, str], str] = {}
    
    # Track token -> original value to detect collisions
    token_to_value: Dict[str, str] = {}
    
    for lookup_key in ordered_keys:
        span = span_for_value[lookup_key]
        lookup_value = span.coref_anchor_value if span.coref_anchor_value else span.text
        
        # Get or create token (store handles persistence and deduplication)
        token = store.get_or_create(
            value=lookup_value,
            entity_type=span.entity_type,
            safe_harbor_value=span.safe_harbor_value
        )
        
        # Verify no collision - same token should not map to different values
        if token in token_to_value:
            existing_value = token_to_value[token]
            if existing_value.lower().strip() != lookup_value.lower().strip():
                # Collision detected! This shouldn't happen with proper hashing
                # Log and force a new token
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(
                    f"Token collision detected: {token} maps to both "
                    f"'{existing_value}' and '{lookup_value}'. Forcing new token."
                )
                # Force a new token by appending disambiguator
                token = store.get_or_create(
                    value=f"{lookup_value}__{span.start}",  # Make unique
                    entity_type=span.entity_type,
                    safe_harbor_value=span.safe_harbor_value
                )
        
        token_to_value[token] = lookup_value
        token_map[lookup_key] = token
    
    return token_map
