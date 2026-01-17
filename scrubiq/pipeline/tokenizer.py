"""PHI tokenization - replace spans with tokens."""

import logging
from typing import List, Tuple, Dict, Optional

from ..types import Span
from ..storage.tokens import TokenStore

logger = logging.getLogger(__name__)

# Entity types that support partial name matching
NAME_TYPES = frozenset([
    "NAME",
    "NAME_PATIENT", 
    "NAME_PROVIDER",
    "NAME_RELATIVE",
])


def _normalize_name(text: str) -> str:
    """Normalize name for matching."""
    return text.lower().strip()


def _is_partial_name_match(name1: str, name2: str) -> bool:
    """
    Check if one name is a partial match of another.
    
    Examples:
        "Smith" matches "John Smith" -> True
        "John" matches "John Smith" -> True  
        "John Smith" matches "Smith" -> True
        "Johnson" matches "John Smith" -> False (not a word match)
    """
    n1 = _normalize_name(name1)
    n2 = _normalize_name(name2)
    
    if n1 == n2:
        return True
    
    # Check if one is a word-boundary substring of the other
    words1 = set(n1.split())
    words2 = set(n2.split())
    
    # If any word in the shorter name matches a word in the longer name
    if words1 & words2:  # Intersection
        return True
    
    return False


def _find_matching_token(
    value: str,
    entity_type: str,
    existing_mappings: Dict[Tuple[str, str], str],
    value_for_token: Dict[str, str],
) -> Optional[str]:
    """
    Find existing token for a value, including partial name matches.
    
    Args:
        value: The PHI value to find a token for
        entity_type: The entity type
        existing_mappings: Map of (normalized_value, type) -> token
        value_for_token: Map of token -> original full value
    
    Returns:
        Existing token if found, None otherwise
    """
    norm_value = _normalize_name(value)
    lookup_key = (norm_value, entity_type)
    
    # Exact match first
    if lookup_key in existing_mappings:
        return existing_mappings[lookup_key]
    
    # Partial name matching only for NAME types
    if entity_type not in NAME_TYPES:
        return None
    
    # Check for partial matches against existing NAME tokens
    for (existing_value, existing_type), token in existing_mappings.items():
        if existing_type not in NAME_TYPES:
            continue
        
        if _is_partial_name_match(norm_value, existing_value):
            logger.debug(
                f"Partial name match: '{value}' -> '{existing_value}' -> {token}"
            )
            return token
    
    return None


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
    - Partial names share tokens with full names (e.g., "Smith" -> same token as "John Smith")
    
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
        lookup_key = (_normalize_name(lookup_value), span.entity_type)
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
    
    Includes:
    - Pre-loading existing NAME tokens from store for cross-message partial matching
    - Validation to prevent the same token being assigned to different values
    - Partial name matching (e.g., "Smith" gets same token as "John Smith")
    - Coref anchor value support (pronouns get same token as their anchor)
    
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
        lookup_key = (_normalize_name(lookup_value), span.entity_type)
        
        if lookup_key not in first_occurrence:
            first_occurrence[lookup_key] = span.start
            span_for_value[lookup_key] = span
    
    # Sort unique values by their first occurrence position
    ordered_keys = sorted(first_occurrence.keys(), key=lambda k: first_occurrence[k])
    
    # Assign tokens in order
    token_map: Dict[Tuple[str, str], str] = {}
    
    # Track token -> original value to detect collisions and enable partial matching
    token_to_value: Dict[str, str] = {}
    
    # Pre-load existing NAME tokens from store for cross-message partial matching
    # This allows "Smith" in message 2 to match "John Smith" from message 1
    try:
        existing_name_tokens = store.get_name_token_mappings()
        for token, (value, entity_type) in existing_name_tokens.items():
            norm_value = _normalize_name(value)
            # Add to token_map so _find_matching_token can find partial matches
            token_map[(norm_value, entity_type)] = token
            token_to_value[token] = value
            # Log token only, not the value (PHI protection)
            logger.debug(f"Pre-loaded token {token} from store")
    except Exception as e:
        logger.warning(f"Failed to pre-load NAME tokens from store: {e}")
    
    for lookup_key in ordered_keys:
        norm_value, entity_type = lookup_key
        span = span_for_value[lookup_key]
        lookup_value = span.coref_anchor_value if span.coref_anchor_value else span.text
        
        # Check for existing token (exact or partial match)
        # This now includes tokens from previous messages via pre-loading
        existing_token = _find_matching_token(
            lookup_value, entity_type, token_map, token_to_value
        )
        
        if existing_token:
            token_map[lookup_key] = existing_token
            # Log token only, not the value (PHI protection)
            logger.debug(f"Reusing token {existing_token} for {entity_type}")
            continue
        
        # Get or create new token (store handles persistence and deduplication)
        token = store.get_or_create(
            value=lookup_value,
            entity_type=span.entity_type,
            safe_harbor_value=span.safe_harbor_value
        )
        
        # Verify no collision - same token should not map to different unrelated values
        if token in token_to_value:
            existing_value = token_to_value[token]
            if not _is_partial_name_match(existing_value, lookup_value):
                # Collision detected! This shouldn't happen with proper hashing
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
