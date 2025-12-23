"""PHI tokenization - replace spans with tokens."""

from typing import List, Tuple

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
    
    Replacement order: end-to-start (preserves positions)
    
    Returns:
        Tuple of (redacted_text, spans_with_tokens)
    """
    if not spans:
        return text, spans

    # Sort by end position descending for safe replacement
    sorted_spans = sorted(spans, key=lambda s: s.end, reverse=True)

    result = text

    for span in sorted_spans:
        # For coref spans, use anchor value for token lookup (share same token)
        lookup_value = span.coref_anchor_value if span.coref_anchor_value else span.text
        
        # Get or create token for this value+type
        token = store.get_or_create(
            value=lookup_value,
            entity_type=span.entity_type,
            safe_harbor_value=span.safe_harbor_value
        )

        # Attach token to span for API response
        span.token = token

        # Replace span with token
        result = result[:span.start] + token + result[span.end:]

    return result, spans
