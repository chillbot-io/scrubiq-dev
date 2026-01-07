"""Token store with SQLite persistence and fuzzy entity matching."""

import hashlib
import logging
import threading
from datetime import datetime
from typing import Optional, List, Dict, Set

from .database import Database
from ..crypto import KeyManager
from ..crypto.aes import CryptoError
from ..types import TokenEntry
from ..constants import MAX_TOKEN_COUNT


logger = logging.getLogger(__name__)


# Token type to display prefix mapping
TOKEN_PREFIX = {
    "NAME": "NAME",  # Generic name - couldn't determine role
    "NAME_PATIENT": "PATIENT",
    "NAME_PROVIDER": "PROVIDER",
    "NAME_RELATIVE": "RELATIVE",
    "SSN": "SSN",
    "SSN_PARTIAL": "SSN",
    "DATE": "DATE",
    "DATE_DOB": "DOB",
    "DATE_RANGE": "DATE",
    "BIRTH_YEAR": "DOB",
    "AGE": "AGE",
    "PHONE": "PHONE",
    "FAX": "FAX",
    "EMAIL": "EMAIL",
    "ADDRESS": "ADDRESS",
    "ZIP": "ZIP",
    "GPS_COORDINATE": "GPS",
    "MRN": "MRN",
    "ENCOUNTER_ID": "ENCOUNTER",
    "ACCESSION_ID": "ACCESSION",
    "HEALTH_PLAN_ID": "PLAN",
    "MEDICARE_ID": "MEDICARE",
    "PHARMACY_ID": "PHARMACY",
    "MEMBER_ID": "MEMBER",
    "CREDIT_CARD": "CC",
    "ACCOUNT_NUMBER": "ACCOUNT",
    "IBAN": "IBAN",
    "ABA_ROUTING": "ABA",
    "NPI": "NPI",
    "DEA": "DEA",
    "MEDICAL_LICENSE": "LICENSE",
    "DRIVER_LICENSE": "DL",
    "STATE_ID": "STATEID",
    "PASSPORT": "PASSPORT",
    "MILITARY_ID": "MILID",
    "VIN": "VIN",
    "LICENSE_PLATE": "PLATE",
    "IP_ADDRESS": "IP",
    "MAC_ADDRESS": "MAC",
    "IMEI": "IMEI",
    "DEVICE_ID": "DEVICE",
    "URL": "URL",
    "USERNAME": "USER",
    "API_KEY": "APIKEY",
    "EMPLOYER": "EMPLOYER",
    # New types from structured extractor
    "PHYSICAL_DESC": "PHYS",  # Height, weight, eye color, etc.
    "DOCUMENT_ID": "DOCID",  # Document discriminator, DCN
    "ID_NUMBER": "ID",  # Generic ID when type unknown
    "FACILITY": "FACILITY",  # Hospital, clinic name
    # Prescription
    "RX_NUMBER": "RX",
}

# Entity types that support fuzzy matching (partial name, last name, etc.)
FUZZY_MATCH_TYPES: Set[str] = {
    "NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE",
    "PERSON",  # In case raw type comes through
}

# Title prefixes to strip for matching (case-insensitive)
NAME_PREFIXES = {"mr", "mrs", "ms", "miss", "dr", "prof", "sr", "jr"}


class TokenStore:
    """
    Encrypted token storage backed by SQLite.
    
    Tokens map PHI values to placeholders like [PATIENT_1].
    Same value + same type = same token (case-insensitive).
    
    For NAME types, fuzzy matching links variants:
    - "John Smith" and "Smith" → same token
    - "Mr. Smith" and "Bob Smith" → same token (last name match)
    - "Dr. Jane Doe" and "Jane" → same token (substring match)
    """

    def __init__(self, db: Database, keys: KeyManager, session_id: str):
        self._db = db
        self._keys = keys
        self._session_id = session_id
        self._counters: Dict[str, int] = {}
        self._counter_lock = threading.Lock()  # Thread-safe counter access
        self._load_counters()

    def _load_counters(self) -> None:
        """Load token counters from database."""
        rows = self._db.fetchall("""
            SELECT token FROM tokens WHERE session_id = ?
        """, (self._session_id,))

        for row in rows:
            token = row["token"]
            # Parse [PREFIX_N] format
            if token.startswith("[") and token.endswith("]"):
                inner = token[1:-1]
                parts = inner.rsplit("_", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    prefix = parts[0]
                    num = int(parts[1])
                    self._counters[prefix] = max(self._counters.get(prefix, 0), num)

    def _lookup_hash(self, value: str, entity_type: str) -> str:
        """Generate lookup hash for value+type (case-insensitive)."""
        normalized = f"{entity_type}:{value.lower().strip()}"
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]

    def _get_prefix(self, entity_type: str) -> str:
        """Get token prefix for entity type."""
        return TOKEN_PREFIX.get(entity_type, entity_type.upper())

    def _next_token(self, entity_type: str) -> str:
        """Generate next token for entity type (thread-safe)."""
        prefix = self._get_prefix(entity_type)
        with self._counter_lock:
            current = self._counters.get(prefix, 0)
            if current >= MAX_TOKEN_COUNT:
                raise RuntimeError(
                    f"Token counter exhausted for {prefix}. "
                    f"Maximum {MAX_TOKEN_COUNT} tokens per type per conversation."
                )
            self._counters[prefix] = current + 1
            return f"[{prefix}_{self._counters[prefix]}]"

    # =========================================================================
    # FUZZY MATCHING LOGIC
    # =========================================================================

    def _normalize_name(self, name: str) -> str:
        """Normalize name for comparison (lowercase, strip titles)."""
        name = name.lower().strip()
        parts = name.split()
        # Remove common prefixes
        if parts and parts[0].rstrip('.') in NAME_PREFIXES:
            parts = parts[1:]
        return " ".join(parts)

    def _is_fuzzy_match(self, a: str, b: str, entity_type: str) -> bool:
        """
        Check if two values are fuzzy matches.
        
        For NAME types:
        - Exact match (case-insensitive)
        - Substring match ("Smith" in "John Smith")
        - Last name match ("Mr. Smith" vs "Bob Smith")
        
        Args:
            a: First value (normalized)
            b: Second value (normalized)
            entity_type: Entity type for type-specific matching
            
        Returns:
            True if values should be considered the same entity
        """
        # Exact match
        if a == b:
            return True
        
        # Only do fuzzy matching for name types
        if entity_type not in FUZZY_MATCH_TYPES:
            return False
        
        # Normalize names (strip titles)
        a_norm = self._normalize_name(a)
        b_norm = self._normalize_name(b)
        
        # Exact after normalization
        if a_norm == b_norm:
            return True
        
        # Substring match (Bob vs Bob Smith, Smith vs John Smith)
        # Only match if the shorter string is a complete word in the longer
        if len(a_norm) < len(b_norm):
            shorter, longer = a_norm, b_norm
        else:
            shorter, longer = b_norm, a_norm
        
        # Check if shorter is a complete word in longer
        longer_parts = set(longer.split())
        shorter_parts = set(shorter.split())
        if shorter_parts and shorter_parts.issubset(longer_parts):
            return True
        
        # Last name match
        a_parts = a_norm.split()
        b_parts = b_norm.split()
        if a_parts and b_parts:
            # Compare last names
            if a_parts[-1] == b_parts[-1] and len(a_parts[-1]) >= 2:
                return True
        
        return False

    def _find_fuzzy_match(self, value: str, entity_type: str) -> Optional[str]:
        """
        Find existing token via fuzzy matching.
        
        Decrypts existing tokens of the same type family and checks
        for fuzzy matches. This is slower than hash lookup but catches
        partial names like "Smith" → "John Smith".
        
        Args:
            value: Value to match
            entity_type: Entity type
            
        Returns:
            Existing token if fuzzy match found, None otherwise
        """
        # Only fuzzy match for name types
        if entity_type not in FUZZY_MATCH_TYPES:
            return None
        
        value_norm = value.lower().strip()
        
        # Get all name-type tokens for this session
        # Include all NAME variants in the search
        name_types = tuple(FUZZY_MATCH_TYPES)
        placeholders = ",".join("?" * len(name_types))
        
        rows = self._db.fetchall(f"""
            SELECT DISTINCT token, entity_type, encrypted_value 
            FROM tokens 
            WHERE session_id = ? AND entity_type IN ({placeholders})
        """, (self._session_id,) + name_types)
        
        for row in rows:
            try:
                existing_value = self._keys.decrypt(row["encrypted_value"]).decode("utf-8")
                existing_norm = existing_value.lower().strip()
                
                if self._is_fuzzy_match(value_norm, existing_norm, entity_type):
                    logger.debug(
                        f"Fuzzy match: '{value}' matched existing '{existing_value}' → {row['token']}"
                    )
                    return row["token"]
                    
            except Exception as e:
                logger.warning(f"Failed to decrypt token {row['token']} for fuzzy match: {e}")
                continue
        
        return None

    def add_variant(self, token: str, value: str, entity_type: str) -> None:
        """
        Add a variant mapping to an existing token.
        
        This allows fast hash lookup for the new variant in future calls.
        
        Args:
            token: Existing token like [NAME_1]
            value: New variant value (e.g., "Smith" when token has "John Smith")
            entity_type: Entity type
        """
        lookup = self._lookup_hash(value, entity_type)
        
        # Check if this exact variant already exists
        existing = self._db.fetchone("""
            SELECT token FROM tokens 
            WHERE session_id = ? AND lookup_hash = ?
        """, (self._session_id, lookup))
        
        if existing:
            # Already have this variant
            return
        
        # Get the original row to copy safe_harbor pattern
        original = self._db.fetchone("""
            SELECT encrypted_safe_harbor FROM tokens
            WHERE session_id = ? AND token = ?
            LIMIT 1
        """, (self._session_id, token))
        
        # Encrypt the variant
        encrypted_value = self._keys.encrypt(value.encode("utf-8"))
        
        # Use token as safe harbor for variants (same as original behavior)
        encrypted_sh = original["encrypted_safe_harbor"] if original else self._keys.encrypt(token.encode("utf-8"))
        
        # Get entity_type from existing token if not provided
        if not entity_type:
            type_row = self._db.fetchone("""
                SELECT entity_type FROM tokens WHERE session_id = ? AND token = ? LIMIT 1
            """, (self._session_id, token))
            entity_type = type_row["entity_type"] if type_row else "NAME"
        
        # Insert variant as new row with same token
        self._db.execute("""
            INSERT OR IGNORE INTO tokens
            (session_id, token, entity_type, lookup_hash, encrypted_value, encrypted_safe_harbor)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (self._session_id, token, entity_type, lookup, encrypted_value, encrypted_sh))
        
        logger.debug(f"Added variant '{value}' for token {token}")

    # =========================================================================
    # MAIN API
    # =========================================================================

    def get_or_create(
        self,
        value: str,
        entity_type: str,
        safe_harbor_value: str = None
    ) -> str:
        """
        Get existing token or create new one (atomic).
        
        Matching order:
        1. Exact hash lookup (fast path)
        2. Fuzzy match for NAME types (decrypt + compare)
        3. Create new token if no match
        
        When fuzzy match found, the new variant is stored for fast
        future lookups.
        
        Args:
            value: Original PHI value
            entity_type: Entity type (NAME_PATIENT, SSN, etc.)
            safe_harbor_value: Transformed value (optional)
        
        Returns:
            Token string like [PATIENT_1]
        
        Raises:
            ValueError: If value is empty or whitespace-only
            TypeError: If value is None
        """
        # Validate value
        if value is None:
            raise TypeError("Value cannot be None")
        if not isinstance(value, str):
            raise TypeError(f"Value must be a string, got {type(value).__name__}")
        if not value.strip():
            raise ValueError("Value cannot be empty or whitespace-only")
        
        lookup = self._lookup_hash(value, entity_type)

        with self._db.transaction():
            # Step 1: Exact hash lookup (fast path)
            row = self._db.conn.execute("""
                SELECT token FROM tokens
                WHERE session_id = ? AND lookup_hash = ?
            """, (self._session_id, lookup)).fetchone()

            if row:
                return row["token"]

            # Step 2: Fuzzy match for NAME types
            fuzzy_token = self._find_fuzzy_match(value, entity_type)
            if fuzzy_token:
                # Store this variant for fast future lookup
                self.add_variant(fuzzy_token, value, entity_type)
                return fuzzy_token

            # Step 3: No match - create new token
            token = self._next_token(entity_type)
            
            # If no safe harbor value provided, use the token itself
            # (compliant per §164.514(c) - re-identification codes are permitted)
            if safe_harbor_value is None:
                safe_harbor_value = token

            encrypted_value = self._keys.encrypt(value.encode("utf-8"))
            encrypted_sh = self._keys.encrypt(safe_harbor_value.encode("utf-8"))

            # INSERT OR IGNORE handles race condition if another
            # transaction inserted between our SELECT and INSERT
            self._db.conn.execute("""
                INSERT OR IGNORE INTO tokens
                (session_id, token, entity_type, lookup_hash,
                 encrypted_value, encrypted_safe_harbor)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (self._session_id, token, entity_type, lookup,
                  encrypted_value, encrypted_sh))

            # If our insert was ignored (race condition), fetch the winner's token
            if self._db.conn.execute("SELECT changes()").fetchone()[0] == 0:
                row = self._db.conn.execute("""
                    SELECT token FROM tokens
                    WHERE session_id = ? AND lookup_hash = ?
                """, (self._session_id, lookup)).fetchone()
                # Rollback our counter increment since we didn't use the token
                prefix = self._get_prefix(entity_type)
                with self._counter_lock:
                    self._counters[prefix] = max(0, self._counters.get(prefix, 1) - 1)
                return row["token"]

            return token

    def get(self, token: str, use_safe_harbor: bool = False) -> Optional[str]:
        """
        Get value for token.
        
        Args:
            token: Token string like [PATIENT_1]
            use_safe_harbor: Return Safe Harbor value instead of original.
                            Falls back to original if safe_harbor is NULL.
        
        Returns:
            Decrypted value or None if not found or decryption fails
        """
        row = self._db.fetchone("""
            SELECT encrypted_value, encrypted_safe_harbor FROM tokens
            WHERE session_id = ? AND token = ?
            LIMIT 1
        """, (self._session_id, token))

        if not row:
            return None

        # Choose value: safe_harbor if requested and available, else original
        if use_safe_harbor and row["encrypted_safe_harbor"]:
            encrypted = row["encrypted_safe_harbor"]
        elif row["encrypted_value"]:
            encrypted = row["encrypted_value"]
        else:
            return None

        # Log decryption failures
        try:
            return self._keys.decrypt(encrypted).decode("utf-8")
        except CryptoError as e:
            logger.error(
                f"Token decryption failed for {token}: {e}. "
                "This may indicate database corruption or key mismatch."
            )
            return None
        except UnicodeDecodeError as e:
            logger.error(
                f"Token decode failed for {token}: {e}. "
                "Decrypted data is not valid UTF-8."
            )
            return None

    def get_entry(self, token: str) -> Optional[TokenEntry]:
        """Get full token entry."""
        row = self._db.fetchone("""
            SELECT token, entity_type, encrypted_value, encrypted_safe_harbor, created_at
            FROM tokens WHERE session_id = ? AND token = ?
            LIMIT 1
        """, (self._session_id, token))

        if not row:
            return None

        return TokenEntry(
            token=row["token"],
            entity_type=row["entity_type"],
            original_value=self._keys.decrypt(row["encrypted_value"]).decode("utf-8"),
            safe_harbor_value=self._keys.decrypt(row["encrypted_safe_harbor"]).decode("utf-8"),
            session_id=self._session_id,
            created_at=datetime.fromisoformat(row["created_at"])
        )

    def list_tokens(self) -> List[str]:
        """List all unique tokens in session."""
        rows = self._db.fetchall("""
            SELECT DISTINCT token FROM tokens WHERE session_id = ? ORDER BY token
        """, (self._session_id,))
        return [row["token"] for row in rows]

    def get_name_token_mappings(self) -> Dict[str, tuple]:
        """
        Get all NAME-type token mappings for partial name matching.
        
        Returns:
            Dict mapping token -> (decrypted_value, entity_type)
            Only includes NAME, NAME_PATIENT, NAME_PROVIDER, NAME_RELATIVE types.
        """
        name_types = tuple(FUZZY_MATCH_TYPES)
        placeholders = ",".join("?" * len(name_types))
        
        rows = self._db.fetchall(f"""
            SELECT token, entity_type, encrypted_value 
            FROM tokens 
            WHERE session_id = ? AND entity_type IN ({placeholders})
            ORDER BY id
        """, (self._session_id,) + name_types)
        
        result = {}
        for row in rows:
            # Only keep first value per token (the original)
            if row["token"] in result:
                continue
            try:
                decrypted = self._keys.decrypt(row["encrypted_value"]).decode("utf-8")
                result[row["token"]] = (decrypted, row["entity_type"])
            except Exception as e:
                logger.warning(f"Failed to decrypt token {row['token']}: {e}")
                continue
        
        return result

    def get_all_variants(self, token: str) -> List[str]:
        """
        Get all variant values stored for a token.
        
        Args:
            token: Token string like [NAME_1]
            
        Returns:
            List of all decrypted values (original + variants)
        """
        rows = self._db.fetchall("""
            SELECT encrypted_value FROM tokens
            WHERE session_id = ? AND token = ?
        """, (self._session_id, token))
        
        variants = []
        for row in rows:
            try:
                value = self._keys.decrypt(row["encrypted_value"]).decode("utf-8")
                variants.append(value)
            except Exception as e:
                logger.warning(f"Failed to decrypt variant for {token}: {e}")
        
        return variants

    def delete(self, token: str) -> bool:
        """Delete a token and all its variants. Returns True if deleted."""
        cursor = self._db.execute("""
            DELETE FROM tokens WHERE session_id = ? AND token = ?
        """, (self._session_id, token))
        return cursor.rowcount > 0

    def count(self) -> int:
        """Count unique tokens in session."""
        row = self._db.fetchone("""
            SELECT COUNT(DISTINCT token) as n FROM tokens WHERE session_id = ?
        """, (self._session_id,))
        return row["n"] if row else 0

    def __len__(self) -> int:
        return self.count()
