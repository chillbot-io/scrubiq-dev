"""Token store with SQLite persistence."""

import hashlib
import logging
import threading
from datetime import datetime
from typing import Optional, List, Dict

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
    # New types from structured extractor
    "PHYSICAL_DESC": "PHYS",  # Height, weight, eye color, etc.
    "DOCUMENT_ID": "DOCID",  # Document discriminator, DCN
    "ID_NUMBER": "ID",  # Generic ID when type unknown
    "FACILITY": "FACILITY",  # Hospital, clinic name
    # Prescription
    "RX_NUMBER": "RX",
}


class TokenStore:
    """
    Encrypted token storage backed by SQLite.
    
    Tokens map PHI values to placeholders like [PATIENT_1].
    Same value + same type = same token (case-insensitive).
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

    def get_or_create(
        self,
        value: str,
        entity_type: str,
        safe_harbor_value: str = None
    ) -> str:
        """
        Get existing token or create new one (atomic).
        
        Uses INSERT OR IGNORE + SELECT pattern to avoid race conditions
        when multiple requests try to tokenize the same value.
        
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
            row = self._db.conn.execute("""
                SELECT token FROM tokens
                WHERE session_id = ? AND lookup_hash = ?
            """, (self._session_id, lookup)).fetchone()

            if row:
                return row["token"]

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
        """List all tokens in session."""
        rows = self._db.fetchall("""
            SELECT token FROM tokens WHERE session_id = ? ORDER BY id
        """, (self._session_id,))
        return [row["token"] for row in rows]

    def get_name_token_mappings(self) -> Dict[str, tuple]:
        """
        Get all NAME-type token mappings for partial name matching.
        
        Returns:
            Dict mapping token -> (decrypted_value, entity_type)
            Only includes NAME, NAME_PATIENT, NAME_PROVIDER, NAME_RELATIVE types.
        """
        name_types = ("NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE")
        placeholders = ",".join("?" * len(name_types))
        
        rows = self._db.fetchall(f"""
            SELECT token, entity_type, encrypted_value 
            FROM tokens 
            WHERE session_id = ? AND entity_type IN ({placeholders})
            ORDER BY id
        """, (self._session_id,) + name_types)
        
        result = {}
        for row in rows:
            try:
                decrypted = self._keys.decrypt(row["encrypted_value"]).decode("utf-8")
                result[row["token"]] = (decrypted, row["entity_type"])
            except Exception as e:
                logger.warning(f"Failed to decrypt token {row['token']}: {e}")
                continue
        
        return result

    def delete(self, token: str) -> bool:
        """Delete a token mapping. Returns True if deleted."""
        cursor = self._db.execute("""
            DELETE FROM tokens WHERE session_id = ? AND token = ?
        """, (self._session_id, token))
        return cursor.rowcount > 0

    def count(self) -> int:
        """Count tokens in session."""
        row = self._db.fetchone("""
            SELECT COUNT(*) as n FROM tokens WHERE session_id = ?
        """, (self._session_id,))
        return row["n"] if row else 0

    def __len__(self) -> int:
        return self.count()
