"""Core data types for Chief Resident."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum, Enum
from typing import Optional, List, Dict, Any

__all__ = [
    # Enums
    "Tier",
    "PrivacyMode",
    "ReviewReason",
    "AuditEventType",
    # Constants
    "KNOWN_ENTITY_TYPES",
    # Data classes
    "Span",
    "TokenEntry",
    "AuditEntry",
    "ReviewItem",
    "UploadResult",
    # Result types
    "RedactionResult",
    "RestorationResult",
    "ChatResult",
]


class Tier(IntEnum):
    """Detection authority hierarchy. Higher tier = higher authority."""
    ML = 1
    PATTERN = 2
    STRUCTURED = 3  # Label-based extraction (DOB:, NAME:, etc.)
    CHECKSUM = 4    # Algorithmically validated (Luhn, etc.)

    @classmethod
    def from_value(cls, value: int) -> "Tier":
        """Convert int to Tier with validation."""
        if value not in (1, 2, 3, 4):
            raise ValueError(f"Invalid Tier value: {value}. Must be 1-4.")
        return cls(value)


class PrivacyMode(Enum):
    """Display mode for PHI in restored text."""
    REDACTED = "redacted"
    SAFE_HARBOR = "safe_harbor"
    RESEARCH = "research"


class ReviewReason(Enum):
    """Why a detection needs human review."""
    LOW_CONFIDENCE = "low_confidence"
    AMBIGUOUS_CONTEXT = "ambiguous_context"
    ALLOWLIST_EDGE = "allowlist_edge"
    COREF_UNCERTAIN = "coref_uncertain"
    ML_ONLY = "ml_only"
    NEW_PATTERN = "new_pattern"


class AuditEventType(Enum):
    """Audit log event types."""
    SESSION_START = "SESSION_START"
    SESSION_END = "SESSION_END"
    SESSION_UNLOCK = "SESSION_UNLOCK"
    SESSION_LOCK = "SESSION_LOCK"
    PHI_DETECTED = "PHI_DETECTED"
    PHI_REDACTED = "PHI_REDACTED"
    PHI_RESTORED = "PHI_RESTORED"
    IMAGE_REDACTED = "IMAGE_REDACTED"  # Visual PHI redaction in image
    FILE_PROCESSED = "FILE_PROCESSED"  # File upload processing complete
    REVIEW_APPROVED = "REVIEW_APPROVED"
    REVIEW_REJECTED = "REVIEW_REJECTED"
    ERROR = "ERROR"


# IV3: Known entity types - used for validation
# Categories: Names, Dates, Locations, IDs, Contact, Financial, Medical, Other
# Sources: HIPAA Safe Harbor, i2b2 2014, AI4Privacy, Stanford PHI-BERT
KNOWN_ENTITY_TYPES = frozenset([
    # Names
    "NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE",
    "PERSON", "PER", "PATIENT", "DOCTOR", "PHYSICIAN", "NURSE", "STAFF",
    "FIRSTNAME", "LASTNAME", "MIDDLENAME", "PREFIX", "SUFFIX", "FULLNAME",
    # Dates
    "DATE", "DATE_DOB", "DATE_TIME", "DATETIME", "TIME",
    "BIRTHDAY", "DOB", "DATEOFBIRTH", "DATE_OF_BIRTH", "BIRTH_DATE", "BIRTHDATE",
    "BIRTH_YEAR", "YEAR_OF_BIRTH", "DATE_RANGE",
    # Age
    "AGE",
    # Locations
    "ADDRESS", "ZIP", "CITY", "STATE", "COUNTRY", "COUNTY",
    "GPS_COORDINATE", "LATITUDE", "LONGITUDE", "COORDINATE", "COORDINATES",
    "GPE", "LOC", "STREET_ADDRESS", "STREET", "ZIPCODE", "LOCATION_ZIP",
    "ZIP_CODE", "POSTCODE", "LOCATION-OTHER", "LOCATION_OTHER",
    "ROOM", "ROOM_NUMBER",  # Hospital room numbers
    # Identifiers - Government
    "SSN", "SSN_PARTIAL", "US_SSN", "SOCIAL_SECURITY", "SOCIALSECURITYNUMBER",
    "UKNINUMBER",  # UK National Insurance Number
    "DRIVER_LICENSE", "LICENSE", "US_DRIVER_LICENSE", "DRIVERSLICENSE", "DRIVER_LICENSE_NUMBER",
    "STATE_ID", "STATEID",  # Non-driver state ID
    "PASSPORT", "US_PASSPORT", "PASSPORT_NUMBER", "PASSPORTNUMBER",
    "MILITARY_ID", "EDIPI", "DOD_ID",  # Military identifiers
    # Identifiers - Medical
    "MRN", "MEDICAL_RECORD", "MEDICALRECORD",
    "NPI", "DEA", "MEDICAL_LICENSE",
    "ENCOUNTER_ID", "ACCESSION_ID",
    "HEALTH_PLAN_ID", "HEALTHPLAN", "HEALTH_PLAN", "MEMBERID", "MEMBER_ID",
    "MEDICARE_ID", "PHARMACY_ID",
    # Identifiers - Vehicle
    "VIN", "VEHICLEVIN", "VEHICLE_VIN", "VEHICLE_IDENTIFICATION", "VEHICLE",
    "LICENSE_PLATE", "VEHICLEVRM", "VEHICLE_PLATE", "PLATE_NUMBER",
    # Contact
    "PHONE", "PHONE_NUMBER", "PHONENUMBER", "US_PHONE_NUMBER", "TELEPHONE", "TEL", "MOBILE", "CELL",
    "EMAIL", "EMAIL_ADDRESS", "EMAILADDRESS",
    "FAX", "FAX_NUMBER", "FAXNUMBER",
    "PAGER", "PAGER_NUMBER",
    "URL",
    "USERNAME",
    # Network/Device
    "IP_ADDRESS", "IP", "IPADDRESS", "IPV4", "IPV6",
    "MAC_ADDRESS", "MAC", "MACADDRESS",
    "DEVICE_ID", "IMEI", "DEVICE", "BIOID", "USERAGENT", "USER_AGENT",
    "BIOMETRIC_ID", "FINGERPRINT", "RETINAL", "IRIS", "VOICEPRINT", "DNA_ID",  # Safe Harbor #16
    "IMAGE_ID", "PHOTO_ID", "DICOM_UID",  # Safe Harbor #17
    "CERTIFICATE_NUMBER", "CERTIFICATION",  # Safe Harbor #11
    "CLAIM_NUMBER",  # Insurance claims
    # Financial
    "CREDIT_CARD", "CREDIT_CARD_NUMBER", "CREDITCARDNUMBER", "CREDITCARD", "CC",
    "ACCOUNT_NUMBER", "ACCOUNT", "ACCOUNTNUMBER", "BANK_ACCOUNT",
    "IBAN", "IBAN_CODE", "IBANCODE",
    "ABA_ROUTING", "ROUTING", "ROUTING_NUMBER",
    "BIC", "SWIFT", "BITCOINADDRESS",
    # Professional (i2b2)
    "PROFESSION", "OCCUPATION", "JOB", "JOB_TITLE", "JOBTITLE",
    # Medical (context-only but still valid types)
    "DRUG", "LAB_TEST", "DIAGNOSIS", "PROCEDURE", "PAYER",
    "RX_NUMBER", "PRESCRIPTION", "SCRIPT",  # Prescription numbers
    # Facility/Organization
    "FACILITY", "HOSPITAL", "ORG", "ORGANIZATION", "VENDOR",
    "COMPANYNAME", "COMPANY",
    # Stanford PHI-BERT specific
    "HCW",  # Healthcare Worker
    "ID",   # Generic identifier
    # Physical Descriptors (from IDs)
    "PHYSICAL_DESC",  # Height, weight, eye color, sex, etc.
    # Document IDs
    "DOCUMENT_ID", "ID_NUMBER",  # Document discriminator, generic IDs
    # Other
    "RELATIVE", "FAMILY",
    "UNIQUE_ID",
])


def validate_entity_type(entity_type: str) -> bool:
    """Check if entity type is known. Unknown types are logged but allowed."""
    return entity_type in KNOWN_ENTITY_TYPES


@dataclass
class Span:
    """A detected PHI/PII span with metadata."""
    start: int
    end: int
    text: str
    entity_type: str
    confidence: float
    detector: str
    tier: Tier
    safe_harbor_value: Optional[str] = None
    needs_review: bool = False
    review_reason: Optional[str] = None
    coref_anchor_value: Optional[str] = None  # For coref: original anchor text to share token
    token: Optional[str] = None  # The assigned token e.g. [NAME_1] - set during tokenization

    def __post_init__(self):
        # Enhanced validation
        if self.start < 0:
            raise ValueError(f"Invalid span: start={self.start} cannot be negative")
        if self.start >= self.end:
            raise ValueError(f"Invalid span: start={self.start} >= end={self.end}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Invalid confidence: {self.confidence}")
        # Validate text length matches span
        expected_len = self.end - self.start
        if len(self.text) != expected_len:
            raise ValueError(
                f"Invalid span: text length {len(self.text)} != span length {expected_len}"
            )
        # Validate tier is a proper Tier enum value
        if isinstance(self.tier, int) and not isinstance(self.tier, Tier):
            self.tier = Tier.from_value(self.tier)
        # IV3: Warn on unknown entity types (don't reject - could be new detector)
        if not validate_entity_type(self.entity_type):
            import logging
            logging.getLogger(__name__).warning(
                f"Unknown entity type: {self.entity_type}. "
                "Consider adding to KNOWN_ENTITY_TYPES."
            )

    def overlaps(self, other: 'Span') -> bool:
        return not (self.end <= other.start or other.end <= self.start)

    def __len__(self) -> int:
        return self.end - self.start

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI text."""
        return (
            f"Span(start={self.start}, end={self.end}, "
            f"entity_type={self.entity_type!r}, confidence={self.confidence}, "
            f"detector={self.detector!r}, tier={self.tier})"
        )


@dataclass
class TokenEntry:
    """A stored token mapping."""
    token: str
    entity_type: str
    original_value: str
    safe_harbor_value: str
    session_id: str
    created_at: datetime = field(default_factory=datetime.now)

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI (original_value, safe_harbor_value)."""
        return (
            f"TokenEntry(token={self.token!r}, entity_type={self.entity_type!r}, "
            f"session_id={self.session_id!r})"
        )


@dataclass
class AuditEntry:
    """A single audit log entry."""
    sequence: int
    event_type: AuditEventType
    timestamp: datetime
    session_id: str
    data: Dict[str, Any]
    prev_hash: str
    entry_hash: str


@dataclass
class ReviewItem:
    """An item flagged for human review.
    
    M2 FIX: Does not store original PHI text - only token reference.
    """
    id: str
    token: str  # e.g., [NAME_1] - the token that was assigned
    entity_type: str
    confidence: float
    reason: ReviewReason
    context: str  # Redacted context
    suggested_action: str
    # Removed 'span' field which contained original PHI
    created_at: datetime = field(default_factory=datetime.now)
    decision: Optional[str] = None
    decided_at: Optional[datetime] = None


@dataclass
class UploadResult:
    """Result of processing an uploaded file."""
    job_id: str
    filename: str
    original_text: str
    redacted_text: str
    spans: List[Span]
    pages: int = 1
    processing_time_ms: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class RedactionResult:
    """Result of redacting text.
    
    NOTE: Original text intentionally NOT stored here (C2 FIX).
    Use input_hash for correlation if needed.
    """
    redacted: str
    spans: List["Span"]
    tokens_created: List[str]
    needs_review: List[dict]
    processing_time_ms: float
    input_hash: str = ""  # SHA256 hash for correlation (first 32 chars)
    normalized_input: str = ""  # Normalized text (spans reference this)

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI in normalized_input."""
        return (
            f"RedactionResult(redacted=<{len(self.redacted)} chars>, "
            f"spans={len(self.spans)}, tokens={len(self.tokens_created)}, "
            f"processing_time_ms={self.processing_time_ms:.2f})"
        )


@dataclass
class RestorationResult:
    """Result of restoring tokens."""
    original: str
    restored: str
    tokens_found: List[str]
    tokens_unknown: List[str]

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI in original/restored text."""
        return (
            f"RestorationResult(original=<{len(self.original)} chars>, "
            f"restored=<{len(self.restored)} chars>, "
            f"tokens_found={len(self.tokens_found)}, tokens_unknown={len(self.tokens_unknown)})"
        )


@dataclass
class ChatResult:
    """Result of end-to-end chat."""
    request_text: str
    redacted_request: str
    response_text: str
    restored_response: str
    model: str
    provider: str
    tokens_used: int
    latency_ms: float
    spans: List["Span"]  # Detected PHI spans in user message
    conversation_id: Optional[str] = None
    error: Optional[str] = None
    normalized_input: str = ""  # Normalized text (spans reference this)

    def __repr__(self) -> str:
        """Safe repr that doesn't expose PHI in request/response text."""
        return (
            f"ChatResult(model={self.model!r}, provider={self.provider!r}, "
            f"tokens_used={self.tokens_used}, latency_ms={self.latency_ms:.2f}, "
            f"spans={len(self.spans)}, error={self.error!r})"
        )
