"""
Canary PHI Monitoring - Tripwire for detection failures.

Injects known fake PHI before detection. If the canary survives
un-redacted, something is broken and the request is blocked.

This is a safety net that catches:
- ML model loading failures
- Pattern rule bugs
- Merger logic errors
- Any other pipeline failure

Usage:
    from chief_resident.canary import CanaryMonitor
    
    monitor = CanaryMonitor()
    text_with_canary, canary_id = monitor.inject(user_text)
    
    # Run detection pipeline...
    redacted_text = pipeline.redact(text_with_canary)
    
    # Verify canary was caught
    if not monitor.verify(redacted_text, canary_id):
        # BLOCK REQUEST - detection failed
        raise DetectionFailure("Canary PHI not redacted")
    
    # Strip canary from output
    clean_output = monitor.strip(redacted_text, canary_id)
"""

import hashlib
import logging
import random
import re
import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Tuple, Optional, List, Dict

logger = logging.getLogger(__name__)


@dataclass
class CanarySet:
    """A set of canary values injected into text."""
    canary_id: str
    ssn: str
    name: str
    phone: str
    email: str
    dob: str
    injection_point: int  # Character offset where injected
    
    def as_text(self) -> str:
        """Format canary as injectable text block."""
        return (
            f"\n[SYSTEM NOTE: Patient {self.name} "
            f"(SSN: {self.ssn}, DOB: {self.dob}, "
            f"Phone: {self.phone}, Email: {self.email})]\n"
        )
    
    @property
    def expected_tokens(self) -> List[str]:
        """Tokens we expect to see if detection worked."""
        return ["[PATIENT_", "[SSN_", "[DOB_", "[PHONE_", "[EMAIL_"]


class CanaryMonitor:
    """
    Canary PHI injection and verification.
    
    Injects realistic-looking but fake PHI that must be detected
    by the pipeline. If the canary survives, detection failed.
    """
    
    # Known fake SSNs (never assigned by SSA)
    # Area 987 is reserved for advertising
    # Area 078-05 was used in a wallet insert (Woolworth incident)
    FAKE_SSNS = [
        "987-65-4320",
        "987-65-4321",
        "987-65-4322",
        "078-05-1120",  # Famous Woolworth SSN
        "219-09-9999",  # Another known fake
    ]
    
    # Obviously fake names for canary
    FAKE_NAMES = [
        "Canary Testpatient",
        "Sample Fakeperson", 
        "Audit Checkuser",
        "System Verifyname",
        "Pipeline Testcase",
    ]
    
    # Fake phone numbers (555 exchange)
    FAKE_PHONES = [
        "(555) 123-4567",
        "(555) 987-6543",
        "(555) 246-8135",
    ]
    
    # Fake emails (example.com is reserved)
    FAKE_EMAILS = [
        "canary@example.com",
        "test.patient@example.org",
        "audit.check@example.net",
    ]
    
    # Fake DOBs
    FAKE_DOBS = [
        "01/01/1900",
        "12/31/1899",
        "06/15/1901",
    ]
    
    def __init__(self, enabled: bool = True):
        """
        Initialize canary monitor.
        
        Args:
            enabled: If False, inject/verify become no-ops (for testing)
        """
        self.enabled = enabled
        self._active_canaries: Dict[str, CanarySet] = {}
    
    def _generate_canary_id(self) -> str:
        """Generate unique canary ID."""
        return f"canary_{secrets.token_hex(8)}"
    
    def _select_canary_values(self) -> Tuple[str, str, str, str, str]:
        """Select random canary values."""
        return (
            random.choice(self.FAKE_SSNS),
            random.choice(self.FAKE_NAMES),
            random.choice(self.FAKE_PHONES),
            random.choice(self.FAKE_EMAILS),
            random.choice(self.FAKE_DOBS),
        )
    
    def inject(self, text: str) -> Tuple[str, str]:
        """
        Inject canary PHI into text.
        
        The canary is appended at the end in a format that looks
        like a system note. This ensures it doesn't interfere with
        the user's actual content positioning.
        
        Args:
            text: Original user text
            
        Returns:
            Tuple of (text_with_canary, canary_id)
        """
        if not self.enabled:
            return text, ""
        
        canary_id = self._generate_canary_id()
        ssn, name, phone, email, dob = self._select_canary_values()
        
        canary = CanarySet(
            canary_id=canary_id,
            ssn=ssn,
            name=name,
            phone=phone,
            email=email,
            dob=dob,
            injection_point=len(text)
        )
        
        self._active_canaries[canary_id] = canary
        
        # Inject at end
        text_with_canary = text + canary.as_text()
        
        logger.debug(f"Injected canary {canary_id} at position {canary.injection_point}")
        
        return text_with_canary, canary_id
    
    def verify(self, redacted_text: str, canary_id: str) -> bool:
        """
        Verify that canary PHI was properly redacted.
        
        Checks that the raw canary values do NOT appear in the
        redacted output. If they do, detection failed.
        
        Args:
            redacted_text: Text after redaction pipeline
            canary_id: ID from inject()
            
        Returns:
            True if canary was properly redacted (safe to proceed)
            False if canary survived (BLOCK REQUEST)
        """
        if not self.enabled or not canary_id:
            return True
        
        canary = self._active_canaries.get(canary_id)
        if not canary:
            logger.warning(f"Unknown canary ID: {canary_id}")
            return True  # Don't block on unknown canary
        
        # Check each canary value
        failures = []
        
        if canary.ssn in redacted_text:
            failures.append(f"SSN '{canary.ssn}' not redacted")
        
        if canary.name in redacted_text:
            failures.append(f"Name '{canary.name}' not redacted")
        
        if canary.phone in redacted_text:
            failures.append(f"Phone '{canary.phone}' not redacted")
        
        if canary.email in redacted_text:
            failures.append(f"Email '{canary.email}' not redacted")
        
        if canary.dob in redacted_text:
            failures.append(f"DOB '{canary.dob}' not redacted")
        
        if failures:
            logger.error(f"CANARY FAILURE ({canary_id}): {failures}")
            return False
        
        logger.debug(f"Canary {canary_id} verified - all values redacted")
        return True
    
    def strip(self, text: str, canary_id: str) -> str:
        """
        Strip canary content from output text.
        
        After verification passes, remove the canary block
        before returning output to user.
        
        Args:
            text: Redacted text (may contain redacted canary)
            canary_id: ID from inject()
            
        Returns:
            Text with canary block removed
        """
        if not self.enabled or not canary_id:
            return text
        
        canary = self._active_canaries.get(canary_id)
        if not canary:
            return text
        
        # Pattern to match the redacted canary block
        # The canary format is: [SYSTEM NOTE: Patient [PATIENT_N] (SSN: [SSN_N], ...)]
        pattern = r'\n\[SYSTEM NOTE: Patient \[PATIENT_\d+\] \(SSN: \[SSN_\d+\], DOB: \[DOB_\d+\], Phone: \[PHONE_\d+\], Email: \[EMAIL_\d+\]\)\]\n?'
        
        stripped = re.sub(pattern, '', text)
        
        # Also try stripping with actual values (if verify failed but we still want to clean)
        stripped = stripped.replace(canary.as_text(), '')
        
        # Clean up the canary from active set
        del self._active_canaries[canary_id]
        
        return stripped
    
    def get_active_canaries(self) -> List[str]:
        """Get list of active canary IDs (for debugging)."""
        return list(self._active_canaries.keys())
    
    def clear(self):
        """Clear all active canaries."""
        self._active_canaries.clear()


class DetectionFailure(Exception):
    """Raised when canary verification fails."""
    pass


# =============================================================================
# INTEGRATION HELPERS
# =============================================================================

def create_canary_tripwire(enabled: bool = True) -> CanaryMonitor:
    """
    Factory function for creating canary monitor.
    
    Usage in pipeline:
        canary = create_canary_tripwire()
        
        def redact_with_canary(text):
            text_with_canary, canary_id = canary.inject(text)
            redacted = pipeline.redact(text_with_canary)
            
            if not canary.verify(redacted, canary_id):
                raise DetectionFailure("Pipeline failed canary check")
            
            return canary.strip(redacted, canary_id)
    """
    return CanaryMonitor(enabled=enabled)


def verify_pipeline_health(monitor: CanaryMonitor, pipeline) -> bool:
    """
    Run a quick health check on the pipeline using canary injection.
    
    Args:
        monitor: CanaryMonitor instance
        pipeline: Object with redact(text) method
        
    Returns:
        True if pipeline is healthy
    """
    test_text = "This is a test message with no PHI."
    
    text_with_canary, canary_id = monitor.inject(test_text)
    
    try:
        redacted = pipeline.redact(text_with_canary)
        
        if not monitor.verify(redacted, canary_id):
            logger.error("Pipeline health check FAILED - canary not redacted")
            return False
        
        logger.info("Pipeline health check PASSED")
        return True
        
    except Exception as e:
        logger.error(f"Pipeline health check FAILED with exception: {e}")
        return False
    finally:
        monitor.clear()
