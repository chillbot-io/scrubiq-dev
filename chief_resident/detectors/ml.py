"""Tier 1: ML-based detectors (stubs for model integration)."""

from pathlib import Path
from typing import List, Optional, Dict
import logging

from ..types import Span, Tier
from .base import BaseDetector


logger = logging.getLogger(__name__)


# Label mappings from model output to canonical types
# Stanford PHI-BERT label mappings (actual model output)
# Model outputs: PATIENT, DATE, PHONE, HCW, VENDOR, MRN, AGE, etc.
PHI_BERT_LABELS: Dict[str, str] = {
    # Names
    "PATIENT": "NAME_PATIENT",
    "HCW": "NAME_PROVIDER",  # Healthcare Worker
    "NAME": "NAME",
    # Dates
    "DATE": "DATE",
    "AGE": "AGE",
    # Identifiers
    "ID": "MRN",
    "MRN": "MRN",
    "PHONE": "PHONE",
    # Context-only (will be filtered)
    "VENDOR": "FACILITY",
}

PII_BERT_LABELS: Dict[str, str] = {
    # Names
    "B-NAME": "NAME",
    "I-NAME": "NAME",
    # Dates
    "B-DOB": "DATE_DOB",
    "I-DOB": "DATE_DOB",
    # Identifiers
    "B-SSN": "SSN",
    "I-SSN": "SSN",
    "B-LICENSE": "DRIVER_LICENSE",
    "I-LICENSE": "DRIVER_LICENSE",
    "B-PASSPORT": "PASSPORT",
    "I-PASSPORT": "PASSPORT",
    "B-VIN": "VIN",
    "I-VIN": "VIN",
    # Contact
    "B-PHONE": "PHONE",
    "I-PHONE": "PHONE",
    "B-EMAIL": "EMAIL",
    "I-EMAIL": "EMAIL",
    "B-URL": "URL",
    "I-URL": "URL",
    "B-IP": "IP_ADDRESS",
    "I-IP": "IP_ADDRESS",
    "B-MAC": "MAC_ADDRESS",
    "I-MAC": "MAC_ADDRESS",
    # Location
    "B-ADDRESS": "ADDRESS",
    "I-ADDRESS": "ADDRESS",
    # Financial
    "B-CREDIT_CARD": "CREDIT_CARD",
    "I-CREDIT_CARD": "CREDIT_CARD",
    "B-ACCOUNT": "ACCOUNT_NUMBER",
    "I-ACCOUNT": "ACCOUNT_NUMBER",
    "B-IBAN": "IBAN",
    "I-IBAN": "IBAN",
}


class MLDetector(BaseDetector):
    """Base class for ML-based detectors."""

    name = "ml"
    tier = Tier.ML
    label_map: Dict[str, str] = {}

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path
        self._model = None
        self._tokenizer = None
        self._pipeline = None
        self._loaded = False

    def is_available(self) -> bool:
        """Check if model is loaded and ready."""
        return self._loaded

    def load(self) -> bool:
        """
        Load the model using HuggingFace transformers.
        
        Expected files in model_path:
        - pytorch_model.bin or model.safetensors: Model weights
        - config.json: Model config
        - tokenizer.json / tokenizer_config.json: Tokenizer
        
        Returns:
            True if loaded successfully
        """
        if not self.model_path or not self.model_path.exists():
            logger.debug(f"{self.name}: Model path not found: {self.model_path}")
            return False

        # Check for model files (either format)
        has_bin = (self.model_path / "pytorch_model.bin").exists()
        has_safetensors = (self.model_path / "model.safetensors").exists()
        has_config = (self.model_path / "config.json").exists()

        if not (has_bin or has_safetensors):
            logger.debug(f"{self.name}: No model weights found")
            return False

        if not has_config:
            logger.debug(f"{self.name}: config.json not found")
            return False

        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
            import torch

            # Load tokenizer and model
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
            self._model = AutoModelForTokenClassification.from_pretrained(str(self.model_path))
            
            # Use GPU if available
            device = 0 if torch.cuda.is_available() else -1
            
            # Create NER pipeline
            self._pipeline = pipeline(
                "ner",
                model=self._model,
                tokenizer=self._tokenizer,
                aggregation_strategy="simple",
                device=device,
            )

            logger.info(f"{self.name}: Model loaded from {self.model_path}")
            self._loaded = True
            return True

        except ImportError:
            logger.warning(f"{self.name}: transformers not installed")
            return False
        except Exception as e:
            logger.error(f"{self.name}: Failed to load model: {e}")
            return False

    def detect(self, text: str) -> List[Span]:
        """
        Run NER inference using HuggingFace pipeline.
        
        Returns list of Spans with detected entities.
        """
        if not self._loaded or not self._pipeline:
            return []

        try:
            results = self._pipeline(text)
        except Exception as e:
            logger.error(f"{self.name}: Inference failed: {e}")
            return []

        spans = []
        for r in results:
            # Get entity label (remove B-/I- prefix if pipeline didn't)
            raw_label = r.get("entity_group", r.get("entity", ""))
            
            # Map to canonical type
            canonical_type = self.label_map.get(f"B-{raw_label}", raw_label)
            
            # Skip unmapped labels
            if canonical_type == raw_label and f"B-{raw_label}" not in self.label_map:
                # Try without B- prefix (aggregation_strategy may strip it)
                canonical_type = self.label_map.get(raw_label, raw_label)
            
            start = r["start"]
            end = r["end"]
            confidence = float(r["score"])
            
            # CRITICAL: Expand to word boundaries to prevent partial PHI leaks
            # e.g., "J[NAME_1]rner" instead of "[NAME_1]"
            while start > 0 and not text[start - 1].isspace():
                start -= 1
            while end < len(text) and not text[end].isspace():
                end += 1
            
            # Extract text from original (pipeline may have subword artifacts)
            span_text = text[start:end]
            
            try:
                span = Span(
                    start=start,
                    end=end,
                    text=span_text,
                    entity_type=canonical_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=self.tier,
                )
                spans.append(span)
            except ValueError as e:
                logger.debug(f"{self.name}: Invalid span skipped: {e}")

        return spans


class PHIBertDetector(MLDetector):
    """Stanford Clinical PHI-BERT detector."""

    name = "phi_bert"
    label_map = PHI_BERT_LABELS

    def __init__(self, model_path: Optional[Path] = None):
        super().__init__(model_path)
        if model_path:
            self.load()


class PIIBertDetector(MLDetector):
    """Custom PII-BERT detector (AI4Privacy trained)."""

    name = "pii_bert"
    label_map = PII_BERT_LABELS

    def __init__(self, model_path: Optional[Path] = None):
        super().__init__(model_path)
        if model_path:
            self.load()
