"""ONNX-based ML detectors for fast inference.

Loads ONNX models converted by convert_to_onnx.py.
Falls back to PyTorch if ONNX not available.
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Tuple

from ..types import Span, Tier
from .base import BaseDetector

logger = logging.getLogger(__name__)


class ONNXDetector(BaseDetector):
    """Base class for ONNX-based NER detectors.
    
    Expects files created by convert_to_onnx.py:
        - {model_name}.onnx: The ONNX model
        - {model_name}_tokenizer/: HuggingFace tokenizer
        - {model_name}.labels.json: Label mappings
    """

    name = "onnx"
    tier = Tier.ML
    label_map: Dict[str, str] = {}  # Override in subclass

    def __init__(self, model_dir: Optional[Path] = None, model_name: str = "model"):
        self.model_dir = model_dir
        self.model_name = model_name
        self._session = None
        self._tokenizer = None
        self._id2label: Dict[int, str] = {}
        self._loaded = False

    def is_available(self) -> bool:
        return self._loaded

    def _get_onnx_path(self) -> Optional[Path]:
        """Find ONNX model file."""
        if not self.model_dir:
            return None
        
        onnx_path = self.model_dir / f"{self.model_name}.onnx"
        if onnx_path.exists():
            return onnx_path
        return None

    def load(self) -> bool:
        """Load ONNX model and tokenizer.
        
        Returns:
            True if loaded successfully
        """
        onnx_path = self._get_onnx_path()
        if not onnx_path:
            logger.debug(f"{self.name}: ONNX model not found at {self.model_dir}")
            return False

        tokenizer_path = self.model_dir / f"{self.model_name}_tokenizer"
        labels_path = self.model_dir / f"{self.model_name}.labels.json"

        if not tokenizer_path.exists():
            logger.debug(f"{self.name}: Tokenizer not found at {tokenizer_path}")
            return False

        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as e:
            logger.warning(f"{self.name}: Missing dependency: {e}")
            logger.warning("Install with: pip install onnxruntime transformers")
            return False

        try:
            # Load ONNX session with optimizations
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 4
            
            self._session = ort.InferenceSession(
                str(onnx_path),
                sess_options,
                providers=['CPUExecutionProvider'],
            )
            
            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
            
            # Load label mappings
            if labels_path.exists():
                with open(labels_path) as f:
                    label_data = json.load(f)
                    # id2label comes as {str(int): label}
                    self._id2label = {int(k): v for k, v in label_data.get('id2label', {}).items()}
            
            logger.info(f"{self.name}: ONNX model loaded from {onnx_path}")
            self._loaded = True
            return True

        except Exception as e:
            logger.error(f"{self.name}: Failed to load ONNX model: {e}")
            return False

    def detect(self, text: str) -> List[Span]:
        """Run NER inference using ONNX runtime.
        
        Returns list of Spans with detected entities.
        """
        if not self._loaded or not self._session:
            return []

        try:
            # Tokenize
            inputs = self._tokenizer(
                text,
                return_tensors="np",
                padding=True,
                truncation=True,
                max_length=512,
                return_offsets_mapping=True,
            )
            
            # Get offset mapping before removing it for inference
            offset_mapping = inputs.pop('offset_mapping')[0]
            
            # Run inference
            outputs = self._session.run(
                None,
                {
                    'input_ids': inputs['input_ids'],
                    'attention_mask': inputs['attention_mask'],
                }
            )
            
            logits = outputs[0][0]  # [sequence_length, num_labels]
            predictions = np.argmax(logits, axis=-1)
            confidences = np.max(self._softmax(logits), axis=-1)
            
            # Convert predictions to spans
            spans = self._predictions_to_spans(
                text, predictions, confidences, offset_mapping
            )
            
            return spans

        except Exception as e:
            logger.error(f"{self.name}: Inference failed: {e}")
            return []

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax values."""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def _predictions_to_spans(
        self,
        text: str,
        predictions: np.ndarray,
        confidences: np.ndarray,
        offset_mapping: np.ndarray,
    ) -> List[Span]:
        """Convert token predictions to character-level spans.
        
        Handles BIO tagging and merges consecutive same-entity tokens.
        """
        spans = []
        current_entity = None
        current_start = None
        current_end = None
        current_confidence = 0.0
        
        for idx, (pred, conf, (start, end)) in enumerate(
            zip(predictions, confidences, offset_mapping)
        ):
            # Skip special tokens (offset 0,0)
            if start == end == 0:
                continue
            
            label = self._id2label.get(int(pred), "O")
            
            # Parse BIO tag
            if label.startswith("B-"):
                # Save previous entity if exists
                if current_entity:
                    spans.append(self._create_span(
                        text, current_start, current_end,
                        current_entity, current_confidence
                    ))
                
                # Start new entity
                current_entity = label[2:]  # Remove B-
                current_start = int(start)
                current_end = int(end)
                current_confidence = float(conf)
                
            elif label.startswith("I-") and current_entity:
                # Continue current entity (if same type)
                entity_type = label[2:]
                if entity_type == current_entity:
                    current_end = int(end)
                    current_confidence = min(current_confidence, float(conf))
                else:
                    # Different type - save and start new
                    spans.append(self._create_span(
                        text, current_start, current_end,
                        current_entity, current_confidence
                    ))
                    current_entity = entity_type
                    current_start = int(start)
                    current_end = int(end)
                    current_confidence = float(conf)
                    
            elif label != "O" and not label.startswith(("B-", "I-")):
                # Non-BIO label (e.g., just "PATIENT")
                if current_entity == label:
                    # Continue
                    current_end = int(end)
                    current_confidence = min(current_confidence, float(conf))
                else:
                    # Save previous and start new
                    if current_entity:
                        spans.append(self._create_span(
                            text, current_start, current_end,
                            current_entity, current_confidence
                        ))
                    current_entity = label
                    current_start = int(start)
                    current_end = int(end)
                    current_confidence = float(conf)
            else:
                # O label - save current entity if exists
                if current_entity:
                    spans.append(self._create_span(
                        text, current_start, current_end,
                        current_entity, current_confidence
                    ))
                    current_entity = None
        
        # Don't forget last entity
        if current_entity:
            spans.append(self._create_span(
                text, current_start, current_end,
                current_entity, current_confidence
            ))
        
        return spans

    def _create_span(
        self,
        text: str,
        start: int,
        end: int,
        entity_type: str,
        confidence: float,
    ) -> Span:
        """Create a Span with canonical entity type.
        
        Expands span to word boundaries to prevent partial PHI leaks
        like "J[NAME_1]rner" instead of "[NAME_1]".
        """
        # Expand start to beginning of word
        while start > 0 and not text[start - 1].isspace():
            start -= 1
        
        # Expand end to end of word
        while end < len(text) and not text[end].isspace():
            end += 1
        
        # Map to canonical type
        canonical_type = self.label_map.get(entity_type, entity_type)
        canonical_type = self.label_map.get(f"B-{entity_type}", canonical_type)
        
        return Span(
            start=start,
            end=end,
            text=text[start:end],
            entity_type=canonical_type,
            confidence=confidence,
            detector=self.name,
            tier=self.tier,
        )


# Label mappings (same as ml.py)
PHI_BERT_LABELS: Dict[str, str] = {
    "PATIENT": "NAME_PATIENT",
    "HCW": "NAME_PROVIDER",
    "NAME": "NAME",
    "DATE": "DATE",
    "AGE": "AGE",
    "ID": "MRN",
    "MRN": "MRN",
    "PHONE": "PHONE",
    "VENDOR": "FACILITY",
}

PII_BERT_LABELS: Dict[str, str] = {
    "B-NAME": "NAME",
    "I-NAME": "NAME",
    "B-DOB": "DATE_DOB",
    "I-DOB": "DATE_DOB",
    "B-SSN": "SSN",
    "I-SSN": "SSN",
    "B-LICENSE": "DRIVER_LICENSE",
    "I-LICENSE": "DRIVER_LICENSE",
    "B-PASSPORT": "PASSPORT",
    "I-PASSPORT": "PASSPORT",
    "B-VIN": "VIN",
    "I-VIN": "VIN",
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
    "B-ADDRESS": "ADDRESS",
    "I-ADDRESS": "ADDRESS",
    "B-CREDIT_CARD": "CREDIT_CARD",
    "I-CREDIT_CARD": "CREDIT_CARD",
    "B-ACCOUNT": "ACCOUNT_NUMBER",
    "I-ACCOUNT": "ACCOUNT_NUMBER",
    "B-IBAN": "IBAN",
    "I-IBAN": "IBAN",
}


class PHIBertONNXDetector(ONNXDetector):
    """Stanford Clinical PHI-BERT detector (ONNX)."""
    
    name = "phi_bert"
    label_map = PHI_BERT_LABELS

    def __init__(self, model_dir: Optional[Path] = None):
        super().__init__(model_dir, model_name="phi_bert")
        if model_dir:
            self.load()


class PIIBertONNXDetector(ONNXDetector):
    """Custom PII-BERT detector (ONNX)."""
    
    name = "pii_bert"
    label_map = PII_BERT_LABELS

    def __init__(self, model_dir: Optional[Path] = None):
        super().__init__(model_dir, model_name="pii_bert")
        if model_dir:
            self.load()
