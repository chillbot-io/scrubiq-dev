"""ONNX-based ML detectors for fast inference.

Loads ONNX models converted by convert_to_onnx.py.
Uses standalone tokenizers (no transformers dependency).
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Tuple

from ..types import Span, Tier
from .base import BaseDetector
from .labels import PHI_BERT_LABELS, PII_BERT_LABELS

logger = logging.getLogger(__name__)


class ONNXDetector(BaseDetector):
    """Base class for ONNX-based NER detectors.
    
    Expects files:
        - {model_name}.onnx: The ONNX model
        - {model_name}.tokenizer.json: Standalone tokenizer (from export_tokenizers.py)
        - {model_name}.labels.json: Label mappings
    
    Falls back to HuggingFace tokenizer directory if .tokenizer.json not found.
    """

    name = "onnx"
    tier = Tier.ML
    label_map: Dict[str, str] = {}  # Override in subclass

    def __init__(self, model_dir: Optional[Path] = None, model_name: str = "model"):
        self.model_dir = model_dir
        self.model_name = model_name
        self._session = None
        self._tokenizer = None
        self._use_fast_tokenizer = False  # True if using tokenizers lib directly
        self._id2label: Dict[int, str] = {}
        self._loaded = False
        self._max_length = 512  # Max length for truncation only

    def is_available(self) -> bool:
        return self._loaded

    def _get_onnx_path(self) -> Optional[Path]:
        """Find ONNX model file. Prefers INT8 quantized version."""
        if not self.model_dir:
            return None
        
        # Prefer INT8 quantized version
        int8_path = self.model_dir / f"{self.model_name}_int8.onnx"
        if int8_path.exists():
            return int8_path
        
        # Fall back to original
        onnx_path = self.model_dir / f"{self.model_name}.onnx"
        if onnx_path.exists():
            return onnx_path
        
        return None

    def load(self) -> bool:
        """Load ONNX model and tokenizer.
        
        Returns:
            True if loaded successfully
            
        Performance Notes:
            - Uses optimized_model_filepath to cache graph optimizations
            - First load: ~2-3s (optimizes graph, saves cache)
            - Subsequent loads: ~0.5-1s (loads pre-optimized graph)
            - Thread config tuned for Intel CPUs (MKL backend)
        """
        onnx_path = self._get_onnx_path()
        if not onnx_path:
            logger.debug(f"{self.name}: ONNX model not found at {self.model_dir}")
            return False

        # Try standalone tokenizer first (fast, no transformers)
        tokenizer_json = self.model_dir / f"{self.model_name}.tokenizer.json"
        # Fallback to HuggingFace directory
        tokenizer_dir = self.model_dir / f"{self.model_name}_tokenizer"
        
        labels_path = self.model_dir / f"{self.model_name}.labels.json"

        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning(f"{self.name}: onnxruntime not installed")
            return False

        try:
            import os
            
            sess_options = ort.SessionOptions()
            
            # === Graph Optimization ===
            # Enable all optimizations (constant folding, operator fusion, etc.)
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            # Cache optimized graph to disk - HUGE win for subsequent loads
            # First load: optimizes graph (~2s), saves to .ort_optimized
            # Later loads: skips optimization, loads cached graph (~0.5s)
            optimized_path = str(onnx_path) + ".ort_optimized"
            sess_options.optimized_model_filepath = optimized_path
            
            # === Thread Configuration (Intel MKL backend) ===
            # intra_op: threads for parallelism WITHIN operators (e.g., matmul)
            # inter_op: threads for running DIFFERENT operators in parallel
            # For BERT on desktop: 4 intra + 2 inter balances speed vs responsiveness
            cpu_count = os.cpu_count() or 4
            sess_options.intra_op_num_threads = min(4, cpu_count)
            sess_options.inter_op_num_threads = min(2, max(1, cpu_count // 4))
            
            # === Memory Optimization ===
            # Memory pattern: reuses buffers between operators (less allocation overhead)
            sess_options.enable_mem_pattern = True
            # Memory arena: pre-allocates memory pool (faster allocation, slight memory overhead)
            sess_options.enable_cpu_mem_arena = True
            
            # === Logging ===
            # Reduce logging overhead in production (3 = Error only)
            sess_options.log_severity_level = 3
            
            # === Create Session ===
            self._session = ort.InferenceSession(
                str(onnx_path),
                sess_options,
                providers=['CPUExecutionProvider'],
            )
            
            # Try loading standalone tokenizer (preferred)
            if tokenizer_json.exists():
                self._load_fast_tokenizer(tokenizer_json)
            elif tokenizer_dir.exists():
                self._load_hf_tokenizer(tokenizer_dir)
            else:
                logger.warning(f"{self.name}: No tokenizer found")
                return False
            
            # Load label mappings
            if labels_path.exists():
                with open(labels_path) as f:
                    label_data = json.load(f)
                    self._id2label = {int(k): v for k, v in label_data.get('id2label', {}).items()}
            
            # Check if we used cached optimized model
            if Path(optimized_path).exists():
                logger.info(f"{self.name}: Loaded from cached optimized model")
            else:
                logger.info(f"{self.name}: ONNX model loaded and optimized (cached for next time)")
            
            self._loaded = True
            return True

        except Exception as e:
            logger.error(f"{self.name}: Failed to load ONNX model: {e}")
            return False

    def _load_fast_tokenizer(self, tokenizer_path: Path) -> None:
        """Load standalone tokenizer.json (no transformers dependency)."""
        from tokenizers import Tokenizer
        
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        
        # Configure truncation (for long texts) but NO padding
        # Dynamic length = much faster inference on short texts
        self._tokenizer.enable_truncation(max_length=self._max_length)
        self._tokenizer.no_padding()
        
        self._use_fast_tokenizer = True
        logger.info(f"{self.name}: Loaded fast tokenizer from {tokenizer_path}")

    def _load_hf_tokenizer(self, tokenizer_dir: Path) -> None:
        """Load HuggingFace tokenizer (fallback, requires transformers)."""
        try:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
            self._use_fast_tokenizer = False
            logger.info(f"{self.name}: Loaded HF tokenizer from {tokenizer_dir}")
        except ImportError:
            raise ImportError(
                f"No standalone tokenizer found at {tokenizer_dir.parent / (self.model_name + '.tokenizer.json')}. "
                "Either run export_tokenizers.py or install transformers."
            )

    def _tokenize(self, text: str) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """
        Tokenize text and return arrays ready for ONNX inference.
        
        Returns:
            (input_ids, attention_mask, offset_mapping)
        """
        if self._use_fast_tokenizer:
            # Fast tokenizer path (tokenizers library) - no padding, dynamic length
            encoded = self._tokenizer.encode(text)
            
            input_ids = np.array([encoded.ids], dtype=np.int64)
            attention_mask = np.array([encoded.attention_mask], dtype=np.int64)
            offset_mapping = encoded.offsets
            
            return input_ids, attention_mask, offset_mapping
        else:
            # HuggingFace tokenizer path (transformers) - no padding
            inputs = self._tokenizer(
                text,
                return_tensors="np",
                padding=False,  # No padding - dynamic length
                truncation=True,
                max_length=self._max_length,
                return_offsets_mapping=True,
            )
            
            offset_mapping = inputs.pop('offset_mapping')[0].tolist()
            offset_mapping = [(int(s), int(e)) for s, e in offset_mapping]
            
            return inputs['input_ids'], inputs['attention_mask'], offset_mapping

    def detect(self, text: str) -> List[Span]:
        """Run NER inference using ONNX runtime.
        
        Returns list of Spans with detected entities.
        """
        if not self._loaded or not self._session:
            return []

        try:
            # Tokenize
            input_ids, attention_mask, offset_mapping = self._tokenize(text)
            
            # Run inference
            outputs = self._session.run(
                None,
                {
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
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
        offset_mapping: List[Tuple[int, int]],
    ) -> List[Span]:
        """Convert token predictions to character-level spans.
        
        Handles BIO tagging and merges consecutive same-entity tokens.
        """
        spans = []
        current_entity = None
        current_start = None
        current_end = None
        current_confidence = 0.0
        
        for idx, (pred, conf) in enumerate(zip(predictions, confidences)):
            # Get offset for this token
            if idx >= len(offset_mapping):
                break
            start, end = offset_mapping[idx]
            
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
