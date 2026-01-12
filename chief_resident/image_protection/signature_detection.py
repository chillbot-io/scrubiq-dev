"""
Signature Detection for Chief Resident.

Uses YOLOX-nano object detection to find signatures in documents.
These regions are redacted (black box) without OCR since signatures
contain PII but aren't machine-readable text.

HIPAA Safe Harbor: Handwritten signatures are biometric identifiers that
must be de-identified (45 CFR § 164.514(b)(2)(i)).

Model:
- yolox_signature.onnx (~4MB) - YOLOX-nano trained on Tobacco-800 signatures
  Architecture: YOLOX-nano (depth=0.33, width=0.25)
  License: Apache 2.0

Architecture:
    Image → Letterbox Preprocessing → YOLOX Detection → NMS → Redaction Regions

YOLOX Output Format:
    Shape: [batch, num_boxes, 6] for single-class
    Each box: [x_center, y_center, width, height, objectness, class_score]
    Confidence = objectness × class_score
"""

import hashlib
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..constants import MODEL_LOAD_TIMEOUT
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SignatureDetection:
    """A detected signature or handwriting region."""
    x: int
    y: int
    width: int
    height: int
    confidence: float
    class_name: str  # 'signature'
    
    @property
    def x2(self) -> int:
        return self.x + self.width
    
    @property
    def y2(self) -> int:
        return self.y + self.height
    
    @property
    def area(self) -> int:
        return self.width * self.height
    
    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) format."""
        return (self.x, self.y, self.x2, self.y2)
    
    def to_dict(self) -> dict:
        """Convert to dict for serialization."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "confidence": round(self.confidence, 3),
            "class": self.class_name,
        }


@dataclass
class SignatureRedactionResult:
    """Result of signature detection and redaction."""
    original_hash: str
    signatures_detected: int
    detections: List[SignatureDetection]
    processing_time_ms: float
    redaction_applied: bool
    
    def to_audit_dict(self) -> dict:
        """Convert to audit-safe dict."""
        return {
            "original_hash": self.original_hash,
            "signatures_detected": self.signatures_detected,
            "processing_time_ms": round(self.processing_time_ms, 1),
            "redaction_applied": self.redaction_applied,
        }


class SignatureDetector:
    """
    YOLOX-nano signature detection.
    
    Detects handwritten signatures in document images. Signatures are
    biometric identifiers under HIPAA and must be redacted.
    
    Confidence threshold is moderate (0.5) because:
    1. False positives (redacting non-signature) is acceptable
    2. False negatives (missing signature) is a HIPAA violation
    3. Model is specifically trained for signatures on Tobacco-800
    """
    
    # Model filename - must match actual file in models directory
    MODEL_FILENAME = "yolox_signature.onnx"
    
    # Detection parameters
    # Note: Must match the size used during ONNX export
    INPUT_SIZE = (416, 416)
    DEFAULT_CONFIDENCE_THRESHOLD = 0.5
    NMS_IOU_THRESHOLD = 0.45
    BOX_EXPANSION = 0.1  # Expand boxes by 10% for safety margin
    
    # Single class for this model
    CLASS_NAMES = ['signature']
    
    def __init__(
        self,
        models_dir: Path,
        confidence_threshold: float = None,
    ):
        """
        Initialize signature detector.
        
        Args:
            models_dir: Path to models directory
            confidence_threshold: Override default threshold (0.5)
        """
        self.models_dir = Path(models_dir)
        self.confidence_threshold = confidence_threshold or self.DEFAULT_CONFIDENCE_THRESHOLD
        
        # Model lives in models_dir directly (not subfolder)
        self.model_path = self.models_dir / self.MODEL_FILENAME
        
        # Lazy-loaded ONNX session
        self._session = None
        self._initialized = False
        
        # Threading for async loading
        self._loading = False
        self._ready_event = threading.Event()
        self._load_error: Optional[Exception] = None
        self._lock = threading.Lock()
    
    @property
    def is_available(self) -> bool:
        """Check if model file exists."""
        return self.model_path.exists()
    
    @property
    def is_initialized(self) -> bool:
        """Check if model is loaded and ready."""
        return self._initialized
    
    @property
    def is_loading(self) -> bool:
        """Check if models are currently loading."""
        return self._loading and not self._initialized
    
    def start_loading(self) -> None:
        """
        Start loading model in background thread.
        
        Non-blocking. Use await_ready() to wait for completion.
        """
        with self._lock:
            if self._initialized or self._loading:
                return
            self._loading = True
        
        thread = threading.Thread(target=self._background_load, daemon=True)
        thread.start()
    
    def _background_load(self) -> None:
        """Background thread for model loading."""
        try:
            self._load_model()
            self.warm_up()
        except Exception as e:
            self._load_error = e
            logger.error(f"Background signature detection loading failed: {e}")
        finally:
            self._ready_event.set()
    
    def await_ready(self, timeout: float = MODEL_LOAD_TIMEOUT) -> bool:
        """
        Wait for model to be ready.
        
        Args:
            timeout: Maximum seconds to wait
            
        Returns:
            True if ready, False if timeout
        """
        if self._initialized:
            return True
        
        if not self._loading:
            self.start_loading()
        
        ready = self._ready_event.wait(timeout=timeout)
        
        if self._load_error:
            raise self._load_error
        
        return ready
    
    def _load_model(self) -> None:
        """Load ONNX model."""
        if not self.is_available:
            raise FileNotFoundError(
                f"Signature detection model not found at {self.model_path}. "
                "Train using lambda_signature_training.sh or download yolox_signature.onnx"
            )
        
        import onnxruntime as ort
        
        # Prefer GPU if available
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        available = ort.get_available_providers()
        providers = [p for p in providers if p in available]
        
        logger.info(f"Loading YOLOX signature detector from {self.model_path}")
        
        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=providers
        )
        
        self._initialized = True
        logger.info(f"Signature detector loaded with providers: {providers}")
    
    def warm_up(self) -> None:
        """Warm up model with dummy inference."""
        if not self._initialized:
            return
        
        h, w = self.INPUT_SIZE
        dummy = np.zeros((1, 3, h, w), dtype=np.float32)
        input_name = self._session.get_inputs()[0].name
        
        try:
            self._session.run(None, {input_name: dummy})
            logger.debug("Signature detector warmed up")
        except Exception as e:
            logger.warning(f"Signature detector warm-up failed: {e}")
    
    def _ensure_initialized(self) -> None:
        """Ensure model is loaded before detection."""
        if self._initialized:
            return
        
        with self._lock:
            if self._initialized:
                return
            self._load_model()
    
    def detect(
        self,
        image: np.ndarray,
        conf_threshold: float = None,
    ) -> List[SignatureDetection]:
        """
        Detect signatures in image.
        
        Args:
            image: RGB image as numpy array (H, W, C)
            conf_threshold: Override default confidence threshold
            
        Returns:
            List of SignatureDetection objects
        """
        self._ensure_initialized()
        
        conf_threshold = conf_threshold or self.confidence_threshold
        
        # Handle different image formats
        if len(image.shape) == 2:
            # Grayscale - convert to RGB
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            # RGBA - drop alpha
            image = image[:, :, :3]
        
        orig_h, orig_w = image.shape[:2]
        
        # Preprocess
        input_tensor, scale, pad_w, pad_h = self._preprocess(image)
        
        # Inference
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: input_tensor})
        
        # Post-process
        detections = self._postprocess(
            outputs[0],
            orig_w, orig_h,
            scale, pad_w, pad_h,
            conf_threshold
        )
        
        # Expand boxes slightly for safety
        detections = [self._expand_box(d, orig_w, orig_h) for d in detections]
        
        return detections
    
    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        """
        Preprocess image for YOLOX (letterbox with padding).
        
        Returns:
            (input_tensor, scale, pad_w, pad_h)
        """
        import cv2
        
        h, w = image.shape[:2]
        input_h, input_w = self.INPUT_SIZE
        
        # Calculate scale maintaining aspect ratio
        scale = min(input_w / w, input_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h))
        
        # Pad to target size (center padding)
        pad_w = (input_w - new_w) // 2
        pad_h = (input_h - new_h) // 2
        
        padded = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        
        # Normalize and transpose: HWC -> NCHW, [0,255] -> [0,1]
        blob = padded.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        
        return blob, scale, pad_w, pad_h
    
    def _postprocess(
        self,
        output: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_w: int,
        pad_h: int,
        conf_threshold: float,
    ) -> List[SignatureDetection]:
        """
        Post-process YOLOX output.
        
        YOLOX output format: [batch, num_boxes, 5+num_classes]
        For single-class signature detection: [1, 8400, 6]
        Each box: [x_center, y_center, width, height, objectness, class_score]
        
        Final confidence = objectness * class_score
        """
        detections = []
        
        # Handle output shape
        # YOLOX outputs: [batch, num_boxes, 6] for single class
        if len(output.shape) == 3:
            # Standard YOLOX format: [batch, num_boxes, 5+num_classes]
            if output.shape[2] >= 5:
                boxes = output[0]  # [num_boxes, 6]
            elif output.shape[1] >= 5:
                # Transposed format: [batch, 5+num_classes, num_boxes]
                boxes = output[0].T  # -> [num_boxes, 6]
            else:
                logger.warning(f"Unexpected output shape: {output.shape}")
                return []
        elif len(output.shape) == 2:
            boxes = output
        else:
            logger.warning(f"Unexpected output dimensions: {output.shape}")
            return []
        
        logger.debug(f"Processing {len(boxes)} candidate boxes, shape per box: {boxes.shape[-1] if len(boxes) > 0 else 0}")
        
        for box in boxes:
            if len(box) < 5:
                continue
            
            x_center, y_center, bw, bh = box[:4]
            
            # YOLOX confidence = objectness * class_score
            # box[4] = objectness, box[5:] = class scores
            objectness = box[4]
            if len(box) > 5:
                # Multi-class: objectness * max class score
                class_score = np.max(box[5:])
                conf = objectness * class_score
            else:
                # Single combined confidence (some export formats)
                conf = objectness
            
            if conf < conf_threshold:
                continue
            
            # Convert from center format to corner format
            x1 = x_center - bw / 2
            y1 = y_center - bh / 2
            
            # Remove padding and scale back to original
            x1 = (x1 - pad_w) / scale
            y1 = (y1 - pad_h) / scale
            bw = bw / scale
            bh = bh / scale
            
            # Clip to image bounds
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            bw = min(orig_w - x1, int(bw))
            bh = min(orig_h - y1, int(bh))
            
            if bw > 0 and bh > 0:
                detections.append(SignatureDetection(
                    x=x1, y=y1, width=bw, height=bh,
                    confidence=float(conf),
                    class_name="signature"
                ))
        
        logger.debug(f"Found {len(detections)} detections above threshold {conf_threshold}")
        
        # Apply NMS
        detections = self._nms(detections)
        
        logger.debug(f"After NMS: {len(detections)} detections")
        
        return detections
    
    def _nms(self, detections: List[SignatureDetection]) -> List[SignatureDetection]:
        """Non-maximum suppression."""
        if not detections:
            return []
        
        # Sort by confidence descending
        detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
        
        keep = []
        while detections:
            best = detections.pop(0)
            keep.append(best)
            
            # Filter remaining by IOU
            detections = [
                d for d in detections
                if self._iou(best.bbox, d.bbox) < self.NMS_IOU_THRESHOLD
            ]
        
        return keep
    
    def _expand_box(
        self,
        detection: SignatureDetection,
        img_w: int,
        img_h: int
    ) -> SignatureDetection:
        """Expand detection box by configured percentage."""
        expand_w = int(detection.width * self.BOX_EXPANSION / 2)
        expand_h = int(detection.height * self.BOX_EXPANSION / 2)
        
        new_x = max(0, detection.x - expand_w)
        new_y = max(0, detection.y - expand_h)
        new_w = min(img_w - new_x, detection.width + 2 * expand_w)
        new_h = min(img_h - new_y, detection.height + 2 * expand_h)
        
        return SignatureDetection(
            x=new_x, y=new_y, width=new_w, height=new_h,
            confidence=detection.confidence,
            class_name=detection.class_name
        )
    
    @staticmethod
    def _iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        """Calculate intersection over union."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


class SignatureRedactor:
    """
    Redact detected signatures from images.
    
    Uses solid black fill (not blur) because signatures should be
    completely removed, not just obscured.
    """
    
    def __init__(self):
        pass
    
    def redact(
        self,
        image: np.ndarray,
        detections: List[SignatureDetection],
    ) -> np.ndarray:
        """
        Redact signatures from image with black boxes.
        
        Args:
            image: RGB image as numpy array
            detections: List of signature detections
            
        Returns:
            Image with signatures redacted
        """
        if not detections:
            return image
        
        result = image.copy()
        
        for det in detections:
            # Black fill
            result[det.y:det.y2, det.x:det.x2] = 0
        
        return result


class SignatureProtector:
    """
    Combined signature detection and redaction.
    
    Convenience class that wraps SignatureDetector and SignatureRedactor.
    """
    
    def __init__(
        self,
        models_dir: Path,
        confidence_threshold: float = None,
    ):
        self.detector = SignatureDetector(
            models_dir=models_dir,
            confidence_threshold=confidence_threshold,
        )
        self.redactor = SignatureRedactor()
    
    @property
    def is_available(self) -> bool:
        return self.detector.is_available
    
    @property
    def is_initialized(self) -> bool:
        return self.detector.is_initialized
    
    @property
    def is_loading(self) -> bool:
        return self.detector.is_loading
    
    def start_loading(self) -> None:
        self.detector.start_loading()
    
    def await_ready(self, timeout: float = MODEL_LOAD_TIMEOUT) -> bool:
        return self.detector.await_ready(timeout)
    
    def process(
        self,
        image: np.ndarray,
    ) -> Tuple[SignatureRedactionResult, np.ndarray]:
        """
        Detect and redact signatures from image.
        
        Args:
            image: RGB image as numpy array
            
        Returns:
            (SignatureRedactionResult, redacted_image)
        """
        start_time = time.perf_counter()
        
        # Hash original for audit
        original_hash = hashlib.sha256(image.tobytes()).hexdigest()[:16]
        
        # Detect
        detections = self.detector.detect(image)
        
        # Redact
        if detections:
            redacted = self.redactor.redact(image, detections)
            redaction_applied = True
        else:
            redacted = image
            redaction_applied = False
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        result = SignatureRedactionResult(
            original_hash=original_hash,
            signatures_detected=len(detections),
            detections=detections,
            processing_time_ms=elapsed_ms,
            redaction_applied=redaction_applied,
        )
        
        return result, redacted
