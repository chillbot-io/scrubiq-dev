"""
Face Detection and Redaction for Chief Resident.

Provides multi-model face detection using ONNX models with ensemble approach
for high recall. All processing is local - no cloud APIs.

HIPAA Safe Harbor requirement: Full-face photographs and comparable images
must be de-identified (45 CFR § 164.514(b)(2)(i)(O)).

Models supported:
- YOLOv8n-face (~6MB) - Fast, good accuracy
- SCRFD (~30MB) - High accuracy, handles small faces
- UltraFace (~1MB) - Ultralight fallback

Architecture:
    Image → Preprocessing → Multi-Model Detection → NMS Fusion → Redaction → Output
    
Usage:
    detector = FaceDetector(models_dir)
    redactor = FaceRedactor(method="blur")
    
    faces = detector.detect(image)
    redacted = redactor.redact(image, faces)
"""

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# DATA TYPES
# =============================================================================

@dataclass
class FaceDetection:
    """A detected face region."""
    x: int
    y: int
    width: int
    height: int
    confidence: float
    detector: str
    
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
    def center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    def to_dict(self) -> dict:
        """Convert to dict for serialization (excludes actual coordinates for audit safety)."""
        return {
            "width": self.width,
            "height": self.height,
            "confidence": round(self.confidence, 3),
            "detector": self.detector,
        }


@dataclass
class FaceRedactionResult:
    """Result of face detection and redaction."""
    original_hash: str
    faces_detected: int
    detections: List[FaceDetection]
    processing_time_ms: float
    redaction_applied: bool
    redaction_method: Optional[str] = None
    
    def to_audit_dict(self) -> dict:
        """Convert to audit-safe dict (no coordinates that could locate faces)."""
        return {
            "original_hash": self.original_hash,
            "faces_detected": self.faces_detected,
            "processing_time_ms": round(self.processing_time_ms, 1),
            "redaction_applied": self.redaction_applied,
            "redaction_method": self.redaction_method,
            "detectors_used": list(set(d.detector for d in self.detections)),
        }


class RedactionMethod(Enum):
    """Face redaction methods."""
    BLUR = "blur"           # Gaussian blur - standard, recognizable as redacted
    PIXELATE = "pixelate"   # Pixelation - visible but anonymized
    FILL = "fill"           # Solid color fill - maximum privacy


# =============================================================================
# FACE DETECTOR
# =============================================================================

class FaceDetector:
    """
    Multi-model face detection ensemble.
    
    Uses multiple ONNX models in parallel for high recall - it's better to
    blur a non-face than miss a face in a healthcare context.
    
    Confidence threshold is intentionally low (0.4) because:
    1. We're doing an ensemble - multiple detectors catching different faces
    2. False positives (blurring non-face) is acceptable
    3. False negatives (missing face) is a HIPAA violation
    
    All processing is local - no cloud APIs, no PHI leaves the system.
    """
    
    # Detection thresholds
    DEFAULT_CONFIDENCE_THRESHOLD = 0.4  # Aggressive - rather blur non-face than miss
    NMS_IOU_THRESHOLD = 0.5             # Merge detections with >50% overlap
    BOX_EXPANSION = 0.15                # Expand boxes by 15% to catch full head
    
    # Model configurations
    YOLO_INPUT_SIZE = (640, 640)
    SCRFD_INPUT_SIZE = (640, 640)
    ULTRAFACE_INPUT_SIZE = (320, 240)
    
    def __init__(
        self, 
        models_dir: Path,
        confidence_threshold: float = None,
    ):
        """
        Initialize face detector.
        
        Args:
            models_dir: Path to models directory containing face_detection/ subfolder
            confidence_threshold: Override default threshold (0.4)
        """
        self.models_dir = models_dir
        self.face_models_dir = models_dir / "face_detection"
        self.confidence_threshold = confidence_threshold or self.DEFAULT_CONFIDENCE_THRESHOLD
        
        # Lazy-loaded ONNX sessions
        self._yolo_session = None
        self._scrfd_session = None
        self._ultraface_session = None
        self._initialized = False
        self._available_models: List[str] = []
        
        # Threading for async loading
        self._loading = False
        self._ready_event = threading.Event()
        self._load_error: Optional[Exception] = None
        self._lock = threading.Lock()
    
    @property
    def is_loading(self) -> bool:
        """Check if models are currently loading."""
        return self._loading and not self._initialized
    
    def start_loading(self) -> None:
        """
        Start loading models in background thread.
        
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
            self._load_models()
            # Also warm up to reduce first-call latency
            self.warm_up()
        except Exception as e:
            self._load_error = e
            logger.error(f"Background face detection loading failed: {e}")
        finally:
            self._ready_event.set()
    
    def await_ready(self, timeout: float = 60.0) -> bool:
        """
        Wait for models to be ready.
        
        Args:
            timeout: Maximum seconds to wait
            
        Returns:
            True if ready, False if timeout
            
        Raises:
            Exception if loading failed
        """
        if self._initialized:
            return True
        
        # Start loading if not already started
        if not self._loading:
            self.start_loading()
        
        ready = self._ready_event.wait(timeout=timeout)
        
        if self._load_error:
            raise self._load_error
        
        return ready
    
    @property
    def is_available(self) -> bool:
        """Check if at least one face detection model is present."""
        if not self.face_models_dir.exists():
            return False
        
        model_files = [
            "yolov8n-face.onnx",
            "scrfd_10g_bnkps.onnx",
            "ultraface_slim.onnx",
        ]
        
        return any((self.face_models_dir / m).exists() for m in model_files)
    
    @property
    def available_models(self) -> List[str]:
        """List of available model names."""
        if self._available_models:
            return self._available_models
            
        models = []
        if (self.face_models_dir / "yolov8n-face.onnx").exists():
            models.append("yolov8-face")
        if (self.face_models_dir / "scrfd_10g_bnkps.onnx").exists():
            models.append("scrfd")
        if (self.face_models_dir / "ultraface_slim.onnx").exists():
            models.append("ultraface")
        
        self._available_models = models
        return models
    
    def _load_models(self) -> None:
        """Load ONNX models on first use."""
        if self._initialized:
            return
            
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime not installed. Run: pip install onnxruntime"
            )
        
        providers = ['CPUExecutionProvider']
        
        # Try to load each model
        yolo_path = self.face_models_dir / "yolov8n-face.onnx"
        if yolo_path.exists():
            try:
                self._yolo_session = ort.InferenceSession(
                    str(yolo_path), 
                    providers=providers
                )
                logger.info(f"Loaded YOLOv8-face model from {yolo_path}")
            except Exception as e:
                logger.warning(f"Failed to load YOLOv8-face: {e}")
        
        scrfd_path = self.face_models_dir / "scrfd_10g_bnkps.onnx"
        if scrfd_path.exists():
            try:
                self._scrfd_session = ort.InferenceSession(
                    str(scrfd_path),
                    providers=providers
                )
                logger.info(f"Loaded SCRFD model from {scrfd_path}")
            except Exception as e:
                logger.warning(f"Failed to load SCRFD: {e}")
        
        ultraface_path = self.face_models_dir / "ultraface_slim.onnx"
        if ultraface_path.exists():
            try:
                self._ultraface_session = ort.InferenceSession(
                    str(ultraface_path),
                    providers=providers
                )
                logger.info(f"Loaded UltraFace model from {ultraface_path}")
            except Exception as e:
                logger.warning(f"Failed to load UltraFace: {e}")
        
        if not any([self._yolo_session, self._scrfd_session, self._ultraface_session]):
            raise RuntimeError(
                f"No face detection models found in {self.face_models_dir}. "
                "Expected: yolov8n-face.onnx, scrfd_10g_bnkps.onnx, or ultraface_slim.onnx"
            )
        
        self._initialized = True
    
    def warm_up(self) -> bool:
        """
        Pre-warm face detection models.
        
        Call after unlock to reduce first-use latency.
        
        Returns:
            True if warm-up successful
        """
        try:
            self._load_models()
            
            # Run inference on tiny image to fully initialize
            dummy = np.zeros((100, 100, 3), dtype=np.uint8)
            _ = self.detect(dummy)
            
            logger.info("Face detection warm-up complete")
            return True
            
        except Exception as e:
            logger.warning(f"Face detection warm-up failed: {e}")
            return False
    
    def detect(self, image: np.ndarray) -> List[FaceDetection]:
        """
        Detect faces using ensemble approach.
        
        Runs all available models and merges results with NMS.
        
        Args:
            image: numpy array (H, W, C) in RGB or BGR format
            
        Returns:
            List of FaceDetection objects, sorted by confidence descending
        """
        if not self._initialized:
            self._load_models()
        
        if image is None or image.size == 0:
            return []
        
        # Ensure image is in correct format
        if len(image.shape) == 2:
            # Grayscale - convert to RGB
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            # RGBA - drop alpha
            image = image[:, :, :3]
        
        all_detections = []
        
        # Run each detector in parallel (could use ThreadPoolExecutor for true parallelism)
        if self._yolo_session:
            try:
                detections = self._detect_yolo(image)
                all_detections.extend(detections)
            except Exception as e:
                logger.warning(f"YOLOv8-face detection failed: {e}")
        
        if self._scrfd_session:
            try:
                detections = self._detect_scrfd(image)
                all_detections.extend(detections)
            except Exception as e:
                logger.warning(f"SCRFD detection failed: {e}")
        
        if self._ultraface_session:
            try:
                detections = self._detect_ultraface(image)
                all_detections.extend(detections)
            except Exception as e:
                logger.warning(f"UltraFace detection failed: {e}")
        
        if not all_detections:
            return []
        
        # Merge overlapping detections with NMS
        merged = self._non_max_suppression(all_detections)
        
        # Expand boxes to catch full head (hair, ears, etc.)
        h, w = image.shape[:2]
        expanded = [self._expand_box(d, w, h) for d in merged]
        
        # Sort by confidence
        expanded.sort(key=lambda d: d.confidence, reverse=True)
        
        return expanded
    
    def _detect_yolo(self, image: np.ndarray) -> List[FaceDetection]:
        """
        Run YOLOv8-face detection.
        
        YOLOv8 output format: [batch, num_detections, 6]
        where 6 = [x_center, y_center, width, height, confidence, class]
        """
        import cv2
        
        h, w = image.shape[:2]
        
        # Preprocess: resize, normalize, transpose
        input_h, input_w = self.YOLO_INPUT_SIZE
        
        # Resize maintaining aspect ratio with padding
        scale = min(input_w / w, input_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        # Pad to target size
        pad_w = (input_w - new_w) // 2
        pad_h = (input_h - new_h) // 2
        
        padded = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        
        # Normalize and transpose: HWC -> CHW, [0,255] -> [0,1]
        blob = padded.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))  # HWC -> CHW
        blob = np.expand_dims(blob, axis=0)   # Add batch dimension
        
        # Get input name
        input_name = self._yolo_session.get_inputs()[0].name
        
        # Inference
        outputs = self._yolo_session.run(None, {input_name: blob})
        
        # Parse output - YOLOv8 format varies, handle common formats
        output = outputs[0]
        
        detections = []
        
        # Handle different output shapes
        if len(output.shape) == 3:
            # [batch, num_detections, 6] or [batch, 6, num_detections]
            if output.shape[2] == 6:
                # [batch, num_detections, 6]
                boxes = output[0]
            elif output.shape[1] == 6:
                # [batch, 6, num_detections] - transpose
                boxes = output[0].T
            else:
                # Try to extract - this handles [batch, 5+num_classes, num_detections]
                boxes = output[0].T
        elif len(output.shape) == 2:
            boxes = output
        else:
            logger.warning(f"Unexpected YOLOv8 output shape: {output.shape}")
            return []
        
        for box in boxes:
            if len(box) < 5:
                continue
                
            # Extract values based on format
            if len(box) >= 6:
                x_center, y_center, bw, bh, conf = box[:5]
            else:
                x_center, y_center, bw, bh, conf = box[:5]
            
            if conf < self.confidence_threshold:
                continue
            
            # Convert from center format to corner format
            x1 = x_center - bw / 2
            y1 = y_center - bh / 2
            
            # Scale back to original image coordinates
            x1 = (x1 - pad_w) / scale
            y1 = (y1 - pad_h) / scale
            bw = bw / scale
            bh = bh / scale
            
            # Clip to image bounds
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            bw = min(w - x1, int(bw))
            bh = min(h - y1, int(bh))
            
            if bw > 0 and bh > 0:
                detections.append(FaceDetection(
                    x=x1, y=y1, width=bw, height=bh,
                    confidence=float(conf),
                    detector="yolov8-face"
                ))
        
        return detections
    
    def _detect_scrfd(self, image: np.ndarray) -> List[FaceDetection]:
        """
        Run SCRFD detection.
        
        SCRFD outputs multiple feature maps that need to be decoded.
        This is a simplified version that works with the common SCRFD output format.
        """
        import cv2
        
        h, w = image.shape[:2]
        input_h, input_w = self.SCRFD_INPUT_SIZE
        
        # Preprocess
        scale = min(input_w / w, input_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        pad_w = (input_w - new_w) // 2
        pad_h = (input_h - new_h) // 2
        
        padded = np.zeros((input_h, input_w, 3), dtype=np.float32)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        
        # Normalize (SCRFD uses mean subtraction)
        mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
        std = np.array([128.0, 128.0, 128.0], dtype=np.float32)
        blob = (padded - mean) / std
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        
        # Get input name
        input_name = self._scrfd_session.get_inputs()[0].name
        
        # Inference
        outputs = self._scrfd_session.run(None, {input_name: blob})
        
        # SCRFD typically outputs scores and bboxes at multiple scales
        # This is a simplified decoder - real implementation needs scale-specific handling
        detections = []
        
        # Try to find score and bbox outputs
        scores = None
        bboxes = None
        
        for output in outputs:
            if output is None:
                continue
            # Heuristic: scores are usually smaller shape, bboxes have 4 in last dim
            if len(output.shape) >= 2:
                if output.shape[-1] == 4:
                    bboxes = output
                elif output.shape[-1] in (1, 2):
                    scores = output
        
        if scores is not None and bboxes is not None:
            # Flatten and pair up
            scores_flat = scores.flatten()
            bboxes_flat = bboxes.reshape(-1, 4)
            
            for i, (score, bbox) in enumerate(zip(scores_flat, bboxes_flat)):
                if score < self.confidence_threshold:
                    continue
                
                x1, y1, x2, y2 = bbox
                
                # Scale back
                x1 = (x1 - pad_w) / scale
                y1 = (y1 - pad_h) / scale
                x2 = (x2 - pad_w) / scale
                y2 = (y2 - pad_h) / scale
                
                # Clip
                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(w, int(x2))
                y2 = min(h, int(y2))
                
                bw, bh = x2 - x1, y2 - y1
                
                if bw > 5 and bh > 5:  # Minimum face size
                    detections.append(FaceDetection(
                        x=x1, y=y1, width=bw, height=bh,
                        confidence=float(score),
                        detector="scrfd"
                    ))
        
        return detections
    
    def _detect_ultraface(self, image: np.ndarray) -> List[FaceDetection]:
        """
        Run UltraFace detection.
        
        UltraFace is a lightweight model good for fallback.
        Output: [1, num_boxes, 2] for scores, [1, num_boxes, 4] for boxes
        """
        import cv2
        
        h, w = image.shape[:2]
        input_h, input_w = self.ULTRAFACE_INPUT_SIZE
        
        # Preprocess
        resized = cv2.resize(image, (input_w, input_h))
        blob = resized.astype(np.float32)
        blob = (blob - 127.0) / 128.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        
        # Get input name
        input_name = self._ultraface_session.get_inputs()[0].name
        
        # Inference
        outputs = self._ultraface_session.run(None, {input_name: blob})
        
        # UltraFace output: scores [1, N, 2], boxes [1, N, 4]
        if len(outputs) < 2:
            return []
        
        scores = outputs[0][0]  # [N, 2] - background, face
        boxes = outputs[1][0]   # [N, 4] - x1, y1, x2, y2 normalized
        
        detections = []
        
        for score, box in zip(scores, boxes):
            conf = score[1] if len(score) > 1 else score[0]
            
            if conf < self.confidence_threshold:
                continue
            
            # Denormalize
            x1 = int(box[0] * w)
            y1 = int(box[1] * h)
            x2 = int(box[2] * w)
            y2 = int(box[3] * h)
            
            # Clip
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            bw, bh = x2 - x1, y2 - y1
            
            if bw > 5 and bh > 5:
                detections.append(FaceDetection(
                    x=x1, y=y1, width=bw, height=bh,
                    confidence=float(conf),
                    detector="ultraface"
                ))
        
        return detections
    
    def _non_max_suppression(
        self,
        detections: List[FaceDetection],
    ) -> List[FaceDetection]:
        """
        Merge overlapping detections, keeping highest confidence.
        
        Uses IoU (Intersection over Union) to determine overlap.
        """
        if not detections:
            return []
        
        # Sort by confidence descending
        detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
        
        keep = []
        
        while detections:
            best = detections.pop(0)
            keep.append(best)
            
            # Remove detections that overlap too much with best
            remaining = []
            for det in detections:
                iou = self._calculate_iou(best, det)
                if iou < self.NMS_IOU_THRESHOLD:
                    remaining.append(det)
            
            detections = remaining
        
        return keep
    
    def _calculate_iou(self, a: FaceDetection, b: FaceDetection) -> float:
        """Calculate Intersection over Union for two detections."""
        # Calculate intersection
        x1 = max(a.x, b.x)
        y1 = max(a.y, b.y)
        x2 = min(a.x2, b.x2)
        y2 = min(a.y2, b.y2)
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Calculate union
        union = a.area + b.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _expand_box(
        self,
        detection: FaceDetection,
        image_width: int,
        image_height: int,
    ) -> FaceDetection:
        """
        Expand bounding box to catch full head.
        
        Expands by BOX_EXPANSION (15%) in each direction.
        """
        expand_x = int(detection.width * self.BOX_EXPANSION)
        expand_y = int(detection.height * self.BOX_EXPANSION)
        
        new_x = max(0, detection.x - expand_x)
        new_y = max(0, detection.y - expand_y)
        new_x2 = min(image_width, detection.x2 + expand_x)
        new_y2 = min(image_height, detection.y2 + expand_y)
        
        return FaceDetection(
            x=new_x,
            y=new_y,
            width=new_x2 - new_x,
            height=new_y2 - new_y,
            confidence=detection.confidence,
            detector=detection.detector,
        )


# =============================================================================
# FACE REDACTOR
# =============================================================================

class FaceRedactor:
    """
    Apply redaction to detected faces.
    
    Supports multiple redaction methods:
    - blur: Gaussian blur (σ=50) - standard, clearly indicates redaction
    - pixelate: Mosaic effect - visible but anonymized
    - fill: Solid black fill - maximum privacy
    """
    
    # Blur parameters
    BLUR_KERNEL_SIZE = 99   # Must be odd
    BLUR_SIGMA = 50         # High sigma for strong blur
    
    # Pixelation parameters
    PIXELATE_SIZE = 10      # Reduce to NxN then scale back up
    
    def __init__(self, method: Union[str, RedactionMethod] = RedactionMethod.BLUR):
        """
        Initialize face redactor.
        
        Args:
            method: Redaction method - "blur", "pixelate", or "fill"
        """
        if isinstance(method, str):
            method = RedactionMethod(method.lower())
        self.method = method
    
    def redact(
        self,
        image: np.ndarray,
        detections: List[FaceDetection],
    ) -> np.ndarray:
        """
        Apply redaction to all detected faces.
        
        Args:
            image: numpy array (H, W, C)
            detections: List of FaceDetection objects
            
        Returns:
            New image with faces redacted (original is not modified)
        """
        if not detections:
            return image
        
        # Work on a copy
        result = image.copy()
        
        for det in detections:
            # Extract region of interest
            roi = result[det.y:det.y2, det.x:det.x2]
            
            if roi.size == 0:
                continue
            
            # Apply redaction
            if self.method == RedactionMethod.BLUR:
                redacted_roi = self._apply_blur(roi)
            elif self.method == RedactionMethod.PIXELATE:
                redacted_roi = self._apply_pixelate(roi)
            elif self.method == RedactionMethod.FILL:
                redacted_roi = self._apply_fill(roi)
            else:
                redacted_roi = self._apply_blur(roi)  # Default
            
            # Put back
            result[det.y:det.y2, det.x:det.x2] = redacted_roi
        
        return result
    
    def _apply_blur(self, roi: np.ndarray) -> np.ndarray:
        """Apply heavy Gaussian blur."""
        import cv2
        
        # Ensure kernel size is appropriate for ROI size
        h, w = roi.shape[:2]
        kernel_size = min(self.BLUR_KERNEL_SIZE, h // 2 * 2 + 1, w // 2 * 2 + 1)
        kernel_size = max(3, kernel_size)  # Minimum 3
        
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        return cv2.GaussianBlur(roi, (kernel_size, kernel_size), self.BLUR_SIGMA)
    
    def _apply_pixelate(self, roi: np.ndarray) -> np.ndarray:
        """Apply pixelation/mosaic effect."""
        import cv2
        
        h, w = roi.shape[:2]
        
        # Calculate block size based on ROI size
        block_size = max(1, min(self.PIXELATE_SIZE, h // 4, w // 4))
        
        # Downscale then upscale
        small = cv2.resize(
            roi, 
            (max(1, w // block_size), max(1, h // block_size)),
            interpolation=cv2.INTER_LINEAR
        )
        
        return cv2.resize(
            small,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )
    
    def _apply_fill(self, roi: np.ndarray) -> np.ndarray:
        """Fill with solid black."""
        return np.zeros_like(roi)


# =============================================================================
# HIGH-LEVEL API
# =============================================================================

class FaceProtector:
    """
    High-level API combining detection and redaction.
    
    Usage:
        protector = FaceProtector(models_dir)
        result, redacted_image = protector.process(image)
    """
    
    def __init__(
        self,
        models_dir: Path,
        method: Union[str, RedactionMethod] = RedactionMethod.BLUR,
        confidence_threshold: float = None,
    ):
        """
        Initialize face protector.
        
        Args:
            models_dir: Path to models directory
            method: Redaction method
            confidence_threshold: Override default detection threshold
        """
        self.detector = FaceDetector(
            models_dir=models_dir,
            confidence_threshold=confidence_threshold,
        )
        self.redactor = FaceRedactor(method=method)
        self.method = method if isinstance(method, RedactionMethod) else RedactionMethod(method)
    
    @property
    def is_available(self) -> bool:
        """Check if face detection models are available."""
        return self.detector.is_available
    
    @property
    def is_initialized(self) -> bool:
        """Check if models are loaded."""
        return self.detector._initialized
    
    @property
    def is_loading(self) -> bool:
        """Check if models are currently loading."""
        return self.detector.is_loading
    
    def start_loading(self) -> None:
        """Start loading models in background thread."""
        self.detector.start_loading()
    
    def await_ready(self, timeout: float = 60.0) -> bool:
        """Wait for models to be ready."""
        return self.detector.await_ready(timeout=timeout)
    
    def warm_up(self) -> bool:
        """Pre-warm models."""
        return self.detector.warm_up()
    
    def process(
        self,
        image: np.ndarray,
    ) -> Tuple[FaceRedactionResult, np.ndarray]:
        """
        Detect and redact faces in image.
        
        Args:
            image: numpy array (H, W, C) in RGB or BGR
            
        Returns:
            Tuple of (FaceRedactionResult, redacted_image)
        """
        start_time = time.perf_counter()
        
        # Hash original (for audit trail)
        original_hash = hashlib.sha256(image.tobytes()[:10000]).hexdigest()[:16]
        
        # Detect faces
        detections = self.detector.detect(image)
        
        # Redact
        if detections:
            redacted_image = self.redactor.redact(image, detections)
            redaction_applied = True
        else:
            redacted_image = image
            redaction_applied = False
        
        processing_time = (time.perf_counter() - start_time) * 1000
        
        result = FaceRedactionResult(
            original_hash=original_hash,
            faces_detected=len(detections),
            detections=detections,
            processing_time_ms=processing_time,
            redaction_applied=redaction_applied,
            redaction_method=self.method.value if redaction_applied else None,
        )
        
        logger.info(
            f"Face protection complete: {len(detections)} faces detected, "
            f"redaction={'applied' if redaction_applied else 'not needed'}, "
            f"{processing_time:.1f}ms"
        )
        
        return result, redacted_image
    
    def detect_only(self, image: np.ndarray) -> List[FaceDetection]:
        """
        Detect faces without redacting.
        
        Useful for preview/review workflows.
        """
        return self.detector.detect(image)
