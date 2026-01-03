"""
OCR engine using RapidOCR with local ONNX models.

RapidOCR is PaddleOCR's models pre-converted to ONNX, running on onnxruntime.
This aligns with Chief Resident's all-ONNX inference stack.

Models required in models_dir/rapidocr/:
- det.onnx (~4.5 MB) - Text region detection
- rec.onnx (~11 MB) - Text recognition  
- cls.onnx (~1.5 MB) - Orientation classification
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRBlock:
    """
    A single text block from OCR with coordinates.
    
    Represents one detected text region with its bounding box,
    enabling mapping of PHI spans back to image coordinates for redaction.
    """
    text: str
    bbox: List[List[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] quadrilateral
    confidence: float
    
    @property
    def bounding_rect(self) -> Tuple[int, int, int, int]:
        """
        Convert quadrilateral to axis-aligned rectangle.
        
        Returns:
            (x1, y1, x2, y2) where (x1,y1) is top-left and (x2,y2) is bottom-right
        """
        xs = [p[0] for p in self.bbox]
        ys = [p[1] for p in self.bbox]
        return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


@dataclass
class OCRResult:
    """
    Complete OCR result with text-to-coordinate mapping.
    
    Contains the full extracted text, individual blocks with coordinates,
    and an offset map that links character positions in full_text back to
    their source blocks. This enables mapping PHI spans to image regions.
    
    Offset map format: List of (start_char, end_char, block_index) tuples.
    
    Example:
        Block 0: "SAMPLE"        chars 0-5
        Block 1: "ANDREW JASON"  chars 7-18   (char 6 is newline)
        Block 2: "01/07/1973"    chars 20-29  (char 19 is newline)
        
        offset_map = [(0, 6, 0), (7, 19, 1), (20, 30, 2)]
        
        When PHI detection finds "01/07/1973" at chars 20-30, we look up 
        offset_map and find it maps to block_idx=2, which has bounding box.
    """
    full_text: str
    blocks: List[OCRBlock]
    offset_map: List[Tuple[int, int, int]]  # (start_char, end_char, block_index)
    confidence: float
    
    def get_blocks_for_span(self, start: int, end: int) -> List[OCRBlock]:
        """
        Find all OCR blocks that overlap with a character span.
        
        Used to map a PHI detection span back to image regions for redaction.
        
        Args:
            start: Start character position in full_text
            end: End character position in full_text
            
        Returns:
            List of OCRBlocks whose text overlaps the given span
        """
        overlapping = []
        for (block_start, block_end, block_idx) in self.offset_map:
            # Check if span overlaps this block's character range
            if start < block_end and end > block_start:
                overlapping.append(self.blocks[block_idx])
        return overlapping


class OCREngine:
    """
    RapidOCR wrapper using local ONNX models.
    
    Provides lazy loading and pre-warming capability for background
    initialization after vault unlock.
    
    Usage:
        engine = OCREngine(models_dir)
        text = engine.extract_text(image)  # PIL Image or path
        
    Pre-warming (call after unlock):
        engine.warm_up()
        
    Lazy loading (for non-blocking startup):
        engine.start_loading()  # Starts background thread
        engine.await_ready(timeout=30)  # Blocks until ready
    """
    
    def __init__(self, models_dir: Path):
        """
        Initialize OCR engine.
        
        Args:
            models_dir: Path to models directory containing rapidocr/ subfolder
        """
        self.models_dir = models_dir
        self.rapidocr_dir = models_dir / "rapidocr"
        self._ocr = None  # Lazy load
        self._initialized = False
        self._loading = False
        self._ready_event = threading.Event()
        self._load_error: Optional[Exception] = None
        self._lock = threading.Lock()
        
    @property
    def is_available(self) -> bool:
        """Check if RapidOCR models are present."""
        required_models = ["det.onnx", "rec.onnx", "cls.onnx"]
        return all((self.rapidocr_dir / m).exists() for m in required_models)
    
    @property
    def is_initialized(self) -> bool:
        """Check if OCR engine has been loaded."""
        return self._initialized
    
    @property
    def is_loading(self) -> bool:
        """Check if OCR engine is currently loading."""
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
            self._ensure_initialized()
            # Also warm up to reduce first-call latency
            self.warm_up()
        except Exception as e:
            self._load_error = e
            logger.error(f"Background OCR loading failed: {e}")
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
    
    def _ensure_initialized(self) -> None:
        """Lazy-load RapidOCR on first use."""
        if self._ocr is not None:
            return
            
        if not self.is_available:
            missing = [m for m in ["det.onnx", "rec.onnx", "cls.onnx"] 
                      if not (self.rapidocr_dir / m).exists()]
            raise FileNotFoundError(
                f"RapidOCR models not found in {self.rapidocr_dir}. "
                f"Missing: {missing}"
            )
        
        try:
            from rapidocr_onnxruntime import RapidOCR
            
            logger.info(f"Loading RapidOCR models from {self.rapidocr_dir}")
            
            self._ocr = RapidOCR(
                det_model_path=str(self.rapidocr_dir / "det.onnx"),
                rec_model_path=str(self.rapidocr_dir / "rec.onnx"),
                cls_model_path=str(self.rapidocr_dir / "cls.onnx"),
            )
            self._initialized = True
            logger.info("RapidOCR initialized successfully")
            
        except ImportError:
            raise ImportError(
                "rapidocr-onnxruntime not installed. "
                "Run: pip install rapidocr-onnxruntime"
            )
        except Exception as e:
            logger.error(f"Failed to initialize RapidOCR: {e}")
            raise
    
    def warm_up(self) -> bool:
        """
        Pre-warm OCR engine by loading models and running inference on dummy image.
        
        Call this in background after vault unlock to reduce first-call latency.
        First real OCR call typically takes 2-3s without warm-up.
        
        Returns:
            True if warm-up successful, False otherwise
        """
        try:
            self._ensure_initialized()
            
            # Run inference on tiny image to fully load models
            dummy = np.zeros((10, 10, 3), dtype=np.uint8)
            _ = self._ocr(dummy)
            
            logger.info("RapidOCR warm-up complete")
            return True
            
        except Exception as e:
            logger.warning(f"RapidOCR warm-up failed: {e}")
            return False
    
    def extract_text(
        self, 
        image: Union[str, Path, "np.ndarray", "Image.Image"],
    ) -> str:
        """
        Extract text from image.
        
        Args:
            image: Can be:
                - Path to image file (str or Path)
                - numpy array (H, W, C) in RGB or BGR
                - PIL Image
                
        Returns:
            Extracted text with lines joined by newlines.
            Empty string if no text detected.
            
        Raises:
            FileNotFoundError: If models not available
            ImportError: If rapidocr-onnxruntime not installed
        """
        self._ensure_initialized()
        
        # Convert Path to string for RapidOCR
        if isinstance(image, Path):
            image = str(image)
        
        # Run OCR
        result, _ = self._ocr(image)
        
        if not result:
            return ""
        
        # Result format: [(bbox, text, confidence), ...]
        # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] (quadrilateral)
        # Sort by y-coordinate (top of bounding box) for reading order
        # Then by x-coordinate for same line
        
        def sort_key(item):
            bbox = item[0]
            # Use top-left corner: bbox[0] = [x1, y1]
            y_top = min(bbox[0][1], bbox[1][1], bbox[2][1], bbox[3][1])
            x_left = min(bbox[0][0], bbox[1][0], bbox[2][0], bbox[3][0])
            # Group into approximate lines (within 20px = same line)
            line_group = int(y_top / 20)
            return (line_group, x_left)
        
        result.sort(key=sort_key)
        
        # Extract text, joining with newlines
        lines = [item[1] for item in result]
        return "\n".join(lines)
    
    def extract_text_with_confidence(
        self,
        image: Union[str, Path, "np.ndarray", "Image.Image"],
    ) -> tuple[str, float]:
        """
        Extract text with average confidence score.
        
        Returns:
            Tuple of (text, average_confidence).
            Confidence is 0.0 if no text detected.
        """
        self._ensure_initialized()
        
        if isinstance(image, Path):
            image = str(image)
        
        result, _ = self._ocr(image)
        
        if not result:
            return "", 0.0
        
        # Sort for reading order
        def sort_key(item):
            bbox = item[0]
            y_top = min(bbox[0][1], bbox[1][1], bbox[2][1], bbox[3][1])
            x_left = min(bbox[0][0], bbox[1][0], bbox[2][0], bbox[3][0])
            line_group = int(y_top / 20)
            return (line_group, x_left)
        
        result.sort(key=sort_key)
        
        lines = [item[1] for item in result]
        confidences = [item[2] for item in result]
        
        text = "\n".join(lines)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return text, avg_confidence
    
    def extract_with_coordinates(
        self,
        image: Union[str, Path, "np.ndarray", "Image.Image"],
    ) -> OCRResult:
        """
        Extract text with bounding box coordinates.
        
        Returns OCRResult with full_text, blocks, and offset_map for
        mapping PHI spans back to image coordinates for visual redaction.
        
        Args:
            image: Can be:
                - Path to image file (str or Path)
                - numpy array (H, W, C) in RGB or BGR
                - PIL Image
                
        Returns:
            OCRResult with full text, blocks with coordinates, and offset map.
            
        Raises:
            FileNotFoundError: If models not available
            ImportError: If rapidocr-onnxruntime not installed
        """
        self._ensure_initialized()
        
        if isinstance(image, Path):
            image = str(image)
        
        result, _ = self._ocr(image)
        
        if not result:
            return OCRResult(
                full_text="",
                blocks=[],
                offset_map=[],
                confidence=0.0,
            )
        
        # Sort by reading order (top-to-bottom, left-to-right)
        def sort_key(item):
            bbox = item[0]
            y_top = min(p[1] for p in bbox)
            x_left = min(p[0] for p in bbox)
            # Group into approximate lines (within 20px = same line)
            line_group = int(y_top / 20)
            return (line_group, x_left)
        
        result.sort(key=sort_key)
        
        # Build blocks and offset map
        blocks = []
        offset_map = []
        text_parts = []
        current_offset = 0
        confidences = []
        
        for i, (bbox, text, conf) in enumerate(result):
            blocks.append(OCRBlock(
                text=text,
                bbox=bbox,
                confidence=conf,
            ))
            
            start = current_offset
            end = current_offset + len(text)
            offset_map.append((start, end, i))
            
            text_parts.append(text)
            current_offset = end + 1  # +1 for newline separator
            confidences.append(conf)
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return OCRResult(
            full_text="\n".join(text_parts),
            blocks=blocks,
            offset_map=offset_map,
            confidence=avg_confidence,
        )
    
    def extract_with_layout(
        self,
        image: Union[str, Path, "np.ndarray", "Image.Image"],
        apply_layout_processing: bool = False,  # Disabled by default until tuned
    ) -> OCRResult:
        """
        Extract text with bounding boxes and optional layout processing.
        
        For structured documents (driver's licenses, insurance cards),
        layout processing groups label:value pairs and cleans field codes.
        
        Args:
            image: Image to process
            apply_layout_processing: Whether to apply layout-aware cleanup
            
        Returns:
            OCRResult with cleaned text and bounding boxes
        """
        # Get raw OCR result
        result = self.extract_with_coordinates(image)
        
        if not apply_layout_processing or not result.blocks:
            return result
        
        # Apply layout processing
        try:
            from .layout import process_structured_document
            return process_structured_document(result)
        except Exception as e:
            logger.warning(f"Layout processing failed, using raw OCR: {e}")
            return result
