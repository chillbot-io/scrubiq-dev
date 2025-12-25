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
from pathlib import Path
from typing import Optional, Union
import numpy as np

logger = logging.getLogger(__name__)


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
        
    @property
    def is_available(self) -> bool:
        """Check if RapidOCR models are present."""
        required_models = ["det.onnx", "rec.onnx", "cls.onnx"]
        return all((self.rapidocr_dir / m).exists() for m in required_models)
    
    @property
    def is_initialized(self) -> bool:
        """Check if OCR engine has been loaded."""
        return self._initialized
    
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
