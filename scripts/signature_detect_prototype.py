#!/usr/bin/env python3
"""
Signature Detection Prototype using RapidOCR.

Strategy:
1. Use RapidOCR text detection to find all ink/handwriting regions
2. Run recognition on each region
3. Classify regions:
   - Low confidence + gibberish/short text → SIGNATURE
   - Readable text with decent confidence → TEXT/HANDWRITING

This is Apache 2.0 compliant (RapidOCR is Apache 2.0).
"""

import cv2
import numpy as np
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional


@dataclass
class DetectedRegion:
    """A detected ink region."""
    bbox: List[List[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    text: str
    confidence: float
    classification: str  # 'signature' or 'text'
    reason: str  # Why it was classified this way

    @property
    def x(self) -> int:
        return int(min(p[0] for p in self.bbox))

    @property
    def y(self) -> int:
        return int(min(p[1] for p in self.bbox))

    @property
    def width(self) -> int:
        return int(max(p[0] for p in self.bbox) - self.x)

    @property
    def height(self) -> int:
        return int(max(p[1] for p in self.bbox) - self.y)


class SignatureDetectorOCR:
    """
    Signature detector using RapidOCR's text detection.

    Signatures are identified as regions where:
    - Text detection finds ink/strokes
    - But recognition fails or returns gibberish
    """

    # Thresholds for classification
    MIN_CONFIDENCE_FOR_TEXT = 0.5  # Below this, might be signature
    MIN_TEXT_LENGTH = 2  # Single chars are suspicious
    MAX_GIBBERISH_RATIO = 0.5  # More than 50% non-alphanumeric = gibberish

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.rapidocr_dir = self.models_dir / "rapidocr"
        self._ocr = None

    def _ensure_initialized(self):
        if self._ocr is not None:
            return

        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR(
            det_model_path=str(self.rapidocr_dir / "det.onnx"),
            rec_model_path=str(self.rapidocr_dir / "rec.onnx"),
            cls_model_path=str(self.rapidocr_dir / "cls.onnx"),
        )

    def _is_gibberish(self, text: str) -> Tuple[bool, str]:
        """
        Check if text is gibberish (likely a failed signature recognition).

        Returns:
            (is_gibberish, reason)
        """
        if not text or len(text.strip()) == 0:
            return True, "empty text"

        text = text.strip()

        # Very short text is suspicious
        if len(text) < self.MIN_TEXT_LENGTH:
            return True, f"too short ({len(text)} chars)"

        # Count alphanumeric vs special chars
        alnum = sum(1 for c in text if c.isalnum() or c.isspace())
        total = len(text)
        ratio = alnum / total if total > 0 else 0

        if ratio < self.MAX_GIBBERISH_RATIO:
            return True, f"low alphanumeric ratio ({ratio:.2f})"

        # Check for repeated characters (common in signature misreads)
        if re.match(r'^(.)\1{3,}$', text):
            return True, "repeated characters"

        # Check for random symbol soup
        if re.match(r'^[^a-zA-Z0-9\s]+$', text):
            return True, "only symbols"

        return False, "appears readable"

    def detect(self, image: np.ndarray) -> List[DetectedRegion]:
        """
        Detect and classify regions in image.

        Args:
            image: BGR numpy array

        Returns:
            List of DetectedRegion objects
        """
        self._ensure_initialized()

        # Run full OCR pipeline
        result, _ = self._ocr(image)

        if not result:
            return []

        regions = []
        for bbox, text, confidence in result:
            # Classify the region
            is_gibberish, gibberish_reason = self._is_gibberish(text)

            if confidence < self.MIN_CONFIDENCE_FOR_TEXT:
                classification = "signature"
                reason = f"low confidence ({confidence:.2f})"
            elif is_gibberish:
                classification = "signature"
                reason = f"gibberish: {gibberish_reason}"
            else:
                classification = "text"
                reason = f"readable text, conf={confidence:.2f}"

            regions.append(DetectedRegion(
                bbox=bbox,
                text=text,
                confidence=confidence,
                classification=classification,
                reason=reason,
            ))

        return regions

    def detect_signatures_only(self, image: np.ndarray) -> List[DetectedRegion]:
        """Return only regions classified as signatures."""
        return [r for r in self.detect(image) if r.classification == "signature"]

    def visualize(self, image: np.ndarray, regions: List[DetectedRegion]) -> np.ndarray:
        """
        Draw detected regions on image.

        Green = text, Red = signature
        """
        vis = image.copy()

        for region in regions:
            color = (0, 0, 255) if region.classification == "signature" else (0, 255, 0)
            pts = np.array(region.bbox, dtype=np.int32)
            cv2.polylines(vis, [pts], True, color, 2)

            # Label
            label = f"{region.classification}: {region.text[:20]}..." if len(region.text) > 20 else f"{region.classification}: {region.text}"
            cv2.putText(vis, label, (region.x, region.y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return vis


def main():
    """Test the detector on signature images."""
    import sys

    models_dir = Path(".chief_resident/models")
    sig_dir = Path("tests/fixtures/images/signatures")

    detector = SignatureDetectorOCR(models_dir)

    # Find test images
    images = list(sig_dir.glob("*.jpg")) + list(sig_dir.glob("*.jpeg")) + list(sig_dir.glob("*.png"))
    images = [f for f in images if "synthetic" not in f.name.lower() and "README" not in f.name]

    if not images:
        print("No test images found")
        sys.exit(1)

    print(f"Testing {len(images)} images\n")
    print("=" * 60)

    for img_path in sorted(images):
        print(f"\n{img_path.name}:")

        img = cv2.imread(str(img_path))
        if img is None:
            print("  FAILED to load")
            continue

        h, w = img.shape[:2]
        print(f"  Size: {w}x{h}")

        regions = detector.detect(img)

        if not regions:
            print("  No regions detected")
            continue

        signatures = [r for r in regions if r.classification == "signature"]
        texts = [r for r in regions if r.classification == "text"]

        print(f"  Total regions: {len(regions)}")
        print(f"  Signatures: {len(signatures)}")
        print(f"  Text regions: {len(texts)}")

        for r in regions:
            print(f"    [{r.classification.upper():9}] conf={r.confidence:.2f} "
                  f"text='{r.text[:30]}{'...' if len(r.text) > 30 else ''}' "
                  f"({r.reason})")

        # Save visualization
        vis = detector.visualize(img, regions)
        out_path = sig_dir / f"debug_{img_path.stem}.png"
        cv2.imwrite(str(out_path), vis)
        print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
