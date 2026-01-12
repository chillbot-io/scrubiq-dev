#!/usr/bin/env python3
"""
Signature Detection using pure OpenCV (no ML).

Strategy:
1. Convert to grayscale and threshold to find ink
2. Find contours (connected ink regions)
3. Filter contours by:
   - Size (not too small, not too large)
   - Aspect ratio (signatures tend to be wider than tall)
   - Density (signatures have low ink density vs solid shapes)
   - Complexity (signatures have many strokes vs simple shapes)

No ML models required - Apache 2.0 compatible.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class SignatureCandidate:
    """A potential signature region."""
    x: int
    y: int
    width: int
    height: int
    confidence: float
    reason: str
    contour: np.ndarray = None

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 0


class SignatureDetectorCV:
    """
    Pure OpenCV signature detector.

    No ML models - uses traditional CV techniques.
    """

    # Tunable parameters
    MIN_CONTOUR_AREA = 500        # Minimum ink area (pixels)
    MAX_CONTOUR_AREA_RATIO = 0.5  # Max ratio of image area
    MIN_ASPECT_RATIO = 1.5        # Signatures are usually wider than tall
    MAX_ASPECT_RATIO = 15.0       # But not extremely wide (that's a line)
    MIN_INK_DENSITY = 0.05        # Min ink pixels / bounding box area
    MAX_INK_DENSITY = 0.6         # Max (solid rectangles are not signatures)
    MIN_COMPLEXITY = 0.3          # Perimeter^2 / area ratio (higher = more complex)

    def __init__(
        self,
        min_area: int = None,
        min_aspect: float = None,
        max_aspect: float = None,
    ):
        self.min_area = min_area or self.MIN_CONTOUR_AREA
        self.min_aspect = min_aspect or self.MIN_ASPECT_RATIO
        self.max_aspect = max_aspect or self.MAX_ASPECT_RATIO

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to binary (ink vs background).
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Adaptive threshold works better for varying lighting
        # THRESH_BINARY_INV: ink becomes white (255), background becomes black (0)
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=15,
            C=10
        )

        # Optional: clean up noise with morphological operations
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return binary

    def find_ink_regions(self, binary: np.ndarray) -> List[Tuple[np.ndarray, dict]]:
        """
        Find connected ink regions and compute their properties.
        """
        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,  # Only outer contours
            cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []
        img_area = binary.shape[0] * binary.shape[1]

        for contour in contours:
            # Bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Skip tiny regions
            contour_area = cv2.contourArea(contour)
            if contour_area < self.min_area:
                continue

            # Skip huge regions (probably background or full page)
            if contour_area > img_area * self.MAX_CONTOUR_AREA_RATIO:
                continue

            # Compute properties
            bbox_area = w * h
            ink_density = contour_area / bbox_area if bbox_area > 0 else 0
            aspect_ratio = w / h if h > 0 else 0
            perimeter = cv2.arcLength(contour, True)
            complexity = (perimeter ** 2) / contour_area if contour_area > 0 else 0

            # Convex hull for solidity
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = contour_area / hull_area if hull_area > 0 else 0

            props = {
                'x': x, 'y': y, 'w': w, 'h': h,
                'contour_area': contour_area,
                'bbox_area': bbox_area,
                'ink_density': ink_density,
                'aspect_ratio': aspect_ratio,
                'perimeter': perimeter,
                'complexity': complexity,
                'solidity': solidity,
            }

            regions.append((contour, props))

        return regions

    def classify_region(self, props: dict) -> Tuple[bool, float, str]:
        """
        Determine if a region is likely a signature.

        Returns:
            (is_signature, confidence, reason)
        """
        reasons = []
        score = 0.0

        # Aspect ratio check (signatures are wider than tall)
        ar = props['aspect_ratio']
        if self.min_aspect <= ar <= self.max_aspect:
            score += 0.3
            reasons.append(f"aspect_ratio={ar:.1f} ✓")
        else:
            reasons.append(f"aspect_ratio={ar:.1f} ✗")

        # Ink density check (signatures have gaps/whitespace)
        density = props['ink_density']
        if self.MIN_INK_DENSITY <= density <= self.MAX_INK_DENSITY:
            score += 0.25
            reasons.append(f"density={density:.2f} ✓")
        else:
            reasons.append(f"density={density:.2f} ✗")

        # Complexity check (signatures have many strokes)
        complexity = props['complexity']
        if complexity >= self.MIN_COMPLEXITY:
            score += 0.25
            reasons.append(f"complexity={complexity:.1f} ✓")
        else:
            reasons.append(f"complexity={complexity:.1f} ✗")

        # Solidity check (signatures are not solid shapes)
        solidity = props['solidity']
        if solidity < 0.8:  # Not too solid
            score += 0.2
            reasons.append(f"solidity={solidity:.2f} ✓")
        else:
            reasons.append(f"solidity={solidity:.2f} ✗")

        is_signature = score >= 0.5
        return is_signature, score, ", ".join(reasons)

    def detect(self, image: np.ndarray) -> List[SignatureCandidate]:
        """
        Detect signature candidates in image.
        """
        binary = self.preprocess(image)
        regions = self.find_ink_regions(binary)

        candidates = []
        for contour, props in regions:
            is_sig, confidence, reason = self.classify_region(props)

            if is_sig:
                candidates.append(SignatureCandidate(
                    x=props['x'],
                    y=props['y'],
                    width=props['w'],
                    height=props['h'],
                    confidence=confidence,
                    reason=reason,
                    contour=contour,
                ))

        return candidates

    def detect_all(self, image: np.ndarray) -> List[SignatureCandidate]:
        """
        Return ALL detected regions with their scores (for debugging).
        """
        binary = self.preprocess(image)
        regions = self.find_ink_regions(binary)

        candidates = []
        for contour, props in regions:
            is_sig, confidence, reason = self.classify_region(props)

            candidates.append(SignatureCandidate(
                x=props['x'],
                y=props['y'],
                width=props['w'],
                height=props['h'],
                confidence=confidence,
                reason=f"[{'SIG' if is_sig else 'NOT'}] {reason}",
                contour=contour,
            ))

        return sorted(candidates, key=lambda c: c.confidence, reverse=True)

    def visualize(self, image: np.ndarray, candidates: List[SignatureCandidate]) -> np.ndarray:
        """Draw detected regions."""
        vis = image.copy()

        for c in candidates:
            is_sig = c.confidence >= 0.5
            color = (0, 255, 0) if is_sig else (0, 0, 255)  # Green=sig, Red=not

            # Draw bounding box
            cv2.rectangle(vis, (c.x, c.y), (c.x + c.width, c.y + c.height), color, 2)

            # Draw contour
            if c.contour is not None:
                cv2.drawContours(vis, [c.contour], -1, color, 1)

            # Label
            label = f"{'SIG' if is_sig else 'NOT'} {c.confidence:.2f}"
            cv2.putText(vis, label, (c.x, c.y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return vis

    def visualize_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Show preprocessing steps for debugging."""
        binary = self.preprocess(image)

        # Convert binary back to BGR for visualization
        binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

        # Stack original and binary side by side
        h1, w1 = image.shape[:2]
        h2, w2 = binary_bgr.shape[:2]

        # Resize to same height
        if h1 != h2:
            scale = h1 / h2
            binary_bgr = cv2.resize(binary_bgr, (int(w2 * scale), h1))

        combined = np.hstack([image, binary_bgr])
        return combined


def main():
    """Test the detector."""
    sig_dir = Path("tests/fixtures/images/signatures")

    detector = SignatureDetectorCV()

    images = list(sig_dir.glob("*.jpg")) + list(sig_dir.glob("*.jpeg")) + list(sig_dir.glob("*.png"))
    images = [f for f in images if "synthetic" not in f.name.lower()
              and "README" not in f.name and "debug_" not in f.name]

    print(f"Testing {len(images)} images")
    print("=" * 70)

    for img_path in sorted(images):
        print(f"\n{img_path.name}:")

        img = cv2.imread(str(img_path))
        if img is None:
            print("  FAILED to load")
            continue

        h, w = img.shape[:2]
        print(f"  Size: {w}x{h}")

        # Get all regions for debugging
        all_regions = detector.detect_all(img)
        signatures = [c for c in all_regions if c.confidence >= 0.5]

        print(f"  Total ink regions: {len(all_regions)}")
        print(f"  SIGNATURES found: {len(signatures)}")

        for c in all_regions[:10]:  # Show top 10
            print(f"    conf={c.confidence:.2f} size={c.width}x{c.height} {c.reason}")

        # Save visualization
        vis = detector.visualize(img, all_regions)
        out_path = sig_dir / f"cv_debug_{img_path.stem}.png"
        cv2.imwrite(str(out_path), vis)
        print(f"  Saved: {out_path}")

        # Save preprocessing debug
        preproc = detector.visualize_preprocessing(img)
        preproc_path = sig_dir / f"cv_preproc_{img_path.stem}.png"
        cv2.imwrite(str(preproc_path), preproc)


if __name__ == "__main__":
    main()
