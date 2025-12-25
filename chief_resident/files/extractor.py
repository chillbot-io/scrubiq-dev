"""
Text extractors for various file formats.

Each extractor implements a common interface for extracting text content
from uploaded files, with OCR fallback for scanned documents.
"""

import csv
import io
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .ocr import OCREngine

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Result of text extraction from a file."""
    text: str
    pages: int = 1
    needs_ocr: bool = False  # True if OCR was needed
    ocr_pages: List[int] = field(default_factory=list)  # Which pages needed OCR
    warnings: List[str] = field(default_factory=list)  # Non-fatal issues
    confidence: float = 1.0  # Average OCR confidence (1.0 if no OCR)


class BaseExtractor(ABC):
    """Base class for format-specific extractors."""
    
    @abstractmethod
    def can_handle(self, content_type: str, extension: str) -> bool:
        """
        Check if this extractor handles the file type.
        
        Args:
            content_type: MIME type
            extension: File extension (lowercase, with dot)
            
        Returns:
            True if this extractor can process the file
        """
        pass
    
    @abstractmethod
    def extract(self, content: bytes, filename: str) -> ExtractionResult:
        """
        Extract text from file content.
        
        Args:
            content: Raw file bytes
            filename: Original filename (for logging/extension detection)
            
        Returns:
            ExtractionResult with extracted text and metadata
        """
        pass


class PDFExtractor(BaseExtractor):
    """
    PDF text extractor using PyMuPDF.
    
    Handles both text-layer PDFs and scanned documents:
    - Extracts text layer if available
    - Falls back to OCR for pages without text
    """
    
    def __init__(self, ocr_engine: Optional["OCREngine"] = None):
        self.ocr_engine = ocr_engine
    
    def can_handle(self, content_type: str, extension: str) -> bool:
        return (
            content_type == "application/pdf" or 
            extension == ".pdf"
        )
    
    def extract(self, content: bytes, filename: str) -> ExtractionResult:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")
        
        doc = fitz.open(stream=content, filetype="pdf")
        
        pages_text = []
        ocr_pages = []
        ocr_confidences = []
        warnings = []
        
        try:
            for i, page in enumerate(doc):
                # Try to extract text layer
                text = page.get_text().strip()
                
                if text:
                    # Has text layer
                    pages_text.append(text)
                elif self.ocr_engine and self.ocr_engine.is_available:
                    # No text layer, use OCR
                    logger.debug(f"Page {i+1} has no text layer, using OCR")
                    
                    try:
                        # Render page to image at 300 DPI
                        pix = page.get_pixmap(dpi=300)
                        
                        # Convert to PIL Image
                        from PIL import Image
                        img = Image.frombytes(
                            "RGB", 
                            [pix.width, pix.height], 
                            pix.samples
                        )
                        
                        # Run OCR
                        ocr_text, confidence = self.ocr_engine.extract_text_with_confidence(img)
                        pages_text.append(ocr_text)
                        ocr_pages.append(i)
                        ocr_confidences.append(confidence)
                        
                    except Exception as e:
                        logger.warning(f"OCR failed for page {i+1}: {e}")
                        pages_text.append("")
                        warnings.append(f"OCR failed for page {i+1}: {e}")
                else:
                    # No OCR available
                    pages_text.append("")
                    if not self.ocr_engine:
                        warnings.append(f"Page {i+1} is scanned but OCR not available")
            
            # Calculate average OCR confidence
            avg_confidence = 1.0
            if ocr_confidences:
                avg_confidence = sum(ocr_confidences) / len(ocr_confidences)
            
            return ExtractionResult(
                text="\n\n".join(pages_text),
                pages=len(doc),
                needs_ocr=len(ocr_pages) > 0,
                ocr_pages=ocr_pages,
                warnings=warnings,
                confidence=avg_confidence,
            )
            
        finally:
            doc.close()


class DOCXExtractor(BaseExtractor):
    """Word document extractor using python-docx."""
    
    def can_handle(self, content_type: str, extension: str) -> bool:
        return (
            content_type in (
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "application/msword",
            ) or 
            extension in (".docx", ".doc")
        )
    
    def extract(self, content: bytes, filename: str) -> ExtractionResult:
        ext = Path(filename).suffix.lower()
        
        if ext == ".doc":
            # Legacy .doc format - limited support
            return self._extract_legacy_doc(content, filename)
        
        try:
            from docx import Document
        except ImportError:
            raise ImportError("python-docx not installed. Run: pip install python-docx")
        
        doc = Document(io.BytesIO(content))
        
        paragraphs = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                paragraphs.append(text)
        
        # Also extract from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        row_text.append(cell_text)
                if row_text:
                    paragraphs.append(" | ".join(row_text))
        
        return ExtractionResult(
            text="\n\n".join(paragraphs),
            pages=1,  # DOCX doesn't have fixed pages
        )
    
    def _extract_legacy_doc(self, content: bytes, filename: str) -> ExtractionResult:
        """
        Extract from legacy .doc format.
        
        Limited support - may not work for all files.
        """
        # Try to extract raw text (very basic)
        # For proper .doc support, would need antiword or similar
        try:
            # Attempt basic text extraction
            text = content.decode("latin-1", errors="ignore")
            # Filter to printable characters
            printable = "".join(
                c if c.isprintable() or c in "\n\r\t" else " " 
                for c in text
            )
            # Clean up whitespace
            lines = [line.strip() for line in printable.split("\n")]
            lines = [line for line in lines if line and len(line) > 3]
            
            return ExtractionResult(
                text="\n".join(lines),
                pages=1,
                warnings=["Legacy .doc format - extraction may be incomplete"],
            )
        except Exception as e:
            return ExtractionResult(
                text="",
                pages=1,
                warnings=[f"Failed to extract from legacy .doc: {e}"],
            )


class XLSXExtractor(BaseExtractor):
    """Spreadsheet extractor for XLSX, XLS, and CSV."""
    
    def can_handle(self, content_type: str, extension: str) -> bool:
        return (
            content_type in (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "application/vnd.ms-excel",
                "text/csv",
            ) or 
            extension in (".xlsx", ".xls", ".csv", ".tsv")
        )
    
    def extract(self, content: bytes, filename: str) -> ExtractionResult:
        ext = Path(filename).suffix.lower()
        
        if ext == ".csv":
            return self._extract_csv(content, ",")
        elif ext == ".tsv":
            return self._extract_csv(content, "\t")
        elif ext == ".xls":
            return self._extract_xls(content, filename)
        else:
            return self._extract_xlsx(content, filename)
    
    def _extract_csv(self, content: bytes, delimiter: str) -> ExtractionResult:
        """Extract from CSV/TSV."""
        # Try common encodings
        text_content = None
        for encoding in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
            try:
                text_content = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        
        if text_content is None:
            return ExtractionResult(
                text="",
                warnings=["Failed to decode CSV file"],
            )
        
        rows = []
        reader = csv.reader(io.StringIO(text_content), delimiter=delimiter)
        for row in reader:
            if any(cell.strip() for cell in row):
                rows.append(" | ".join(cell.strip() for cell in row if cell.strip()))
        
        return ExtractionResult(
            text="\n".join(rows),
            pages=1,
        )
    
    def _extract_xlsx(self, content: bytes, filename: str) -> ExtractionResult:
        """Extract from XLSX."""
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise ImportError("openpyxl not installed. Run: pip install openpyxl")
        
        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        
        all_text = []
        for sheet_name in wb.sheetnames:
            sheet = wb[sheet_name]
            sheet_rows = []
            
            for row in sheet.iter_rows(values_only=True):
                cells = [str(cell).strip() for cell in row if cell is not None]
                if cells:
                    sheet_rows.append(" | ".join(cells))
            
            if sheet_rows:
                all_text.append(f"[Sheet: {sheet_name}]")
                all_text.extend(sheet_rows)
                all_text.append("")
        
        wb.close()
        
        return ExtractionResult(
            text="\n".join(all_text),
            pages=len(wb.sheetnames),
        )
    
    def _extract_xls(self, content: bytes, filename: str) -> ExtractionResult:
        """Extract from legacy XLS."""
        try:
            import xlrd
        except ImportError:
            raise ImportError("xlrd not installed. Run: pip install xlrd")
        
        wb = xlrd.open_workbook(file_contents=content)
        
        all_text = []
        for sheet_idx in range(wb.nsheets):
            sheet = wb.sheet_by_index(sheet_idx)
            sheet_rows = []
            
            for row_idx in range(sheet.nrows):
                row = sheet.row_values(row_idx)
                cells = [str(cell).strip() for cell in row if cell]
                if cells:
                    sheet_rows.append(" | ".join(cells))
            
            if sheet_rows:
                all_text.append(f"[Sheet: {sheet.name}]")
                all_text.extend(sheet_rows)
                all_text.append("")
        
        return ExtractionResult(
            text="\n".join(all_text),
            pages=wb.nsheets,
        )


class ImageExtractor(BaseExtractor):
    """
    Image text extractor using OCR.
    
    Handles JPEG, PNG, TIFF, HEIC, GIF, BMP, WebP.
    """
    
    def __init__(self, ocr_engine: Optional["OCREngine"] = None):
        self.ocr_engine = ocr_engine
    
    def can_handle(self, content_type: str, extension: str) -> bool:
        return (
            content_type.startswith("image/") or
            extension in (".jpg", ".jpeg", ".png", ".tiff", ".tif", 
                         ".heic", ".heif", ".gif", ".bmp", ".webp")
        )
    
    def extract(self, content: bytes, filename: str) -> ExtractionResult:
        if not self.ocr_engine or not self.ocr_engine.is_available:
            return ExtractionResult(
                text="",
                pages=1,
                needs_ocr=True,
                warnings=["OCR engine not available for image extraction"],
            )
        
        ext = Path(filename).suffix.lower()
        
        try:
            from PIL import Image
            
            # Handle HEIC format
            if ext in (".heic", ".heif"):
                try:
                    from pillow_heif import register_heif_opener
                    register_heif_opener()
                except ImportError:
                    return ExtractionResult(
                        text="",
                        pages=1,
                        warnings=["HEIC support not available. Run: pip install pillow-heif"],
                    )
            
            # Handle multi-page TIFF
            if ext in (".tiff", ".tif"):
                return self._extract_multipage_tiff(content, filename)
            
            # Single image
            img = Image.open(io.BytesIO(content))
            
            # Convert to RGB if necessary
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            
            text, confidence = self.ocr_engine.extract_text_with_confidence(img)
            
            return ExtractionResult(
                text=text,
                pages=1,
                needs_ocr=True,
                ocr_pages=[0],
                confidence=confidence,
            )
            
        except Exception as e:
            logger.error(f"Image extraction failed: {e}")
            return ExtractionResult(
                text="",
                pages=1,
                warnings=[f"Image extraction failed: {e}"],
            )
    
    def _extract_multipage_tiff(self, content: bytes, filename: str) -> ExtractionResult:
        """Extract text from multi-page TIFF."""
        from PIL import Image
        
        img = Image.open(io.BytesIO(content))
        
        pages_text = []
        confidences = []
        
        try:
            page_num = 0
            while True:
                img.seek(page_num)
                
                # Convert to RGB
                frame = img.convert("RGB")
                
                text, conf = self.ocr_engine.extract_text_with_confidence(frame)
                pages_text.append(text)
                confidences.append(conf)
                
                page_num += 1
                
        except EOFError:
            # End of pages
            pass
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return ExtractionResult(
            text="\n\n".join(pages_text),
            pages=len(pages_text),
            needs_ocr=True,
            ocr_pages=list(range(len(pages_text))),
            confidence=avg_confidence,
        )


class TextExtractor(BaseExtractor):
    """Plain text file extractor."""
    
    def can_handle(self, content_type: str, extension: str) -> bool:
        return (
            content_type == "text/plain" or
            extension == ".txt"
        )
    
    def extract(self, content: bytes, filename: str) -> ExtractionResult:
        # Try common encodings
        for encoding in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
            try:
                text = content.decode(encoding)
                return ExtractionResult(
                    text=text,
                    pages=1,
                )
            except UnicodeDecodeError:
                continue
        
        return ExtractionResult(
            text="",
            pages=1,
            warnings=["Failed to decode text file"],
        )


class RTFExtractor(BaseExtractor):
    """RTF document extractor using striprtf."""
    
    def can_handle(self, content_type: str, extension: str) -> bool:
        return (
            content_type == "application/rtf" or
            extension == ".rtf"
        )
    
    def extract(self, content: bytes, filename: str) -> ExtractionResult:
        try:
            from striprtf.striprtf import rtf_to_text
        except ImportError:
            raise ImportError("striprtf not installed. Run: pip install striprtf")
        
        # Try to decode
        for encoding in ["utf-8", "latin-1", "cp1252"]:
            try:
                rtf_content = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            return ExtractionResult(
                text="",
                pages=1,
                warnings=["Failed to decode RTF file"],
            )
        
        try:
            text = rtf_to_text(rtf_content)
            return ExtractionResult(
                text=text,
                pages=1,
            )
        except Exception as e:
            return ExtractionResult(
                text="",
                pages=1,
                warnings=[f"RTF extraction failed: {e}"],
            )
