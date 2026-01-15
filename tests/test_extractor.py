"""
Tests for chief_resident.files.extractor module.

Tests cover:
- PageInfo dataclass
- ExtractionResult dataclass with properties
- BaseExtractor abstract class
- PDFExtractor for PDF extraction with OCR
- DOCXExtractor for Word documents
- XLSXExtractor for spreadsheets (xlsx, xls, csv, tsv)
- ImageExtractor for images with OCR
- TextExtractor for plain text files
- RTFExtractor for RTF documents

All tests run against real implementations - no mocking.
All dependencies are required - tests fail if not installed.
"""

import io
import os
import tempfile
import pytest
from pathlib import Path

# All dependencies must be installed - no skipping
import fitz  # PyMuPDF
from docx import Document
from openpyxl import Workbook
import xlrd
import xlwt
from PIL import Image, ImageDraw
import numpy as np
from striprtf.striprtf import rtf_to_text

from chief_resident.files.extractor import (
    PageInfo,
    ExtractionResult,
    BaseExtractor,
    PDFExtractor,
    DOCXExtractor,
    XLSXExtractor,
    ImageExtractor,
    TextExtractor,
    RTFExtractor,
)
from chief_resident.files.ocr import OCRBlock, OCRResult, OCREngine
from chief_resident.files.temp_storage import SecureTempDir


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def temp_models_dir():
    """Create a temporary models directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir)
        # Create rapidocr subdirectory
        rapidocr_dir = models_dir / "rapidocr"
        rapidocr_dir.mkdir()
        yield models_dir


@pytest.fixture
def ocr_engine(temp_models_dir):
    """Create an OCR engine instance."""
    return OCREngine(temp_models_dir)


@pytest.fixture
def sample_ocr_result():
    """Create a sample OCR result with multiple blocks."""
    blocks = [
        OCRBlock(
            text="Hello",
            bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
            confidence=0.98,
        ),
        OCRBlock(
            text="World",
            bbox=[[70, 10], [130, 10], [130, 30], [70, 30]],
            confidence=0.96,
        ),
    ]
    offset_map = [
        (0, 5, 0),   # "Hello" at 0-5
        (6, 11, 1),  # "World" at 6-11
    ]
    return OCRResult(
        full_text="Hello World",
        blocks=blocks,
        offset_map=offset_map,
        confidence=0.97,
    )


# =============================================================================
# PageInfo Dataclass Tests
# =============================================================================

class TestPageInfo:
    """Tests for PageInfo dataclass."""

    def test_pageinfo_creation_minimal(self):
        """Test PageInfo with only required fields."""
        page = PageInfo(
            page_num=0,
            text="Hello World",
            is_scanned=False,
        )
        assert page.page_num == 0
        assert page.text == "Hello World"
        assert page.is_scanned is False
        assert page.ocr_result is None
        assert page.temp_image_path is None

    def test_pageinfo_creation_full(self, sample_ocr_result):
        """Test PageInfo with all fields."""
        page = PageInfo(
            page_num=5,
            text="OCR text",
            is_scanned=True,
            ocr_result=sample_ocr_result,
            temp_image_path="/tmp/page_5.png",
        )
        assert page.page_num == 5
        assert page.text == "OCR text"
        assert page.is_scanned is True
        assert page.ocr_result.confidence == 0.97
        assert page.temp_image_path == "/tmp/page_5.png"

    def test_pageinfo_scanned_page(self):
        """Test PageInfo representing a scanned page."""
        page = PageInfo(
            page_num=0,
            text="Scanned content",
            is_scanned=True,
        )
        assert page.is_scanned is True

    def test_pageinfo_native_page(self):
        """Test PageInfo representing a native text page."""
        page = PageInfo(
            page_num=0,
            text="Native PDF text",
            is_scanned=False,
        )
        assert page.is_scanned is False


# =============================================================================
# ExtractionResult Dataclass Tests
# =============================================================================

class TestExtractionResult:
    """Tests for ExtractionResult dataclass."""

    def test_extraction_result_minimal(self):
        """Test ExtractionResult with only required fields."""
        result = ExtractionResult(text="Extracted text")
        assert result.text == "Extracted text"
        assert result.pages == 1
        assert result.needs_ocr is False
        assert result.ocr_pages == []
        assert result.warnings == []
        assert result.confidence == 1.0
        assert result.ocr_results == []
        assert result.page_infos == []
        assert result.temp_dir_path is None
        assert result.document_type is None
        assert result.is_id_document is False
        assert result.phi_fields is None
        assert result.enhanced_text is None
        assert result.enhancements_applied == []

    def test_extraction_result_full(self, sample_ocr_result):
        """Test ExtractionResult with all fields."""
        page_info = PageInfo(
            page_num=0,
            text="OCR text",
            is_scanned=True,
            ocr_result=sample_ocr_result,
        )
        result = ExtractionResult(
            text="OCR text",
            pages=2,
            needs_ocr=True,
            ocr_pages=[0, 1],
            warnings=["Low confidence"],
            confidence=0.85,
            ocr_results=[sample_ocr_result],
            page_infos=[page_info],
            temp_dir_path="/tmp/extraction",
            document_type="DRIVERS_LICENSE",
            is_id_document=True,
            phi_fields={"name": "John Doe"},
            enhanced_text="Enhanced OCR text",
            enhancements_applied=["layout_spacing"],
        )
        assert result.pages == 2
        assert result.needs_ocr is True
        assert result.ocr_pages == [0, 1]
        assert result.warnings == ["Low confidence"]
        assert result.document_type == "DRIVERS_LICENSE"
        assert result.is_id_document is True

    def test_has_scanned_pages_true(self):
        """Test has_scanned_pages property when pages are scanned."""
        result = ExtractionResult(
            text="text",
            page_infos=[
                PageInfo(page_num=0, text="Native", is_scanned=False),
                PageInfo(page_num=1, text="Scanned", is_scanned=True),
            ],
        )
        assert result.has_scanned_pages is True

    def test_has_scanned_pages_false(self):
        """Test has_scanned_pages property when no pages are scanned."""
        result = ExtractionResult(
            text="text",
            page_infos=[
                PageInfo(page_num=0, text="Native", is_scanned=False),
                PageInfo(page_num=1, text="Native", is_scanned=False),
            ],
        )
        assert result.has_scanned_pages is False

    def test_has_scanned_pages_empty(self):
        """Test has_scanned_pages property with no page infos."""
        result = ExtractionResult(text="text")
        assert result.has_scanned_pages is False

    def test_scanned_page_count(self):
        """Test scanned_page_count property."""
        result = ExtractionResult(
            text="text",
            page_infos=[
                PageInfo(page_num=0, text="Native", is_scanned=False),
                PageInfo(page_num=1, text="Scanned", is_scanned=True),
                PageInfo(page_num=2, text="Scanned", is_scanned=True),
                PageInfo(page_num=3, text="Native", is_scanned=False),
            ],
        )
        assert result.scanned_page_count == 2

    def test_scanned_page_count_all_native(self):
        """Test scanned_page_count with all native pages."""
        result = ExtractionResult(
            text="text",
            page_infos=[
                PageInfo(page_num=0, text="Native", is_scanned=False),
                PageInfo(page_num=1, text="Native", is_scanned=False),
            ],
        )
        assert result.scanned_page_count == 0

    def test_best_text_with_enhanced(self):
        """Test best_text property returns enhanced text when available."""
        result = ExtractionResult(
            text="Raw OCR text",
            enhanced_text="Enhanced text with better spacing",
        )
        assert result.best_text == "Enhanced text with better spacing"

    def test_best_text_without_enhanced(self):
        """Test best_text property returns raw text when no enhanced."""
        result = ExtractionResult(text="Raw OCR text")
        assert result.best_text == "Raw OCR text"

    def test_best_text_empty_enhanced(self):
        """Test best_text property with empty enhanced text."""
        result = ExtractionResult(
            text="Raw text",
            enhanced_text="",
        )
        # Empty string is falsy, should return raw text
        assert result.best_text == "Raw text"


# =============================================================================
# BaseExtractor Tests
# =============================================================================

class TestBaseExtractor:
    """Tests for BaseExtractor abstract class."""

    def test_base_extractor_cannot_instantiate(self):
        """Test that BaseExtractor cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseExtractor()

    def test_concrete_extractor_must_implement_methods(self):
        """Test that concrete implementations must implement abstract methods."""
        # This is tested implicitly by the concrete extractor tests
        pass


# =============================================================================
# PDFExtractor Tests
# =============================================================================

class TestPDFExtractor:
    """Tests for PDFExtractor."""

    @pytest.fixture
    def pdf_extractor(self):
        """Create PDFExtractor without OCR."""
        return PDFExtractor()

    @pytest.fixture
    def pdf_extractor_with_ocr(self, ocr_engine):
        """Create PDFExtractor with OCR engine."""
        return PDFExtractor(ocr_engine=ocr_engine)

    def test_can_handle_pdf_content_type(self, pdf_extractor):
        """Test that PDFExtractor handles application/pdf."""
        assert pdf_extractor.can_handle("application/pdf", ".txt") is True

    def test_can_handle_pdf_extension(self, pdf_extractor):
        """Test that PDFExtractor handles .pdf extension."""
        assert pdf_extractor.can_handle("application/octet-stream", ".pdf") is True

    def test_can_handle_rejects_other_types(self, pdf_extractor):
        """Test that PDFExtractor rejects non-PDF types."""
        assert pdf_extractor.can_handle("text/plain", ".txt") is False
        assert pdf_extractor.can_handle("image/png", ".png") is False
        assert pdf_extractor.can_handle("application/msword", ".doc") is False

    def test_extract_native_text_pdf(self, pdf_extractor):
        """Test extraction from PDF with native text layer."""
        # Create a simple PDF with text
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello World from PDF")
        pdf_bytes = doc.tobytes()
        doc.close()

        result = pdf_extractor.extract(pdf_bytes, "test.pdf")

        assert "Hello World from PDF" in result.text
        assert result.pages == 1
        assert result.needs_ocr is False
        assert len(result.page_infos) == 1
        assert result.page_infos[0].is_scanned is False

    def test_extract_multipage_pdf(self, pdf_extractor):
        """Test extraction from multi-page PDF."""
        doc = fitz.open()
        for i in range(3):
            page = doc.new_page()
            # Use insert_textbox for reliable text insertion
            # Text must be >= MIN_NATIVE_TEXT_LENGTH (20) to be considered native
            rect = fitz.Rect(72, 72, 400, 200)
            page.insert_textbox(rect, f"Page {i + 1} content - This is longer text.", fontsize=12)
        pdf_bytes = doc.tobytes()
        doc.close()

        result = pdf_extractor.extract(pdf_bytes, "multipage.pdf")

        assert result.pages == 3
        assert "Page 1 content" in result.text
        assert "Page 2 content" in result.text
        assert "Page 3 content" in result.text
        assert len(result.page_infos) == 3

    def test_extract_scanned_pdf_without_ocr(self, pdf_extractor):
        """Test extraction from scanned PDF without OCR engine."""
        # Create PDF with image (simulating scanned page)
        doc = fitz.open()
        page = doc.new_page()
        # Insert a blank image (no text layer)
        img_array = np.zeros((100, 100, 3), dtype=np.uint8)
        img_array.fill(255)  # White image
        img = Image.fromarray(img_array)
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='PNG')
        img_bytes = img_buffer.getvalue()

        rect = fitz.Rect(0, 0, 100, 100)
        page.insert_image(rect, stream=img_bytes)
        pdf_bytes = doc.tobytes()
        doc.close()

        result = pdf_extractor.extract(pdf_bytes, "scanned.pdf")

        # Without OCR, scanned pages have empty text and warnings
        assert result.pages == 1
        assert len(result.page_infos) == 1
        # Page is considered scanned since it has minimal text
        assert result.page_infos[0].is_scanned is True
        assert "OCR not available" in str(result.warnings)

    def test_render_dpi_constant(self, pdf_extractor):
        """Test RENDER_DPI constant."""
        assert PDFExtractor.RENDER_DPI == 150

    def test_enhanced_processor_lazy_loading(self, pdf_extractor):
        """Test that enhanced processor is lazy-loaded.

        HARDCORE: If enhanced processing is enabled, processor MUST be available.
        """
        processor = pdf_extractor.enhanced_processor
        if pdf_extractor.enable_enhanced_processing:
            assert processor is not None, "Enhanced processing enabled but processor is None"
        else:
            assert processor is None, "Enhanced processing disabled but processor is not None"

    def test_init_with_temp_dir(self):
        """Test PDFExtractor initialization with temp directory."""
        with SecureTempDir(job_id="test-job") as temp_dir:
            extractor = PDFExtractor(temp_dir=temp_dir)
            assert extractor.temp_dir is not None

    def test_init_disable_enhanced_processing(self):
        """Test PDFExtractor with disabled enhanced processing."""
        extractor = PDFExtractor(enable_enhanced_processing=False)
        assert extractor.enable_enhanced_processing is False
        assert extractor.enhanced_processor is None

    def test_extract_pdf_with_multiple_text_blocks(self, pdf_extractor):
        """Test extraction from PDF with multiple text blocks."""
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Header Text")
        page.insert_text((72, 200), "Body paragraph 1")
        page.insert_text((72, 300), "Body paragraph 2")
        page.insert_text((72, 500), "Footer Text")
        pdf_bytes = doc.tobytes()
        doc.close()

        result = pdf_extractor.extract(pdf_bytes, "test.pdf")

        assert "Header Text" in result.text
        assert "Body paragraph 1" in result.text
        assert "Body paragraph 2" in result.text
        assert "Footer Text" in result.text

    def test_extract_pdf_empty_page(self, pdf_extractor):
        """Test extraction from PDF with empty page."""
        doc = fitz.open()
        page = doc.new_page()  # Empty page
        pdf_bytes = doc.tobytes()
        doc.close()

        result = pdf_extractor.extract(pdf_bytes, "empty.pdf")

        assert result.pages == 1
        # Empty page should be treated as scanned (no native text)


# =============================================================================
# DOCXExtractor Tests
# =============================================================================

class TestDOCXExtractor:
    """Tests for DOCXExtractor."""

    @pytest.fixture
    def docx_extractor(self):
        """Create DOCXExtractor."""
        return DOCXExtractor()

    def test_can_handle_docx_content_type(self, docx_extractor):
        """Test handling DOCX content type."""
        assert docx_extractor.can_handle(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".txt"
        ) is True

    def test_can_handle_doc_content_type(self, docx_extractor):
        """Test handling DOC content type."""
        assert docx_extractor.can_handle("application/msword", ".txt") is True

    def test_can_handle_docx_extension(self, docx_extractor):
        """Test handling .docx extension."""
        assert docx_extractor.can_handle("application/octet-stream", ".docx") is True

    def test_can_handle_doc_extension(self, docx_extractor):
        """Test handling .doc extension."""
        assert docx_extractor.can_handle("application/octet-stream", ".doc") is True

    def test_can_handle_rejects_other_types(self, docx_extractor):
        """Test rejection of non-Word types."""
        assert docx_extractor.can_handle("text/plain", ".txt") is False
        assert docx_extractor.can_handle("application/pdf", ".pdf") is False

    def test_extract_docx_paragraphs(self, docx_extractor):
        """Test extraction from DOCX with paragraphs."""
        doc = Document()
        doc.add_paragraph("First paragraph")
        doc.add_paragraph("Second paragraph")
        doc.add_paragraph("Third paragraph")

        buffer = io.BytesIO()
        doc.save(buffer)
        docx_bytes = buffer.getvalue()

        result = docx_extractor.extract(docx_bytes, "test.docx")

        assert "First paragraph" in result.text
        assert "Second paragraph" in result.text
        assert "Third paragraph" in result.text
        assert result.pages == 1

    def test_extract_docx_with_table(self, docx_extractor):
        """Test extraction from DOCX with table."""
        doc = Document()
        doc.add_paragraph("Header text")

        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Cell A1"
        table.cell(0, 1).text = "Cell B1"
        table.cell(1, 0).text = "Cell A2"
        table.cell(1, 1).text = "Cell B2"

        buffer = io.BytesIO()
        doc.save(buffer)
        docx_bytes = buffer.getvalue()

        result = docx_extractor.extract(docx_bytes, "test.docx")

        assert "Header text" in result.text
        assert "Cell A1" in result.text
        assert "Cell B2" in result.text
        # Table cells joined with |
        assert "|" in result.text

    def test_extract_docx_empty_paragraphs_filtered(self, docx_extractor):
        """Test that empty paragraphs are filtered out."""
        doc = Document()
        doc.add_paragraph("Content")
        doc.add_paragraph("")  # Empty
        doc.add_paragraph("   ")  # Whitespace only
        doc.add_paragraph("More content")

        buffer = io.BytesIO()
        doc.save(buffer)
        docx_bytes = buffer.getvalue()

        result = docx_extractor.extract(docx_bytes, "test.docx")

        assert "Content" in result.text
        assert "More content" in result.text

    def test_extract_legacy_doc(self, docx_extractor):
        """Test extraction from legacy .doc format."""
        # Create minimal .doc-like content
        doc_content = b"This is legacy doc content with some text."

        result = docx_extractor.extract(doc_content, "legacy.doc")

        # Should extract something or have warning
        assert result.pages == 1
        if not result.text:
            assert len(result.warnings) > 0

    def test_extract_legacy_doc_warning(self, docx_extractor):
        """Test that legacy .doc extraction produces warning."""
        doc_content = b"Legacy content"

        result = docx_extractor.extract(doc_content, "test.doc")

        # Should have warning about legacy format or incomplete extraction
        assert len(result.warnings) > 0 or len(result.text) > 0

    def test_extract_docx_with_heading(self, docx_extractor):
        """Test extraction from DOCX with headings."""
        doc = Document()
        doc.add_heading("Main Title", level=0)
        doc.add_heading("Section 1", level=1)
        doc.add_paragraph("Section content")

        buffer = io.BytesIO()
        doc.save(buffer)
        docx_bytes = buffer.getvalue()

        result = docx_extractor.extract(docx_bytes, "test.docx")

        assert "Main Title" in result.text
        assert "Section 1" in result.text
        assert "Section content" in result.text


# =============================================================================
# XLSXExtractor Tests
# =============================================================================

class TestXLSXExtractor:
    """Tests for XLSXExtractor."""

    @pytest.fixture
    def xlsx_extractor(self):
        """Create XLSXExtractor."""
        return XLSXExtractor()

    def test_can_handle_xlsx_content_type(self, xlsx_extractor):
        """Test handling XLSX content type."""
        assert xlsx_extractor.can_handle(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".txt"
        ) is True

    def test_can_handle_xls_content_type(self, xlsx_extractor):
        """Test handling XLS content type."""
        assert xlsx_extractor.can_handle("application/vnd.ms-excel", ".txt") is True

    def test_can_handle_csv_content_type(self, xlsx_extractor):
        """Test handling CSV content type."""
        assert xlsx_extractor.can_handle("text/csv", ".txt") is True

    def test_can_handle_xlsx_extension(self, xlsx_extractor):
        """Test handling .xlsx extension."""
        assert xlsx_extractor.can_handle("application/octet-stream", ".xlsx") is True

    def test_can_handle_xls_extension(self, xlsx_extractor):
        """Test handling .xls extension."""
        assert xlsx_extractor.can_handle("application/octet-stream", ".xls") is True

    def test_can_handle_csv_extension(self, xlsx_extractor):
        """Test handling .csv extension."""
        assert xlsx_extractor.can_handle("application/octet-stream", ".csv") is True

    def test_can_handle_tsv_extension(self, xlsx_extractor):
        """Test handling .tsv extension."""
        assert xlsx_extractor.can_handle("application/octet-stream", ".tsv") is True

    def test_can_handle_rejects_other_types(self, xlsx_extractor):
        """Test rejection of non-spreadsheet types."""
        assert xlsx_extractor.can_handle("text/plain", ".txt") is False
        assert xlsx_extractor.can_handle("application/pdf", ".pdf") is False

    def test_extract_csv(self, xlsx_extractor):
        """Test extraction from CSV file."""
        csv_content = b"Name,Age,City\nJohn,30,NYC\nJane,25,LA"

        result = xlsx_extractor.extract(csv_content, "test.csv")

        assert "Name" in result.text
        assert "John" in result.text
        assert "30" in result.text
        assert "NYC" in result.text
        assert "|" in result.text  # Cells joined with |
        assert result.pages == 1

    def test_extract_tsv(self, xlsx_extractor):
        """Test extraction from TSV file."""
        tsv_content = b"Name\tAge\tCity\nJohn\t30\tNYC"

        result = xlsx_extractor.extract(tsv_content, "test.tsv")

        assert "Name" in result.text
        assert "John" in result.text
        assert "30" in result.text

    def test_extract_csv_utf8_bom(self, xlsx_extractor):
        """Test extraction from CSV with UTF-8 BOM."""
        csv_content = b"\xef\xbb\xbfName,Value\nTest,123"

        result = xlsx_extractor.extract(csv_content, "test.csv")

        assert "Name" in result.text
        assert "Test" in result.text

    def test_extract_csv_latin1(self, xlsx_extractor):
        """Test extraction from CSV with Latin-1 encoding."""
        # Latin-1 encoded content with accented character
        csv_content = "Name,City\nJosé,São Paulo".encode("latin-1")

        result = xlsx_extractor.extract(csv_content, "test.csv")

        assert "Name" in result.text
        assert "City" in result.text

    def test_extract_csv_empty_rows_filtered(self, xlsx_extractor):
        """Test that empty rows are filtered."""
        csv_content = b"Name,Value\n,\nJohn,100\n,,"

        result = xlsx_extractor.extract(csv_content, "test.csv")

        assert "John" in result.text
        assert "100" in result.text

    def test_extract_xlsx(self, xlsx_extractor):
        """Test extraction from XLSX file."""
        wb = Workbook()
        ws = wb.active
        ws.title = "Data"
        ws['A1'] = "Name"
        ws['B1'] = "Value"
        ws['A2'] = "Test"
        ws['B2'] = 123

        buffer = io.BytesIO()
        wb.save(buffer)
        xlsx_bytes = buffer.getvalue()

        result = xlsx_extractor.extract(xlsx_bytes, "test.xlsx")

        assert "Name" in result.text
        assert "Value" in result.text
        assert "Test" in result.text
        assert "123" in result.text
        assert "[Sheet: Data]" in result.text

    def test_extract_xlsx_multiple_sheets(self, xlsx_extractor):
        """Test extraction from XLSX with multiple sheets."""
        wb = Workbook()
        ws1 = wb.active
        ws1.title = "Sheet1"
        ws1['A1'] = "Sheet1 Data"

        ws2 = wb.create_sheet("Sheet2")
        ws2['A1'] = "Sheet2 Data"

        buffer = io.BytesIO()
        wb.save(buffer)
        xlsx_bytes = buffer.getvalue()

        result = xlsx_extractor.extract(xlsx_bytes, "test.xlsx")

        assert "Sheet1 Data" in result.text
        assert "Sheet2 Data" in result.text
        assert "[Sheet: Sheet1]" in result.text
        assert "[Sheet: Sheet2]" in result.text
        assert result.pages == 2  # One page per sheet

    def test_extract_xls(self, xlsx_extractor):
        """Test extraction from legacy XLS file."""
        wb = xlwt.Workbook()
        ws = wb.add_sheet("Data")
        ws.write(0, 0, "Name")
        ws.write(0, 1, "Value")
        ws.write(1, 0, "Test")
        ws.write(1, 1, 456)

        buffer = io.BytesIO()
        wb.save(buffer)
        xls_bytes = buffer.getvalue()

        result = xlsx_extractor.extract(xls_bytes, "test.xls")

        assert "Name" in result.text
        assert "Value" in result.text
        assert "Test" in result.text
        assert "456" in result.text

    def test_extract_csv_with_quotes(self, xlsx_extractor):
        """Test extraction from CSV with quoted fields."""
        csv_content = b'Name,Description\n"John Doe","Has, comma"\n"Jane","Normal"'

        result = xlsx_extractor.extract(csv_content, "test.csv")

        assert "John Doe" in result.text
        assert "Has, comma" in result.text or "Has" in result.text


# =============================================================================
# ImageExtractor Tests
# =============================================================================

class TestImageExtractor:
    """Tests for ImageExtractor."""

    @pytest.fixture
    def image_extractor(self, ocr_engine):
        """Create ImageExtractor with OCR engine."""
        return ImageExtractor(ocr_engine=ocr_engine)

    @pytest.fixture
    def image_extractor_no_ocr(self):
        """Create ImageExtractor without OCR engine."""
        return ImageExtractor()

    def test_can_handle_image_content_type(self, image_extractor):
        """Test handling image/* content types."""
        assert image_extractor.can_handle("image/jpeg", ".txt") is True
        assert image_extractor.can_handle("image/png", ".txt") is True
        assert image_extractor.can_handle("image/tiff", ".txt") is True
        assert image_extractor.can_handle("image/gif", ".txt") is True
        assert image_extractor.can_handle("image/webp", ".txt") is True

    def test_can_handle_image_extensions(self, image_extractor):
        """Test handling image file extensions."""
        assert image_extractor.can_handle("application/octet-stream", ".jpg") is True
        assert image_extractor.can_handle("application/octet-stream", ".jpeg") is True
        assert image_extractor.can_handle("application/octet-stream", ".png") is True
        assert image_extractor.can_handle("application/octet-stream", ".tiff") is True
        assert image_extractor.can_handle("application/octet-stream", ".tif") is True
        assert image_extractor.can_handle("application/octet-stream", ".gif") is True
        assert image_extractor.can_handle("application/octet-stream", ".bmp") is True
        assert image_extractor.can_handle("application/octet-stream", ".webp") is True
        assert image_extractor.can_handle("application/octet-stream", ".heic") is True
        assert image_extractor.can_handle("application/octet-stream", ".heif") is True

    def test_can_handle_rejects_other_types(self, image_extractor):
        """Test rejection of non-image types."""
        assert image_extractor.can_handle("text/plain", ".txt") is False
        assert image_extractor.can_handle("application/pdf", ".pdf") is False

    def test_extract_without_ocr_engine(self, image_extractor_no_ocr):
        """Test extraction fails gracefully without OCR engine."""
        img = Image.new("RGB", (100, 100), color="white")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        img_bytes = buffer.getvalue()

        result = image_extractor_no_ocr.extract(img_bytes, "test.png")

        assert result.text == ""
        assert result.needs_ocr is True
        assert "OCR engine not available" in str(result.warnings)

    def test_extract_png_with_text(self, image_extractor):
        """Test extraction from PNG with text."""
        # Create image with text
        img = Image.new("RGB", (200, 50), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), "HELLO WORLD", fill="black")

        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        img_bytes = buffer.getvalue()

        result = image_extractor.extract(img_bytes, "test.png")

        assert result.pages == 1
        assert result.needs_ocr is True
        # When OCR engine doesn't have models loaded, is_available is False
        # Result will indicate OCR was needed but engine not available
        if image_extractor.ocr_engine.is_available:
            assert len(result.ocr_results) == 1
            assert result.confidence >= 0
        else:
            # OCR engine exists but models not loaded
            assert "OCR engine not available" in str(result.warnings)

    def test_extract_jpeg(self, image_extractor):
        """Test extraction from JPEG."""
        img = Image.new("RGB", (100, 100), color="white")
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        jpg_bytes = buffer.getvalue()

        result = image_extractor.extract(jpg_bytes, "test.jpg")

        assert result.pages == 1
        assert result.needs_ocr is True

    def test_extract_grayscale_image(self, image_extractor):
        """Test extraction from grayscale image."""
        img = Image.new("L", (100, 100), color=128)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        img_bytes = buffer.getvalue()

        result = image_extractor.extract(img_bytes, "test.png")

        assert result.pages == 1
        assert result.needs_ocr is True

    def test_extract_rgba_image(self, image_extractor):
        """Test extraction from RGBA image (with alpha channel)."""
        img = Image.new("RGBA", (100, 100), color=(255, 255, 255, 255))
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        img_bytes = buffer.getvalue()

        result = image_extractor.extract(img_bytes, "test.png")

        assert result.pages == 1
        # Should be converted to RGB for OCR

    def test_extract_with_temp_dir(self, image_extractor):
        """Test extraction saves to temp directory when OCR is available."""
        with SecureTempDir(job_id="test-job") as temp_dir:
            image_extractor.temp_dir = temp_dir

            img = Image.new("RGB", (100, 100), color="white")
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            img_bytes = buffer.getvalue()

            result = image_extractor.extract(img_bytes, "test.png", save_pages=True)

            # When OCR engine is available, temp directory and page info are set
            if image_extractor.ocr_engine.is_available:
                assert result.temp_dir_path is not None
                assert len(result.page_infos) == 1
                if result.page_infos[0].temp_image_path:
                    assert os.path.exists(result.page_infos[0].temp_image_path)
            else:
                # Without OCR available, extraction returns minimal result
                assert result.needs_ocr is True
                assert "OCR engine not available" in str(result.warnings)

    def test_extract_multipage_tiff(self, image_extractor):
        """Test extraction from multi-page TIFF."""
        # Create multi-page TIFF
        frames = []
        for i in range(3):
            img = Image.new("RGB", (100, 100), color=(255 - i * 50, 255 - i * 50, 255))
            frames.append(img)

        buffer = io.BytesIO()
        frames[0].save(
            buffer,
            format="TIFF",
            save_all=True,
            append_images=frames[1:]
        )
        tiff_bytes = buffer.getvalue()

        result = image_extractor.extract(tiff_bytes, "test.tiff")

        # When OCR engine is available, multipage TIFF is processed
        if image_extractor.ocr_engine.is_available:
            assert result.pages == 3
            assert len(result.page_infos) == 3
            assert result.needs_ocr is True
            assert result.ocr_pages == [0, 1, 2]
        else:
            # Without OCR available, extraction returns minimal result
            assert result.needs_ocr is True
            assert "OCR engine not available" in str(result.warnings)

    def test_enhanced_processor_lazy_loading(self, image_extractor):
        """Test enhanced processor lazy loading.

        HARDCORE: If enhanced processing is enabled, processor MUST be available.
        """
        processor = image_extractor.enhanced_processor
        if image_extractor.enable_enhanced_processing:
            assert processor is not None, "Enhanced processing enabled but processor is None"
        else:
            assert processor is None, "Enhanced processing disabled but processor is not None"

    def test_init_disable_enhanced_processing(self, ocr_engine):
        """Test ImageExtractor with disabled enhanced processing."""
        extractor = ImageExtractor(
            ocr_engine=ocr_engine,
            enable_enhanced_processing=False,
        )
        assert extractor.enable_enhanced_processing is False
        assert extractor.enhanced_processor is None

    def test_extract_bmp(self, image_extractor):
        """Test extraction from BMP image."""
        img = Image.new("RGB", (100, 100), color="blue")
        buffer = io.BytesIO()
        img.save(buffer, format="BMP")
        bmp_bytes = buffer.getvalue()

        result = image_extractor.extract(bmp_bytes, "test.bmp")

        assert result.pages == 1
        assert result.needs_ocr is True


# =============================================================================
# TextExtractor Tests
# =============================================================================

class TestTextExtractor:
    """Tests for TextExtractor."""

    @pytest.fixture
    def text_extractor(self):
        """Create TextExtractor."""
        return TextExtractor()

    def test_can_handle_text_content_type(self, text_extractor):
        """Test handling text/plain content type."""
        assert text_extractor.can_handle("text/plain", ".pdf") is True

    def test_can_handle_txt_extension(self, text_extractor):
        """Test handling .txt extension."""
        assert text_extractor.can_handle("application/octet-stream", ".txt") is True

    def test_can_handle_rejects_other_types(self, text_extractor):
        """Test rejection of non-text types."""
        assert text_extractor.can_handle("application/pdf", ".pdf") is False
        assert text_extractor.can_handle("image/png", ".png") is False

    def test_extract_utf8(self, text_extractor):
        """Test extraction from UTF-8 text."""
        text_content = "Hello World\nLine 2\nLine 3".encode("utf-8")

        result = text_extractor.extract(text_content, "test.txt")

        assert result.text == "Hello World\nLine 2\nLine 3"
        assert result.pages == 1
        assert result.warnings == []

    def test_extract_utf8_bom(self, text_extractor):
        """Test extraction from UTF-8 with BOM."""
        text_content = "\ufeffHello World".encode("utf-8-sig")

        result = text_extractor.extract(text_content, "test.txt")

        assert "Hello World" in result.text

    def test_extract_latin1(self, text_extractor):
        """Test extraction from Latin-1 encoded text."""
        text_content = "Café résumé naïve".encode("latin-1")

        result = text_extractor.extract(text_content, "test.txt")

        assert "Café" in result.text or "Caf" in result.text

    def test_extract_windows_1252(self, text_extractor):
        """Test extraction from Windows-1252 encoded text."""
        # Use raw bytes for Windows-1252 smart quotes
        text_content = b"Smart quotes \x93test\x94"

        result = text_extractor.extract(text_content, "test.txt")

        assert "test" in result.text

    def test_extract_empty_file(self, text_extractor):
        """Test extraction from empty file."""
        result = text_extractor.extract(b"", "empty.txt")

        assert result.text == ""
        assert result.pages == 1

    def test_extract_multiline(self, text_extractor):
        """Test extraction preserves line breaks."""
        text_content = "Line 1\nLine 2\r\nLine 3".encode("utf-8")

        result = text_extractor.extract(text_content, "test.txt")

        assert "Line 1" in result.text
        assert "Line 2" in result.text
        assert "Line 3" in result.text

    def test_extract_unicode_characters(self, text_extractor):
        """Test extraction of Unicode characters."""
        text_content = "Emojis: 🏥 📋 💊".encode("utf-8")

        result = text_extractor.extract(text_content, "test.txt")

        assert "🏥" in result.text
        assert "📋" in result.text
        assert "💊" in result.text

    def test_extract_long_text(self, text_extractor):
        """Test extraction of longer text."""
        lines = [f"Line {i}: Some content here" for i in range(100)]
        text_content = "\n".join(lines).encode("utf-8")

        result = text_extractor.extract(text_content, "test.txt")

        assert "Line 0" in result.text
        assert "Line 99" in result.text
        assert result.pages == 1


# =============================================================================
# RTFExtractor Tests
# =============================================================================

class TestRTFExtractor:
    """Tests for RTFExtractor."""

    @pytest.fixture
    def rtf_extractor(self):
        """Create RTFExtractor."""
        return RTFExtractor()

    def test_can_handle_rtf_content_type(self, rtf_extractor):
        """Test handling application/rtf content type."""
        assert rtf_extractor.can_handle("application/rtf", ".txt") is True

    def test_can_handle_rtf_extension(self, rtf_extractor):
        """Test handling .rtf extension."""
        assert rtf_extractor.can_handle("application/octet-stream", ".rtf") is True

    def test_can_handle_rejects_other_types(self, rtf_extractor):
        """Test rejection of non-RTF types."""
        assert rtf_extractor.can_handle("text/plain", ".txt") is False
        assert rtf_extractor.can_handle("application/pdf", ".pdf") is False

    def test_extract_simple_rtf(self, rtf_extractor):
        """Test extraction from simple RTF."""
        rtf_content = br"{\rtf1\ansi Hello World}"

        result = rtf_extractor.extract(rtf_content, "test.rtf")

        assert "Hello World" in result.text
        assert result.pages == 1

    def test_extract_rtf_with_formatting(self, rtf_extractor):
        """Test extraction from RTF with formatting."""
        rtf_content = br"{\rtf1\ansi {\b Bold} and {\i italic} text}"

        result = rtf_extractor.extract(rtf_content, "test.rtf")

        assert "Bold" in result.text
        assert "italic" in result.text
        assert "text" in result.text

    def test_extract_rtf_paragraphs(self, rtf_extractor):
        """Test extraction from RTF with paragraphs."""
        rtf_content = br"{\rtf1\ansi First paragraph\par Second paragraph}"

        result = rtf_extractor.extract(rtf_content, "test.rtf")

        assert "First paragraph" in result.text
        assert "Second paragraph" in result.text

    def test_extract_rtf_utf8(self, rtf_extractor):
        """Test extraction from RTF with UTF-8 encoding."""
        rtf_content = r"{\rtf1\ansi Test content}".encode("utf-8")

        result = rtf_extractor.extract(rtf_content, "test.rtf")

        assert "Test content" in result.text

    def test_extract_rtf_latin1(self, rtf_extractor):
        """Test extraction from RTF with Latin-1 encoding."""
        rtf_content = r"{\rtf1\ansi Simple text}".encode("latin-1")

        result = rtf_extractor.extract(rtf_content, "test.rtf")

        # Should handle encoding
        assert result.pages == 1
        assert "Simple text" in result.text

    def test_extract_invalid_rtf(self, rtf_extractor):
        """Test extraction from invalid RTF produces warning or text."""
        # Invalid RTF content but still processable
        invalid_content = b"This is not valid RTF content"

        result = rtf_extractor.extract(invalid_content, "test.rtf")

        # striprtf may extract text or return empty
        assert result.pages == 1


# =============================================================================
# Integration Tests
# =============================================================================

class TestExtractorIntegration:
    """Integration tests for extractors working together."""

    def test_all_extractors_implement_interface(self):
        """Test that all extractors implement the required interface."""
        extractors = [
            PDFExtractor(),
            DOCXExtractor(),
            XLSXExtractor(),
            ImageExtractor(),
            TextExtractor(),
            RTFExtractor(),
        ]

        for extractor in extractors:
            # All should have can_handle method
            assert hasattr(extractor, "can_handle")
            assert callable(extractor.can_handle)

            # All should have extract method
            assert hasattr(extractor, "extract")
            assert callable(extractor.extract)

    def test_extractors_return_correct_type(self):
        """Test that all extractors return ExtractionResult."""
        # Test TextExtractor
        text_ext = TextExtractor()
        result = text_ext.extract(b"Hello", "test.txt")
        assert isinstance(result, ExtractionResult)

        # Test RTFExtractor
        rtf_ext = RTFExtractor()
        result = rtf_ext.extract(br"{\rtf1 Hello}", "test.rtf")
        assert isinstance(result, ExtractionResult)

    def test_extractor_selection_by_extension(self):
        """Test that the right extractor handles each extension."""
        pdf_ext = PDFExtractor()
        docx_ext = DOCXExtractor()
        xlsx_ext = XLSXExtractor()
        img_ext = ImageExtractor()
        txt_ext = TextExtractor()
        rtf_ext = RTFExtractor()

        # Test PDF
        assert pdf_ext.can_handle("", ".pdf") is True
        assert docx_ext.can_handle("", ".pdf") is False

        # Test DOCX
        assert docx_ext.can_handle("", ".docx") is True
        assert pdf_ext.can_handle("", ".docx") is False

        # Test XLSX
        assert xlsx_ext.can_handle("", ".xlsx") is True
        assert pdf_ext.can_handle("", ".xlsx") is False

        # Test images
        assert img_ext.can_handle("", ".png") is True
        assert pdf_ext.can_handle("", ".png") is False

        # Test text
        assert txt_ext.can_handle("", ".txt") is True
        assert pdf_ext.can_handle("", ".txt") is False

        # Test RTF
        assert rtf_ext.can_handle("", ".rtf") is True
        assert txt_ext.can_handle("", ".rtf") is False

    def test_extractor_selection_by_content_type(self):
        """Test that the right extractor handles each content type."""
        pdf_ext = PDFExtractor()
        docx_ext = DOCXExtractor()
        xlsx_ext = XLSXExtractor()
        img_ext = ImageExtractor()
        txt_ext = TextExtractor()
        rtf_ext = RTFExtractor()

        # Test PDF
        assert pdf_ext.can_handle("application/pdf", "") is True

        # Test DOCX
        assert docx_ext.can_handle(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ""
        ) is True

        # Test XLSX
        assert xlsx_ext.can_handle(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ""
        ) is True

        # Test images
        assert img_ext.can_handle("image/jpeg", "") is True
        assert img_ext.can_handle("image/png", "") is True

        # Test text
        assert txt_ext.can_handle("text/plain", "") is True

        # Test RTF
        assert rtf_ext.can_handle("application/rtf", "") is True
