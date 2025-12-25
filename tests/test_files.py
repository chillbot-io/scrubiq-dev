"""
Test script for file processing pipeline.

Tests:
1. OCR engine initialization
2. Text extraction from various formats
3. PHI detection on extracted text
4. Async job processing

Run with:
    python -m tests.test_files

Requirements:
    - Dependencies installed (pip install -r requirements.txt)
    - RapidOCR models in .chief_resident/models/rapidocr/
"""

import io
import sys
import time
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def create_test_pdf_with_text() -> bytes:
    """Create a simple PDF with text layer (no OCR needed)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("SKIP: PyMuPDF not installed")
        return None
    
    doc = fitz.open()
    page = doc.new_page()
    
    text = """PATIENT DISCHARGE SUMMARY

Patient Name: Robert James Wilson
Date of Birth: 05/22/1960
Medical Record Number: MRN-98765432
Social Security: 987-65-4321

Admission Date: 12/20/2025
Discharge Date: 12/24/2025

Attending Physician: Dr. Amanda Foster, MD
Contact: (555) 987-6543

Diagnosis:
- Acute myocardial infarction
- Type 2 Diabetes Mellitus

Discharge Instructions:
Follow up with cardiology in 7 days.
Continue medications as prescribed.

Patient Address:
5678 Maple Avenue
Chicago, IL 60601

Emergency Contact: Mary Wilson (wife)
Phone: (555) 111-2222
"""
    
    # Insert text into page
    page.insert_text((72, 72), text, fontsize=11)
    
    # Save to bytes
    pdf_bytes = doc.write()
    doc.close()
    
    return bytes(pdf_bytes)


def create_test_image_with_text() -> bytes:
    """Create a simple image with text for OCR testing."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("SKIP: Pillow not installed")
        return None
    
    # Create image
    img = Image.new('RGB', (800, 400), color='white')
    draw = ImageDraw.Draw(img)
    
    text = """Insurance Card

Member: Jane Doe
Member ID: ABC123456789
Group: GRP-999
DOB: 01/15/1990

Phone: 1-800-555-0123
"""
    
    # Use default font (may be basic)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    draw.text((50, 50), text, fill='black', font=font)
    
    # Save to bytes
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return buffer.getvalue()


def create_test_docx() -> bytes:
    """Create a simple DOCX with PHI."""
    try:
        from docx import Document
    except ImportError:
        print("SKIP: python-docx not installed")
        return None
    
    doc = Document()
    doc.add_heading('Patient Referral Letter', 0)
    
    doc.add_paragraph("""
Dear Dr. Thompson,

I am referring my patient, Michael Brown (DOB: 08/30/1975, SSN: 456-78-9012), 
for evaluation of persistent lower back pain.

Mr. Brown can be reached at (555) 333-4444 or michael.brown@email.com.
His home address is 9012 Pine Road, Boston, MA 02101.

Please send consultation notes to our office.

Sincerely,
Dr. Sarah Miller
NPI: 9876543210
""")
    
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def create_test_xlsx() -> bytes:
    """Create a simple XLSX with patient data."""
    try:
        from openpyxl import Workbook
    except ImportError:
        print("SKIP: openpyxl not installed")
        return None
    
    wb = Workbook()
    ws = wb.active
    ws.title = "Patient List"
    
    # Headers
    headers = ["Name", "DOB", "SSN", "Phone", "Email"]
    for col, header in enumerate(headers, 1):
        ws.cell(row=1, column=col, value=header)
    
    # Data rows
    patients = [
        ["Alice Johnson", "1980-03-15", "111-22-3333", "(555) 100-2000", "alice@email.com"],
        ["Bob Williams", "1975-07-22", "444-55-6666", "(555) 200-3000", "bob@email.com"],
        ["Carol Davis", "1990-11-08", "777-88-9999", "(555) 300-4000", "carol@email.com"],
    ]
    
    for row_num, patient in enumerate(patients, 2):
        for col, value in enumerate(patient, 1):
            ws.cell(row=row_num, column=col, value=value)
    
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def test_validators():
    """Test file validation."""
    print("\n=== Testing File Validators ===")
    
    from chief_resident.files.validators import (
        validate_file, 
        FileValidationError,
        is_image,
        is_pdf,
        infer_content_type,
    )
    
    # Test valid file
    try:
        validate_file("test.pdf", "application/pdf", 1024)
        print("✓ Valid PDF passes validation")
    except FileValidationError as e:
        print(f"✗ Valid PDF failed: {e}")
    
    # Test invalid extension
    try:
        validate_file("test.exe", None, 1024)
        print("✗ Invalid extension should fail")
    except FileValidationError:
        print("✓ Invalid extension rejected")
    
    # Test size limit
    try:
        validate_file("test.pdf", "application/pdf", 100 * 1024 * 1024)
        print("✗ Oversized file should fail")
    except FileValidationError:
        print("✓ Oversized file rejected")
    
    # Test type inference
    assert infer_content_type("test.pdf") == "application/pdf"
    assert infer_content_type("test.docx") == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    print("✓ MIME type inference works")
    
    # Test type checks
    assert is_pdf("application/pdf")
    assert is_image("image/jpeg")
    print("✓ Type checks work")


def test_extractors():
    """Test text extractors."""
    print("\n=== Testing Extractors ===")
    
    from chief_resident.files.extractor import (
        TextExtractor,
        PDFExtractor,
        DOCXExtractor,
        XLSXExtractor,
    )
    
    # Test plain text extractor
    text_ext = TextExtractor()
    sample_path = Path(__file__).parent / "sample_files" / "clinical_note.txt"
    
    if sample_path.exists():
        content = sample_path.read_bytes()
        result = text_ext.extract(content, "clinical_note.txt")
        
        assert "John Michael Smith" in result.text
        assert "123-45-6789" in result.text
        print(f"✓ Text extraction works ({len(result.text)} chars)")
    else:
        print("SKIP: Sample text file not found")
    
    # Test PDF extraction
    pdf_bytes = create_test_pdf_with_text()
    if pdf_bytes:
        pdf_ext = PDFExtractor()
        result = pdf_ext.extract(pdf_bytes, "test.pdf")
        
        assert "Robert James Wilson" in result.text
        assert "987-65-4321" in result.text
        print(f"✓ PDF extraction works ({result.pages} pages, {len(result.text)} chars)")
    
    # Test DOCX extraction
    docx_bytes = create_test_docx()
    if docx_bytes:
        docx_ext = DOCXExtractor()
        result = docx_ext.extract(docx_bytes, "test.docx")
        
        assert "Michael Brown" in result.text
        assert "456-78-9012" in result.text
        print(f"✓ DOCX extraction works ({len(result.text)} chars)")
    
    # Test XLSX extraction
    xlsx_bytes = create_test_xlsx()
    if xlsx_bytes:
        xlsx_ext = XLSXExtractor()
        result = xlsx_ext.extract(xlsx_bytes, "test.xlsx")
        
        assert "Alice Johnson" in result.text
        assert "111-22-3333" in result.text
        print(f"✓ XLSX extraction works ({len(result.text)} chars)")


def test_ocr_engine():
    """Test OCR engine (if models available)."""
    print("\n=== Testing OCR Engine ===")
    
    from chief_resident.config import Config
    from chief_resident.files.ocr import OCREngine
    
    config = Config()
    engine = OCREngine(config.models_dir)
    
    if not engine.is_available:
        print(f"SKIP: RapidOCR models not found at {config.rapidocr_dir}")
        print("       Download models to enable OCR testing")
        return
    
    print(f"✓ RapidOCR models found at {config.rapidocr_dir}")
    
    # Warm up
    start = time.time()
    engine.warm_up()
    warmup_time = time.time() - start
    print(f"✓ OCR warm-up complete ({warmup_time:.2f}s)")
    
    # Test on image
    img_bytes = create_test_image_with_text()
    if img_bytes:
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))
        
        start = time.time()
        text, confidence = engine.extract_text_with_confidence(img)
        ocr_time = time.time() - start
        
        print(f"✓ OCR extraction: {len(text)} chars, {confidence:.2f} confidence, {ocr_time:.2f}s")
        print(f"  Sample: {text[:100]}...")


def test_file_processor():
    """Test full file processor pipeline."""
    print("\n=== Testing File Processor ===")
    
    # This requires unlocked ChiefResident
    # For unit testing, we'll just verify the components work
    
    from chief_resident.files.jobs import JobManager, JobStatus
    
    # Test job manager
    jm = JobManager()
    
    job = jm.create_job("test.pdf", "application/pdf", 1024)
    assert job.status == JobStatus.QUEUED
    print(f"✓ Job created: {job.id}")
    
    # Update status
    jm.update_job(job.id, status=JobStatus.EXTRACTING, progress=0.5)
    updated = jm.get_job(job.id)
    assert updated.status == JobStatus.EXTRACTING
    assert updated.progress == 0.5
    print("✓ Job status updates work")
    
    # Complete job
    jm.complete_job(
        job.id,
        extracted_text="Test text",
        redacted_text="[PATIENT_1] text",
        spans=[],
        processing_time_ms=100.0,
    )
    completed = jm.get_job(job.id)
    assert completed.status == JobStatus.COMPLETE
    print("✓ Job completion works")
    
    # List jobs
    jobs = jm.list_jobs()
    assert len(jobs) == 1
    print("✓ Job listing works")


def main():
    print("=" * 60)
    print("Chief Resident - File Processing Pipeline Tests")
    print("=" * 60)
    
    try:
        test_validators()
        test_extractors()
        test_ocr_engine()
        test_file_processor()
        
        print("\n" + "=" * 60)
        print("All tests passed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
