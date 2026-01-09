#!/usr/bin/env python3
"""
Generate test fixture samples for image protection tests.

Run: python tests/fixtures/generate_samples.py
"""

import os
import io
import struct
import zipfile
from pathlib import Path

# PIL for image generation
from PIL import Image, PngImagePlugin
import piexif

# Barcode generation
import qrcode
import barcode
from barcode.writer import ImageWriter

# Document generation
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from docx import Document
from docx.shared import Inches
from openpyxl import Workbook

# Base paths
FIXTURES_DIR = Path(__file__).parent
IMAGES_DIR = FIXTURES_DIR / "images"
METADATA_DIR = FIXTURES_DIR / "metadata"


def ensure_dirs():
    """Create all necessary directories."""
    for subdir in ["faces", "signatures", "barcodes", "clean", "mixed"]:
        (IMAGES_DIR / subdir).mkdir(parents=True, exist_ok=True)
    for subdir in ["jpeg", "png", "pdf", "office"]:
        (METADATA_DIR / subdir).mkdir(parents=True, exist_ok=True)


# =============================================================================
# METADATA SAMPLES
# =============================================================================

def create_jpeg_with_exif():
    """Create JPEG with full EXIF metadata including GPS and thumbnail."""
    print("Creating JPEG with EXIF metadata...")

    # Create a simple image
    img = Image.new('RGB', (800, 600), color=(100, 150, 200))

    # Create EXIF data
    zeroth_ifd = {
        piexif.ImageIFD.Make: "Test Camera Corp",
        piexif.ImageIFD.Model: "PHI-Leak-9000",
        piexif.ImageIFD.Software: "TestSuite 1.0",
        piexif.ImageIFD.Artist: "John Doe PHI Artist",  # PHI!
        piexif.ImageIFD.Copyright: "Confidential Medical 2024",
    }

    exif_ifd = {
        piexif.ExifIFD.DateTimeOriginal: "2024:06:15 14:30:00",
        piexif.ExifIFD.DateTimeDigitized: "2024:06:15 14:30:00",
        piexif.ExifIFD.UserComment: b"Patient visit photo - Room 401",  # PHI!
    }

    # GPS coordinates (PHI - location!)
    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: "N",
        piexif.GPSIFD.GPSLatitude: ((40, 1), (44, 1), (55, 1)),  # ~40.748°N
        piexif.GPSIFD.GPSLongitudeRef: "W",
        piexif.GPSIFD.GPSLongitude: ((73, 1), (59, 1), (8, 1)),   # ~73.985°W
        piexif.GPSIFD.GPSAltitude: (10, 1),
        piexif.GPSIFD.GPSAltitudeRef: 0,
    }

    exif_dict = {
        "0th": zeroth_ifd,
        "Exif": exif_ifd,
        "GPS": gps_ifd,
        "1st": {},
        "thumbnail": None
    }

    # Create thumbnail (CRITICAL - can leak unredacted original!)
    thumb = img.copy()
    thumb.thumbnail((160, 120))
    thumb_io = io.BytesIO()
    thumb.save(thumb_io, format='JPEG', quality=75)
    exif_dict["thumbnail"] = thumb_io.getvalue()
    exif_dict["1st"] = {
        piexif.ImageIFD.Compression: 6,  # JPEG compression
    }

    exif_bytes = piexif.dump(exif_dict)

    # Save with EXIF
    output_path = METADATA_DIR / "jpeg" / "with_exif_gps_thumbnail.jpg"
    img.save(output_path, "JPEG", exif=exif_bytes, quality=95)
    print(f"  Created: {output_path}")

    # Create one with just GPS (no thumbnail)
    exif_dict["thumbnail"] = None
    exif_dict["1st"] = {}
    exif_bytes = piexif.dump(exif_dict)
    output_path = METADATA_DIR / "jpeg" / "with_exif_gps_only.jpg"
    img.save(output_path, "JPEG", exif=exif_bytes, quality=95)
    print(f"  Created: {output_path}")

    # Create one with camera info only (no GPS)
    del exif_dict["GPS"]
    exif_dict["GPS"] = {}
    exif_bytes = piexif.dump(exif_dict)
    output_path = METADATA_DIR / "jpeg" / "with_exif_camera_only.jpg"
    img.save(output_path, "JPEG", exif=exif_bytes, quality=95)
    print(f"  Created: {output_path}")


def create_jpeg_clean():
    """Create JPEG without any metadata."""
    print("Creating clean JPEG (no metadata)...")

    img = Image.new('RGB', (640, 480), color=(200, 200, 200))
    output_path = METADATA_DIR / "jpeg" / "clean_no_metadata.jpg"

    # Save without EXIF
    img.save(output_path, "JPEG", quality=90)
    print(f"  Created: {output_path}")


def create_png_with_text_chunks():
    """Create PNG with text metadata chunks."""
    print("Creating PNG with text chunks...")

    img = Image.new('RGB', (640, 480), color=(150, 200, 150))

    # Add text chunks (PNG metadata)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Title", "Patient X-Ray Results")
    meta.add_text("Author", "Dr. Jane Smith, MD")  # PHI!
    meta.add_text("Description", "Chest X-ray taken 2024-06-15 for patient MRN 12345")  # PHI!
    meta.add_text("Software", "MedicalImaging Pro 3.0")
    meta.add_text("Creation Time", "2024-06-15T14:30:00")
    meta.add_text("Comment", "Room 401, Building A, Memorial Hospital")  # PHI!

    output_path = METADATA_DIR / "png" / "with_text_chunks.png"
    img.save(output_path, "PNG", pnginfo=meta)
    print(f"  Created: {output_path}")

    # Clean PNG
    img2 = Image.new('RGB', (640, 480), color=(180, 180, 220))
    output_path = METADATA_DIR / "png" / "clean_no_chunks.png"
    img2.save(output_path, "PNG")
    print(f"  Created: {output_path}")


def create_pdf_with_metadata():
    """Create PDF with document metadata."""
    print("Creating PDF with metadata...")

    output_path = METADATA_DIR / "pdf" / "with_metadata.pdf"

    c = canvas.Canvas(str(output_path), pagesize=letter)

    # Set metadata (PHI!)
    c.setAuthor("Dr. John Smith, MD - Cardiology")
    c.setTitle("Patient Medical Records - Confidential")
    c.setSubject("Annual Physical Examination Results")
    c.setCreator("HospitalEMR System v4.2")
    c.setProducer("Medical Records Department")
    c.setKeywords("patient, medical, confidential, PHI, HIPAA")

    # Add some content
    c.drawString(100, 750, "CONFIDENTIAL MEDICAL DOCUMENT")
    c.drawString(100, 700, "This is a test PDF with metadata.")
    c.drawString(100, 650, "The metadata should be stripped for PHI protection.")

    c.save()
    print(f"  Created: {output_path}")

    # Create clean PDF
    output_path = METADATA_DIR / "pdf" / "minimal_metadata.pdf"
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.drawString(100, 750, "Clean PDF with minimal metadata")
    c.save()
    print(f"  Created: {output_path}")


def create_office_docs():
    """Create DOCX and XLSX with metadata."""
    print("Creating Office documents with metadata...")

    # DOCX
    doc = Document()
    doc.add_heading('Medical Report', 0)
    doc.add_paragraph('This is a test document with metadata.')

    # Set core properties (metadata)
    doc.core_properties.author = "Dr. Sarah Johnson, Oncology"
    doc.core_properties.title = "Patient Treatment Plan - CONFIDENTIAL"
    doc.core_properties.subject = "Chemotherapy Protocol Review"
    doc.core_properties.keywords = "patient, cancer, treatment, PHI"
    doc.core_properties.comments = "For internal use only - Patient ID 78901"
    doc.core_properties.category = "Medical Records"

    output_path = METADATA_DIR / "office" / "with_metadata.docx"
    doc.save(output_path)
    print(f"  Created: {output_path}")

    # XLSX
    wb = Workbook()
    ws = wb.active
    ws.title = "Patient Data"
    ws['A1'] = "Test Spreadsheet"
    ws['A2'] = "With metadata"

    wb.properties.creator = "Medical Records System"
    wb.properties.title = "Patient Lab Results Summary"
    wb.properties.subject = "Blood Work Analysis"
    wb.properties.keywords = "lab, results, patient, PHI"
    wb.properties.description = "Contains patient lab values - MRN 45678"

    output_path = METADATA_DIR / "office" / "with_metadata.xlsx"
    wb.save(output_path)
    print(f"  Created: {output_path}")


def create_corrupted_samples():
    """Create corrupted/edge case files."""
    print("Creating edge case files...")

    # Empty file
    output_path = METADATA_DIR / "jpeg" / "empty_file.jpg"
    output_path.write_bytes(b"")
    print(f"  Created: {output_path}")

    # Truncated JPEG (valid header, truncated body)
    img = Image.new('RGB', (100, 100), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    truncated = buf.getvalue()[:len(buf.getvalue()) // 2]
    output_path = METADATA_DIR / "jpeg" / "truncated.jpg"
    output_path.write_bytes(truncated)
    print(f"  Created: {output_path}")

    # Invalid magic bytes
    output_path = METADATA_DIR / "jpeg" / "invalid_magic.jpg"
    output_path.write_bytes(b"NOT_A_JPEG_FILE_JUST_TEXT")
    print(f"  Created: {output_path}")


# =============================================================================
# BARCODE SAMPLES
# =============================================================================

def create_qr_codes():
    """Create QR code images."""
    print("Creating QR code samples...")

    # QR with URL - save as grayscale PNG for pyzbar compatibility
    qr = qrcode.QRCode(version=1, box_size=10, border=4, error_correction=qrcode.constants.ERROR_CORRECT_L)
    qr.add_data("https://hospital.example.com/patient/12345")
    qr.make(fit=True)
    # Create white background, paste QR code on it
    qr_img = qr.make_image(fill_color="black", back_color="white")
    # Convert to proper grayscale
    pil_img = Image.new('L', qr_img.size, 255)  # White background
    qr_pil = qr_img.get_image().convert('L')
    pil_img.paste(qr_pil, (0, 0))
    output_path = IMAGES_DIR / "barcodes" / "qr_url.png"
    pil_img.save(output_path)
    print(f"  Created: {output_path} (mode: {pil_img.mode}, size: {pil_img.size})")

    # QR with text data (simulating patient info)
    qr2 = qrcode.QRCode(version=2, box_size=8, border=4, error_correction=qrcode.constants.ERROR_CORRECT_L)
    qr2.add_data("MRN:12345678|DOB:1990-01-15|NAME:John Doe")
    qr2.make(fit=True)
    qr_img2 = qr2.make_image(fill_color="black", back_color="white")
    pil_img2 = Image.new('L', qr_img2.size, 255)
    qr_pil2 = qr_img2.get_image().convert('L')
    pil_img2.paste(qr_pil2, (0, 0))
    output_path = IMAGES_DIR / "barcodes" / "qr_patient_data.png"
    pil_img2.save(output_path)
    print(f"  Created: {output_path} (mode: {pil_img2.mode}, size: {pil_img2.size})")

    # Large QR
    qr3 = qrcode.QRCode(version=5, box_size=6, border=4, error_correction=qrcode.constants.ERROR_CORRECT_L)
    qr3.add_data("A" * 500)  # Lots of data
    qr3.make(fit=True)
    qr_img3 = qr3.make_image(fill_color="black", back_color="white")
    pil_img3 = Image.new('L', qr_img3.size, 255)
    qr_pil3 = qr_img3.get_image().convert('L')
    pil_img3.paste(qr_pil3, (0, 0))
    output_path = IMAGES_DIR / "barcodes" / "qr_large.png"
    pil_img3.save(output_path)
    print(f"  Created: {output_path} (mode: {pil_img3.mode}, size: {pil_img3.size})")


def create_linear_barcodes():
    """Create linear barcode images."""
    print("Creating linear barcode samples...")

    # Code128
    code128 = barcode.get_barcode_class('code128')
    bc = code128("ABC-12345-XYZ", writer=ImageWriter())
    output_path = IMAGES_DIR / "barcodes" / "code128"
    bc.save(str(output_path))  # Adds .png automatically
    print(f"  Created: {output_path}.png")

    # EAN-13
    ean = barcode.get_barcode_class('ean13')
    bc = ean("5901234123457", writer=ImageWriter())
    output_path = IMAGES_DIR / "barcodes" / "ean13"
    bc.save(str(output_path))
    print(f"  Created: {output_path}.png")

    # Code39
    code39 = barcode.get_barcode_class('code39')
    bc = code39("PATIENT001", writer=ImageWriter())
    output_path = IMAGES_DIR / "barcodes" / "code39"
    bc.save(str(output_path))
    print(f"  Created: {output_path}.png")


def create_barcode_in_document():
    """Create image with barcode embedded in document-like context."""
    print("Creating barcode in document context...")

    # Create a document-like image with barcode
    doc_img = Image.new('RGB', (800, 1000), color=(255, 255, 255))

    # Add a QR code to it
    qr = qrcode.QRCode(version=1, box_size=5, border=2)
    qr.add_data("PATIENT-ID-98765")
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white")

    # Convert to PIL Image and ensure RGB mode for pasting
    qr_pil = qr_img.get_image().convert('RGB')

    # Paste QR in corner
    doc_img.paste(qr_pil, (600, 50))

    output_path = IMAGES_DIR / "barcodes" / "barcode_in_document.png"
    doc_img.save(output_path)
    print(f"  Created: {output_path}")


# =============================================================================
# CLEAN/NEGATIVE TEST IMAGES
# =============================================================================

def create_clean_images():
    """Create images guaranteed to have no PHI (negative tests)."""
    print("Creating clean test images...")

    # Solid color
    img = Image.new('RGB', (640, 480), color=(100, 100, 100))
    output_path = IMAGES_DIR / "clean" / "solid_gray.png"
    img.save(output_path)
    print(f"  Created: {output_path}")

    # Gradient
    img = Image.new('RGB', (640, 480))
    for x in range(640):
        for y in range(480):
            img.putpixel((x, y), (x % 256, y % 256, (x + y) % 256))
    output_path = IMAGES_DIR / "clean" / "gradient.png"
    img.save(output_path)
    print(f"  Created: {output_path}")

    # White document (blank paper)
    img = Image.new('RGB', (800, 1000), color=(252, 252, 250))
    output_path = IMAGES_DIR / "clean" / "blank_document.png"
    img.save(output_path)
    print(f"  Created: {output_path}")

    # Landscape photo (nature - no faces)
    img = Image.new('RGB', (1024, 768), color=(135, 206, 235))  # Sky blue
    # Add green rectangle for "ground"
    for x in range(1024):
        for y in range(500, 768):
            img.putpixel((x, y), (34, 139, 34))  # Forest green
    output_path = IMAGES_DIR / "clean" / "landscape.png"
    img.save(output_path)
    print(f"  Created: {output_path}")


# =============================================================================
# PLACEHOLDER SAMPLES (for user to replace)
# =============================================================================

def create_placeholder_faces():
    """Create placeholder images for face samples."""
    print("Creating face sample placeholders...")
    print("  NOTE: Replace these with real face images for actual testing!")

    # Create placeholder with instructions
    img = Image.new('RGB', (640, 480), color=(200, 200, 255))
    output_path = IMAGES_DIR / "faces" / "PLACEHOLDER_single_face.png"
    img.save(output_path)

    img = Image.new('RGB', (800, 600), color=(200, 255, 200))
    output_path = IMAGES_DIR / "faces" / "PLACEHOLDER_multiple_faces.png"
    img.save(output_path)

    img = Image.new('RGB', (640, 480), color=(255, 200, 200))
    output_path = IMAGES_DIR / "faces" / "PLACEHOLDER_partial_face.png"
    img.save(output_path)

    # Create README
    readme = IMAGES_DIR / "faces" / "README.txt"
    readme.write_text("""FACE DETECTION TEST SAMPLES
===========================

Replace these PLACEHOLDER_*.png files with real images containing faces:

1. single_face.jpg - One clear face, front-facing
2. multiple_faces.jpg - 2-5 people in frame
3. partial_face.jpg - Face partially cropped at edge
4. small_faces.jpg - Faces that are small/distant in frame
5. side_profile.jpg - Face from the side

Good sources for test images (CC0/Public Domain):
- https://unsplash.com (search "portrait")
- https://www.pexels.com
- https://pixabay.com

After adding real images, delete the PLACEHOLDER_*.png files.
""")
    print(f"  Created placeholders and README in {IMAGES_DIR / 'faces'}")


def create_placeholder_signatures():
    """Create placeholder images for signature samples."""
    print("Creating signature sample placeholders...")
    print("  NOTE: Replace these with real signature images for actual testing!")

    # Create simple signature-like scribble
    img = Image.new('RGB', (400, 150), color=(255, 255, 255))
    # Draw a simple squiggle (not realistic but placeholder)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    draw.line([(50, 75), (100, 50), (150, 90), (200, 60), (250, 80), (300, 70), (350, 75)],
              fill=(0, 0, 128), width=3)
    output_path = IMAGES_DIR / "signatures" / "synthetic_signature_1.png"
    img.save(output_path)

    # Another variation
    img2 = Image.new('RGB', (400, 150), color=(255, 255, 255))
    draw2 = ImageDraw.Draw(img2)
    draw2.line([(30, 100), (80, 40), (130, 110), (180, 30), (230, 90), (280, 50), (330, 80), (380, 60)],
               fill=(0, 0, 100), width=2)
    output_path = IMAGES_DIR / "signatures" / "synthetic_signature_2.png"
    img2.save(output_path)

    # Signature on document
    doc = Image.new('RGB', (800, 400), color=(255, 255, 255))
    draw_doc = ImageDraw.Draw(doc)
    draw_doc.text((50, 50), "Patient Consent Form", fill=(0, 0, 0))
    draw_doc.text((50, 100), "I hereby consent to treatment...", fill=(0, 0, 0))
    draw_doc.line([(50, 300), (350, 300)], fill=(0, 0, 0), width=1)  # Signature line
    draw_doc.text((50, 310), "Patient Signature", fill=(128, 128, 128))
    # Add squiggle on line
    draw_doc.line([(60, 290), (110, 260), (160, 295), (210, 265), (260, 285), (310, 270)],
                  fill=(0, 0, 128), width=2)
    output_path = IMAGES_DIR / "signatures" / "signature_on_form.png"
    doc.save(output_path)

    readme = IMAGES_DIR / "signatures" / "README.txt"
    readme.write_text("""SIGNATURE DETECTION TEST SAMPLES
=================================

The synthetic signatures may work but real ones are better.
Add real signature samples:

1. Clear cursive signature on white background
2. Signature on a form/document
3. Multiple signatures on one page
4. Faded/light signature

For testing, you can sign your own name on paper and photograph it.
""")
    print(f"  Created synthetic signatures and README in {IMAGES_DIR / 'signatures'}")


def create_mixed_samples():
    """Create placeholder for mixed PHI samples."""
    print("Creating mixed sample placeholders...")

    # Create a document with barcode (face placeholder)
    doc = Image.new('RGB', (800, 1000), color=(255, 255, 255))

    # Add QR code
    qr = qrcode.QRCode(version=1, box_size=4, border=2)
    qr.add_data("ID-BADGE-12345")
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white")
    qr_pil = qr_img.get_image().convert('RGB')
    doc.paste(qr_pil, (650, 50))

    # Placeholder for face area
    draw = ImageDraw.Draw(doc)
    draw.rectangle([(50, 100), (250, 350)], outline=(128, 128, 128), width=2)
    draw.text((100, 200), "FACE\nHERE", fill=(128, 128, 128))

    # Placeholder for signature
    draw.line([(50, 800), (350, 800)], fill=(0, 0, 0), width=1)
    draw.text((50, 810), "Signature", fill=(128, 128, 128))
    draw.line([(60, 790), (110, 760), (160, 785), (210, 765), (260, 780)],
              fill=(0, 0, 128), width=2)

    output_path = IMAGES_DIR / "mixed" / "id_badge_template.png"
    doc.save(output_path)

    readme = IMAGES_DIR / "mixed" / "README.txt"
    readme.write_text("""MIXED PHI TEST SAMPLES
======================

These samples should contain multiple PHI types:

1. ID badge - Face photo + barcode
2. Driver's license - Face + PDF417 barcode + signature
3. Medical form - Signature + potentially barcodes

Replace id_badge_template.png with a real photo of an ID badge
(can be a fake/sample badge, not real patient data).
""")
    print(f"  Created mixed sample template in {IMAGES_DIR / 'mixed'}")


# Need PIL ImageDraw for signatures
from PIL import ImageDraw


def main():
    """Generate all test fixtures."""
    print("=" * 60)
    print("GENERATING TEST FIXTURES FOR IMAGE PROTECTION")
    print("=" * 60)

    ensure_dirs()

    print("\n--- METADATA SAMPLES ---")
    create_jpeg_with_exif()
    create_jpeg_clean()
    create_png_with_text_chunks()
    create_pdf_with_metadata()
    create_office_docs()
    create_corrupted_samples()

    print("\n--- BARCODE SAMPLES ---")
    create_qr_codes()
    create_linear_barcodes()
    create_barcode_in_document()

    print("\n--- CLEAN/NEGATIVE SAMPLES ---")
    create_clean_images()

    print("\n--- FACE SAMPLES (placeholders) ---")
    create_placeholder_faces()

    print("\n--- SIGNATURE SAMPLES (synthetic) ---")
    create_placeholder_signatures()

    print("\n--- MIXED SAMPLES (templates) ---")
    create_mixed_samples()

    print("\n" + "=" * 60)
    print("DONE! Generated samples in:")
    print(f"  {METADATA_DIR}")
    print(f"  {IMAGES_DIR}")
    print("\nNEXT STEPS:")
    print("1. Add real face images to tests/fixtures/images/faces/")
    print("2. Optionally add real signatures to tests/fixtures/images/signatures/")
    print("3. Run tests!")
    print("=" * 60)


if __name__ == "__main__":
    main()
