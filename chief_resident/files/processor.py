"""
File processor orchestrating extraction → metadata stripping → face detection → OCR → PHI detection.

Coordinates all file processing stages and updates job status.

Processing Order (Critical for Security):
1. Validate file type and size
2. Strip ALL metadata (including thumbnails that may contain unredacted faces)
3. Detect and redact faces (for images)
4. Extract text (with OCR if needed)
5. Run PHI detection on text
6. Store results

The order matters:
- Metadata must be stripped BEFORE face detection because EXIF thumbnails
  may contain the original unredacted image
- Face redaction must happen BEFORE OCR so any text in face regions is also removed
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

from .ocr import OCREngine
from .extractor import (
    ExtractionResult,
    BaseExtractor,
    PDFExtractor,
    DOCXExtractor,
    XLSXExtractor,
    ImageExtractor,
    TextExtractor,
    RTFExtractor,
)
from .validators import infer_content_type
from .jobs import FileJob, JobStatus, JobManager

if TYPE_CHECKING:
    from ..core import ChiefResident
    from ..types import Span

logger = logging.getLogger(__name__)


# Image MIME types that should have face detection applied
IMAGE_MIME_TYPES = {
    'image/jpeg',
    'image/png',
    'image/tiff',
    'image/webp',
    'image/gif',
    'image/bmp',
}


class FileProcessor:
    """
    Orchestrates file processing pipeline.
    
    Flow:
    1. Validate file
    2. Create job
    3. Strip metadata (all files)
    4. Detect/redact faces (images only)
    5. Extract text (with OCR if needed)
    6. Run PHI detection
    7. Store results
    
    Processing runs in a thread pool to avoid blocking.
    """
    
    def __init__(
        self,
        chief_resident: "ChiefResident",
        ocr_engine: Optional[OCREngine] = None,
        max_workers: int = 2,
        enable_face_detection: bool = True,
        enable_metadata_stripping: bool = True,
        face_redaction_method: str = "blur",
    ):
        """
        Initialize file processor.
        
        Args:
            chief_resident: Main CR instance for PHI detection
            ocr_engine: OCR engine (created if not provided)
            max_workers: Max concurrent file processing tasks
            enable_face_detection: Whether to detect and redact faces
            enable_metadata_stripping: Whether to strip file metadata
            face_redaction_method: "blur", "pixelate", or "fill"
        """
        self.cr = chief_resident
        self.job_manager = JobManager()
        
        # Feature flags
        self.enable_face_detection = enable_face_detection
        self.enable_metadata_stripping = enable_metadata_stripping
        self.face_redaction_method = face_redaction_method
        
        # OCR engine
        if ocr_engine:
            self.ocr_engine = ocr_engine
        else:
            self.ocr_engine = OCREngine(chief_resident.config.models_dir)
        
        # Metadata stripper (lazy loaded)
        self._metadata_stripper = None
        
        # Face protector (lazy loaded)
        self._face_protector = None
        
        # Thread pool for background processing
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        
        # Initialize extractors with OCR support
        self._extractors: List[BaseExtractor] = [
            PDFExtractor(self.ocr_engine),
            DOCXExtractor(),
            XLSXExtractor(),
            ImageExtractor(self.ocr_engine),
            TextExtractor(),
            RTFExtractor(),
        ]
    
    @property
    def metadata_stripper(self):
        """Lazy load metadata stripper."""
        if self._metadata_stripper is None and self.enable_metadata_stripping:
            try:
                from ..image_protection import MetadataStripper
                self._metadata_stripper = MetadataStripper()
                logger.info("Metadata stripper initialized")
            except ImportError as e:
                logger.warning(f"Metadata stripping unavailable: {e}")
                self.enable_metadata_stripping = False
        return self._metadata_stripper
    
    @property
    def face_protector(self):
        """Lazy load face protector."""
        if self._face_protector is None and self.enable_face_detection:
            try:
                from ..image_protection import FaceProtector
                self._face_protector = FaceProtector(
                    models_dir=self.cr.config.models_dir,
                    method=self.face_redaction_method,
                )
                if not self._face_protector.is_available:
                    logger.warning("Face detection models not found, feature disabled")
                    self.enable_face_detection = False
                    self._face_protector = None
                else:
                    logger.info("Face protector initialized")
            except ImportError as e:
                logger.warning(f"Face detection unavailable: {e}")
                self.enable_face_detection = False
        return self._face_protector
    
    def get_extractor(
        self, 
        content_type: str, 
        filename: str,
    ) -> Optional[BaseExtractor]:
        """
        Get appropriate extractor for file type.
        
        Args:
            content_type: MIME type
            filename: Filename (for extension detection)
            
        Returns:
            Matching extractor, or None if unsupported
        """
        ext = Path(filename).suffix.lower()
        
        for extractor in self._extractors:
            if extractor.can_handle(content_type, ext):
                return extractor
        
        return None
    
    def process_file(
        self,
        content: bytes,
        filename: str,
        content_type: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> FileJob:
        """
        Process a file synchronously.
        
        For async processing, use process_file_async.
        
        Args:
            content: File bytes
            filename: Original filename
            content_type: MIME type (inferred if not provided)
            conversation_id: Optional conversation to link to
            
        Returns:
            Completed FileJob with results
        """
        # Infer content type if needed
        if not content_type:
            content_type = infer_content_type(filename) or "application/octet-stream"
        
        # Create job
        job = self.job_manager.create_job(
            filename=filename,
            content_type=content_type,
            size_bytes=len(content),
            conversation_id=conversation_id,
        )
        
        # Process
        self._process_job(job, content)
        
        return job
    
    def process_file_async(
        self,
        content: bytes,
        filename: str,
        content_type: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> FileJob:
        """
        Start async file processing.
        
        Returns immediately with job ID. Poll job status for updates.
        
        Args:
            content: File bytes
            filename: Original filename
            content_type: MIME type (inferred if not provided)
            conversation_id: Optional conversation to link to
            
        Returns:
            FileJob (check status for progress)
        """
        # Infer content type if needed
        if not content_type:
            content_type = infer_content_type(filename) or "application/octet-stream"
        
        # Create job
        job = self.job_manager.create_job(
            filename=filename,
            content_type=content_type,
            size_bytes=len(content),
            conversation_id=conversation_id,
        )
        
        # Submit to thread pool
        self._executor.submit(self._process_job, job, content)
        
        return job
    
    def _process_job(self, job: FileJob, content: bytes) -> None:
        """
        Internal job processing.
        
        Updates job status as processing progresses.
        """
        start_time = time.perf_counter()
        
        try:
            # 1. Find extractor
            extractor = self.get_extractor(job.content_type, job.filename)
            if not extractor:
                job.set_error(f"Unsupported file type: {job.content_type}")
                return
            
            # 2. Strip metadata FIRST (critical for security)
            if self.enable_metadata_stripping and self.metadata_stripper:
                self.job_manager.update_job(
                    job.id,
                    status=JobStatus.PROCESSING,
                    progress=0.05,
                    status_message="Stripping metadata...",
                )
                
                try:
                    content, meta_result = self.metadata_stripper.strip(content, job.filename)
                    
                    # Store metadata stripping result in job
                    if hasattr(job, 'metadata'):
                        job.metadata['metadata_stripped'] = meta_result.to_audit_dict()
                    
                    if meta_result.had_thumbnail:
                        logger.warning(
                            f"Stripped EXIF thumbnail from {job.filename} - "
                            "may have contained unredacted image"
                        )
                    
                    logger.info(
                        f"Stripped {meta_result.total_fields_removed} metadata fields "
                        f"from {job.filename}"
                    )
                except Exception as e:
                    logger.error(f"Metadata stripping failed: {e}")
                    # Continue processing - metadata stripping failure shouldn't block
            
            # 3. Face detection/redaction (for images only)
            is_image = job.content_type in IMAGE_MIME_TYPES
            
            if is_image and self.enable_face_detection and self.face_protector:
                self.job_manager.update_job(
                    job.id,
                    status=JobStatus.PROCESSING,
                    progress=0.15,
                    status_message="Detecting faces...",
                )
                
                try:
                    import numpy as np
                    from PIL import Image
                    import io
                    
                    # Load image
                    img = Image.open(io.BytesIO(content))
                    
                    # Convert to RGB mode - required for face detection
                    # Handles CMYK, palette (P), grayscale (L), RGBA, etc.
                    if img.mode != 'RGB':
                        logger.debug(f"Converting image from {img.mode} to RGB for face detection")
                        img = img.convert('RGB')
                    
                    img_array = np.array(img)
                    
                    # Detect and redact faces
                    face_result, redacted_array = self.face_protector.process(img_array)
                    
                    if face_result.redaction_applied:
                        # Save back to bytes
                        redacted_img = Image.fromarray(redacted_array)
                        output = io.BytesIO()
                        
                        # Determine format
                        fmt = 'JPEG' if job.content_type == 'image/jpeg' else 'PNG'
                        if fmt == 'JPEG':
                            redacted_img.save(output, format=fmt, quality=95)
                        else:
                            redacted_img.save(output, format=fmt)
                        
                        content = output.getvalue()
                        
                        logger.info(
                            f"Redacted {face_result.faces_detected} faces in {job.filename}"
                        )
                    
                    # Store face detection result
                    if hasattr(job, 'metadata'):
                        job.metadata['face_detection'] = face_result.to_audit_dict()
                        
                except Exception as e:
                    logger.error(f"Face detection failed: {e}")
                    # Continue processing - face detection failure shouldn't block
            
            # 4. Extract text
            self.job_manager.update_job(
                job.id, 
                status=JobStatus.EXTRACTING,
                progress=0.3,
                status_message="Extracting text...",
            )
            
            logger.info(f"Extracting text from {job.filename}")
            extraction = extractor.extract(content, job.filename)
            
            # Update page count
            if extraction.pages > 1:
                self.job_manager.update_job(
                    job.id,
                    pages_total=extraction.pages,
                    pages_processed=extraction.pages,
                )
            
            # Check if OCR was needed
            if extraction.needs_ocr:
                self.job_manager.update_job(
                    job.id,
                    status=JobStatus.OCR,
                    progress=0.5,
                    status_message="Running OCR...",
                )
            
            # Check for extraction errors
            if not extraction.text and extraction.warnings:
                job.set_error(f"Extraction failed: {extraction.warnings[0]}")
                return
            
            # 5. Run PHI detection
            self.job_manager.update_job(
                job.id,
                status=JobStatus.DETECTING,
                progress=0.7,
                status_message="Detecting PHI...",
            )
            
            logger.info(f"Running PHI detection on {job.filename}")
            redaction_result = self.cr.redact(extraction.text)
            
            # 6. Complete job
            processing_time = (time.perf_counter() - start_time) * 1000
            
            self.job_manager.complete_job(
                job.id,
                extracted_text=extraction.text,
                redacted_text=redaction_result.redacted,
                spans=redaction_result.spans,
                processing_time_ms=processing_time,
                ocr_confidence=extraction.confidence if extraction.needs_ocr else None,
            )
            
            logger.info(
                f"Processed {job.filename}: "
                f"{len(redaction_result.spans)} PHI entities, "
                f"{processing_time:.0f}ms"
            )
            
        except Exception as e:
            logger.error(f"Job {job.id} failed: {e}", exc_info=True)
            job.set_error(str(e))
    
    def get_job(self, job_id: str) -> Optional[FileJob]:
        """Get job by ID."""
        return self.job_manager.get_job(job_id)
    
    def get_job_result(self, job_id: str) -> Optional[dict]:
        """
        Get job result (only if complete).
        
        Returns:
            Result dict, or None if not found/not complete
        """
        job = self.job_manager.get_job(job_id)
        if not job:
            return None
        return job.to_result_dict()
    
    def list_jobs(
        self,
        conversation_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[FileJob]:
        """List jobs, optionally filtered by conversation."""
        return self.job_manager.list_jobs(
            conversation_id=conversation_id,
            limit=limit,
        )
    
    def warm_up(self) -> dict:
        """
        Pre-warm all processing engines.
        
        Call after unlock to reduce first-use latency.
        
        Returns:
            Dict with status of each component
        """
        results = {}
        
        # Warm up OCR
        results['ocr'] = self.ocr_engine.warm_up()
        
        # Warm up face detection
        if self.enable_face_detection and self.face_protector:
            results['face_detection'] = self.face_protector.warm_up()
        else:
            results['face_detection'] = None
        
        # Metadata stripper doesn't need warm-up
        results['metadata_stripper'] = self.enable_metadata_stripping
        
        return results
    
    def warm_up_ocr(self) -> bool:
        """
        Pre-warm OCR engine only.
        
        Call after unlock to reduce first-use latency.
        """
        return self.ocr_engine.warm_up()
    
    def get_capabilities(self) -> dict:
        """
        Get current processor capabilities.
        
        Returns:
            Dict describing enabled features and available models
        """
        caps = {
            'ocr': {
                'enabled': True,
                'available': self.ocr_engine.is_available,
            },
            'metadata_stripping': {
                'enabled': self.enable_metadata_stripping,
                'available': self.metadata_stripper is not None,
            },
            'face_detection': {
                'enabled': self.enable_face_detection,
                'available': self.face_protector is not None and self.face_protector.is_available,
                'method': self.face_redaction_method,
            },
        }
        
        if self.face_protector and self.face_protector.is_available:
            caps['face_detection']['models'] = self.face_protector.detector.available_models
        
        return caps
    
    def shutdown(self) -> None:
        """Shutdown thread pool."""
        self._executor.shutdown(wait=False)
