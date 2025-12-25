"""
File processor orchestrating extraction → OCR → PHI detection.

Coordinates all file processing stages and updates job status.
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


class FileProcessor:
    """
    Orchestrates file processing pipeline.
    
    Flow:
    1. Validate file
    2. Create job
    3. Extract text (with OCR if needed)
    4. Run PHI detection
    5. Store results
    
    Processing runs in a thread pool to avoid blocking.
    """
    
    def __init__(
        self,
        chief_resident: "ChiefResident",
        ocr_engine: Optional[OCREngine] = None,
        max_workers: int = 2,
    ):
        """
        Initialize file processor.
        
        Args:
            chief_resident: Main CR instance for PHI detection
            ocr_engine: OCR engine (created if not provided)
            max_workers: Max concurrent file processing tasks
        """
        self.cr = chief_resident
        self.job_manager = JobManager()
        
        # OCR engine
        if ocr_engine:
            self.ocr_engine = ocr_engine
        else:
            self.ocr_engine = OCREngine(chief_resident.config.models_dir)
        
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
            
            # 2. Extract text
            self.job_manager.update_job(
                job.id, 
                status=JobStatus.EXTRACTING,
                progress=0.1,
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
                    progress=0.4,
                )
            
            # Check for extraction errors
            if not extraction.text and extraction.warnings:
                job.set_error(f"Extraction failed: {extraction.warnings[0]}")
                return
            
            # 3. Run PHI detection
            self.job_manager.update_job(
                job.id,
                status=JobStatus.DETECTING,
                progress=0.6,
            )
            
            logger.info(f"Running PHI detection on {job.filename}")
            redaction_result = self.cr.redact(extraction.text)
            
            # 4. Complete job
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
    
    def warm_up_ocr(self) -> bool:
        """
        Pre-warm OCR engine.
        
        Call after unlock to reduce first-use latency.
        """
        return self.ocr_engine.warm_up()
    
    def shutdown(self) -> None:
        """Shutdown thread pool."""
        self._executor.shutdown(wait=False)
