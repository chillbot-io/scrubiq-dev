# Test Coverage Plan: Target 80-85%

## Current State
- **Source LOC**: ~34,500 lines across 87 modules
- **Test Functions**: ~2,500 across 45 test files
- **Estimated Coverage**: 55-65%
- **Target Coverage**: 80-85%

## Principles
1. **No mocking** - tests run against real system
2. **No skips** - missing dependencies should fail, not skip
3. **Meaningful tests** - every test validates real behavior

---

## CHUNK 1: Files Module (Session A)
**Estimated effort**: High (4,663 LOC to cover)
**New test file**: `tests/test_files_processor.py`, expand `tests/test_files.py`

### 1.1 processor.py (1,168 LOC) - CRITICAL
Currently: **0 tests**
Location: `chief_resident/files/processor.py`

Create `tests/test_files_processor.py`:
- [ ] Test `FileProcessor.__init__` with various configs
- [ ] Test `process_file()` with PDF files
- [ ] Test `process_file()` with image files (PNG, JPG)
- [ ] Test `process_file()` with text files
- [ ] Test `process_file()` with DOCX files
- [ ] Test `process_file()` with unsupported file types (should error)
- [ ] Test `process_file()` with corrupted files
- [ ] Test `process_file()` with empty files
- [ ] Test `process_file()` with very large files
- [ ] Test `_extract_text()` for each file type
- [ ] Test `_process_images()` extraction
- [ ] Test `_apply_phi_detection()` integration
- [ ] Test `_redact_content()` with various PHI types
- [ ] Test error handling for I/O failures
- [ ] Test concurrent processing if supported
- [ ] Test memory cleanup after processing

### 1.2 ocr.py (595 LOC)
Currently: **0 direct tests**
Location: `chief_resident/files/ocr.py`

Add to `tests/test_files_processor.py` or new `tests/test_ocr.py`:
- [ ] Test `OCREngine.__init__` initialization
- [ ] Test `extract_text()` from clean image
- [ ] Test `extract_text()` from noisy image
- [ ] Test `extract_text()` from rotated image
- [ ] Test `extract_text()` from multi-column layout
- [ ] Test `extract_text()` with handwritten text
- [ ] Test `extract_text()` with mixed print/handwriting
- [ ] Test language detection if supported
- [ ] Test confidence score thresholds
- [ ] Test OCR on PDF with embedded images
- [ ] Test error handling for unreadable images

### 1.3 layout.py (422 LOC)
Currently: **0 tests**
Location: `chief_resident/files/layout.py`

Create `tests/test_layout.py`:
- [ ] Test `LayoutAnalyzer.__init__`
- [ ] Test `analyze()` on single-column document
- [ ] Test `analyze()` on multi-column document
- [ ] Test `analyze()` on document with tables
- [ ] Test `analyze()` on document with headers/footers
- [ ] Test `analyze()` on form-style document
- [ ] Test `analyze()` on image-heavy document
- [ ] Test `get_reading_order()` correctness
- [ ] Test `extract_regions()` boundary detection
- [ ] Test handling of rotated pages

### 1.4 enhanced_ocr.py (354 LOC)
Currently: **0 tests**
Location: `chief_resident/files/enhanced_ocr.py`

Add to `tests/test_ocr.py`:
- [ ] Test enhanced preprocessing pipeline
- [ ] Test deskewing functionality
- [ ] Test contrast enhancement
- [ ] Test noise reduction
- [ ] Test integration with base OCR
- [ ] Test quality metrics output

### 1.5 extractor.py (910 LOC)
Currently: Partially tested via test_files.py
Location: `chief_resident/files/extractor.py`

Expand `tests/test_files.py`:
- [ ] Test `TextExtractor` for each supported format
- [ ] Test `extract_from_pdf()` with text PDFs
- [ ] Test `extract_from_pdf()` with scanned PDFs
- [ ] Test `extract_from_docx()` with formatting
- [ ] Test `extract_from_docx()` with tables
- [ ] Test `extract_from_image()` integration
- [ ] Test metadata extraction
- [ ] Test encoding handling (UTF-8, Latin-1, etc.)

### 1.6 jobs.py (397 LOC)
Currently: **0 direct tests**
Location: `chief_resident/files/jobs.py`

Create `tests/test_jobs.py`:
- [ ] Test job creation and lifecycle
- [ ] Test job status transitions
- [ ] Test job queue management
- [ ] Test job cancellation
- [ ] Test job timeout handling
- [ ] Test concurrent job execution
- [ ] Test job result retrieval
- [ ] Test job error handling and retry

### 1.7 temp_storage.py (202 LOC)
Currently: **0 direct tests**
Location: `chief_resident/files/temp_storage.py`

Add to `tests/test_files.py`:
- [ ] Test temp file creation
- [ ] Test temp file cleanup on success
- [ ] Test temp file cleanup on error
- [ ] Test temp directory management
- [ ] Test file locking if applicable
- [ ] Test storage limits/quotas

---

## CHUNK 2: Pipeline Module (Session B)
**Estimated effort**: Medium (3,189 LOC, some already tested)
**Files to create/expand**: `tests/test_pipeline.py`, `tests/test_pipeline_extra.py`

### 2.1 entity_graph.py (403 LOC)
Currently: **0 tests**
Location: `chief_resident/pipeline/entity_graph.py`

Create `tests/test_entity_graph.py`:
- [ ] Test `EntityGraph.__init__`
- [ ] Test `add_entity()` with various entity types
- [ ] Test `add_relationship()` between entities
- [ ] Test `get_related_entities()` traversal
- [ ] Test `merge_entities()` deduplication
- [ ] Test `get_entity_cluster()` grouping
- [ ] Test graph serialization/deserialization
- [ ] Test cycle detection if applicable
- [ ] Test graph with 100+ entities (scale test)
- [ ] Test entity confidence propagation

### 2.2 gender.py (190 LOC)
Currently: **0 tests**
Location: `chief_resident/pipeline/gender.py`

Create `tests/test_gender.py`:
- [ ] Test gender inference from names
- [ ] Test gender inference from pronouns
- [ ] Test gender inference from titles (Mr., Mrs., etc.)
- [ ] Test ambiguous/neutral cases
- [ ] Test international names
- [ ] Test consistency across document
- [ ] Test integration with coreference

### 2.3 geo_signals.py (236 LOC)
Currently: Minimal tests
Location: `chief_resident/pipeline/geo_signals.py`

Expand in `tests/test_pipeline_extra.py`:
- [ ] Test US address detection
- [ ] Test international address detection
- [ ] Test phone number region detection
- [ ] Test ZIP code validation
- [ ] Test state/province detection
- [ ] Test country inference
- [ ] Test coordinate extraction if supported

### 2.4 runner.py (255 LOC)
Currently: Tested indirectly
Location: `chief_resident/pipeline/runner.py`

Add to `tests/test_pipeline.py`:
- [ ] Test `PipelineRunner.__init__` with config
- [ ] Test `run()` full pipeline execution
- [ ] Test pipeline stage ordering
- [ ] Test pipeline error recovery
- [ ] Test pipeline metrics/timing
- [ ] Test pipeline with disabled stages

### 2.5 Verify existing pipeline tests are meaningful
Review `tests/test_pipeline.py` (106 tests) and `tests/test_pipeline_extra.py` (70 tests):
- [ ] Audit for `assert True` or trivial assertions
- [ ] Ensure all tests validate actual behavior
- [ ] Add edge case tests where missing

---

## CHUNK 3: API Routes (Session C)
**Estimated effort**: Medium (1,455 LOC in routes)
**New test file**: `tests/test_api_routes.py`

### 3.1 settings.py (509 LOC)
Currently: **0 tests**
Location: `chief_resident/api/settings.py`

Create `tests/test_api_settings.py`:
- [ ] Test `Settings` initialization with defaults
- [ ] Test `Settings` with environment variables
- [ ] Test `Settings` validation (invalid values)
- [ ] Test settings reload if supported
- [ ] Test sensitive settings masking
- [ ] Test settings serialization

### 3.2 routes/core.py (302 LOC)
Currently: Tested via integration only
Location: `chief_resident/api/routes/core.py`

Add unit tests to `tests/test_api.py`:
- [ ] Test `/detect` endpoint with text
- [ ] Test `/detect` endpoint with file
- [ ] Test `/redact` endpoint
- [ ] Test `/analyze` endpoint
- [ ] Test request validation
- [ ] Test response format
- [ ] Test error responses (400, 422, 500)
- [ ] Test rate limiting if applicable

### 3.3 routes/memory.py (250 LOC)
Currently: **0 tests**
Location: `chief_resident/api/routes/memory.py`

Add to `tests/test_api.py`:
- [ ] Test memory store endpoint
- [ ] Test memory retrieve endpoint
- [ ] Test memory search endpoint
- [ ] Test memory delete endpoint
- [ ] Test memory expiration
- [ ] Test memory capacity limits

### 3.4 routes/files.py (147 LOC)
Currently: **0 direct tests**

Add to `tests/test_api.py`:
- [ ] Test file upload endpoint
- [ ] Test file processing status endpoint
- [ ] Test file download endpoint
- [ ] Test file deletion endpoint
- [ ] Test file size limits
- [ ] Test unsupported file types

### 3.5 routes/conversations.py (162 LOC)
Currently: **0 tests**

Add to `tests/test_api.py`:
- [ ] Test conversation create
- [ ] Test conversation list
- [ ] Test conversation get by ID
- [ ] Test conversation update
- [ ] Test conversation delete
- [ ] Test conversation pagination

### 3.6 routes/auth.py (120 LOC)
Currently: Tested via test_auth.py (32 tests)
- [ ] Verify coverage is complete
- [ ] Add missing edge cases

### 3.7 routes/admin.py (139 LOC)
Currently: **0 tests**

Add to `tests/test_api.py`:
- [ ] Test admin endpoints require auth
- [ ] Test system status endpoint
- [ ] Test configuration endpoint
- [ ] Test audit log endpoint

---

## CHUNK 4: Image Protection (Session D)
**Estimated effort**: Medium-High (4,099 LOC)
**Focus**: Fix skips, add missing tests

### 4.1 document_layout.py (505 LOC)
Currently: **0 tests**
Location: `chief_resident/image_protection/document_layout.py`

Create `tests/test_image_protection/test_document_layout.py`:
- [ ] Test layout detection on form images
- [ ] Test layout detection on ID cards
- [ ] Test layout detection on medical records
- [ ] Test layout detection on invoices
- [ ] Test region classification
- [ ] Test bounding box accuracy
- [ ] Test rotation handling
- [ ] Test multi-page document handling

### 4.2 Fix module-level skips
Files with `allow_module_level=True` skips:
- `tests/test_image_protection/test_face_detection.py:37`
- `tests/test_image_protection/test_image_phi_processor.py:38`
- `tests/test_image_protection/test_signature_detection.py:42,45`

For each file:
- [ ] Remove module-level skip
- [ ] Ensure cv2, onnxruntime are installed (add to requirements)
- [ ] Tests should fail if dependency missing, not skip

### 4.3 Fix individual test skips
Search for `pytest.skip(` in image_protection tests:
- [ ] Convert fixture-not-found skips to proper fixtures or failures
- [ ] Convert model-not-available skips to required model downloads
- [ ] Remove all conditional skips

### 4.4 Verify existing image protection tests
Review 351 tests across image_protection/:
- [ ] Audit for trivial assertions
- [ ] Ensure real image fixtures are used
- [ ] Verify detection accuracy assertions

---

## CHUNK 5: Storage Module (Session E)
**Estimated effort**: Medium (2,720 LOC)
**Expand**: `tests/test_storage.py`

### 5.1 memory.py (630 LOC)
Currently: 27 tests (low for size)
Location: `chief_resident/storage/memory.py`

Expand `tests/test_storage.py` or create `tests/test_storage_memory.py`:
- [ ] Test memory initialization with various backends
- [ ] Test store/retrieve cycle
- [ ] Test memory search by key
- [ ] Test memory search by content
- [ ] Test memory expiration
- [ ] Test memory size limits
- [ ] Test concurrent access
- [ ] Test persistence across restarts
- [ ] Test memory encryption if applicable
- [ ] Test bulk operations

### 5.2 database.py (564 LOC)
Currently: Tested via test_storage.py
- [ ] Verify all CRUD operations tested
- [ ] Test transaction handling
- [ ] Test connection pooling
- [ ] Test migration handling
- [ ] Test concurrent writes
- [ ] Test query optimization

### 5.3 tokens.py (554 LOC)
Currently: Partially tested
- [ ] Test token creation
- [ ] Test token validation
- [ ] Test token expiration
- [ ] Test token revocation
- [ ] Test token refresh
- [ ] Test token encryption

### 5.4 audit.py (343 LOC)
Currently: **Minimal tests**
Location: `chief_resident/storage/audit.py`

Add `tests/test_audit.py`:
- [ ] Test audit log creation
- [ ] Test audit log retrieval
- [ ] Test audit log filtering
- [ ] Test audit log retention
- [ ] Test audit log integrity
- [ ] Test audit log export

### 5.5 images.py (362 LOC)
Currently: 25 tests
- [ ] Verify coverage is adequate
- [ ] Add edge cases if missing

### 5.6 conversations.py (267 LOC)
Currently: Tested via test_storage.py
- [ ] Verify CRUD coverage
- [ ] Add conversation search tests

---

## CHUNK 6: Detectors Module (Session F)
**Estimated effort**: Medium (5,940 LOC, mostly tested)
**Focus**: Fill gaps, verify quality

### 6.1 additional_patterns.py (283 LOC)
Currently: **0 direct tests**
Location: `chief_resident/detectors/additional_patterns.py`

Add to `tests/test_detectors.py` or create `tests/test_additional_patterns.py`:
- [ ] Test each additional pattern individually
- [ ] Test pattern specificity (false positive rate)
- [ ] Test pattern sensitivity (false negative rate)
- [ ] Test patterns with edge cases
- [ ] Test pattern combinations

### 6.2 ml_onnx.py (757 LOC)
Currently: Tested via test_ml_detectors.py (60 tests)
- [ ] Verify ONNX model loading tested
- [ ] Test model inference
- [ ] Test batch processing
- [ ] Test confidence thresholds
- [ ] Test error handling

### 6.3 structured.py (1,405 LOC)
Currently: 55 tests
- [ ] Verify coverage for all structured types
- [ ] Add tests for nested structures
- [ ] Add tests for malformed input

### 6.4 Verify existing detector tests
Files to audit:
- `tests/test_detectors.py` (74 tests)
- `tests/test_detectors_government.py` (86 tests)
- `tests/test_detectors_financial.py` (71 tests)
- `tests/test_detectors_secrets.py` (56 tests)
- [ ] Check for trivial assertions
- [ ] Verify all PHI types have tests
- [ ] Verify edge cases covered

---

## CHUNK 7: Core & SDK (Session G)
**Estimated effort**: Low-Medium (already well-tested)
**Focus**: Verify quality, fill gaps

### 7.1 core.py (767 LOC)
Currently: 64 tests in test_core.py
- [ ] Audit for trivial tests
- [ ] Verify initialization tests
- [ ] Verify processing tests
- [ ] Verify error handling tests

### 7.2 sdk.py (1,909 LOC)
Currently: 90 tests in test_sdk.py
- [ ] Audit for trivial tests
- [ ] Verify all public methods tested
- [ ] Verify error handling

### 7.3 llm_client.py (512 LOC)
Currently: 46 tests
- [ ] Verify API call tests
- [ ] Verify retry logic tests
- [ ] Verify error handling

### 7.4 cli.py (varies)
Currently: 38 tests
- [ ] Verify command tests
- [ ] Verify argument parsing
- [ ] Verify output formatting

---

## CHUNK 8: Test Cleanup (Any Session)
**Estimated effort**: Low
**Goal**: Remove/fix trivial tests and skips

### 8.1 Find and fix trivial assertions
```bash
grep -rn "assert True$\|assert 1\|assert not False\|pass$" tests/ --include="*.py"
```
For each found:
- [ ] Add meaningful assertion or delete test

### 8.2 Remove all pytest.skip patterns
```bash
grep -rn "pytest.skip" tests/ --include="*.py"
```
For each found:
- [ ] Remove skip and ensure dependency is required
- [ ] Or convert to proper test with required fixture

### 8.3 Fix "pass" in test functions
```bash
grep -B2 "^        pass$" tests/ --include="*.py"
```
For each found:
- [ ] Implement the test or delete it

---

## Chunk Assignment Recommendations

| Chunk | Session | Priority | Est. New Tests |
|-------|---------|----------|----------------|
| 1 (Files) | A | **CRITICAL** | ~80 tests |
| 2 (Pipeline) | B | High | ~50 tests |
| 3 (API Routes) | C | High | ~60 tests |
| 4 (Image Protection) | D | High | ~40 tests + fixes |
| 5 (Storage) | E | Medium | ~40 tests |
| 6 (Detectors) | F | Medium | ~30 tests |
| 7 (Core/SDK) | G | Low | ~20 tests (audit) |
| 8 (Cleanup) | Any | Low | -20 (remove bad tests) |

**Total new meaningful tests needed**: ~300-320

---

## Verification Steps (After All Chunks Complete)

1. Run full test suite with no skips:
   ```bash
   pytest tests/ --tb=short -x
   ```

2. Verify no skips:
   ```bash
   pytest tests/ -v 2>&1 | grep -c SKIPPED
   # Should be 0
   ```

3. Measure coverage:
   ```bash
   pytest tests/ --cov=chief_resident --cov-report=term-missing
   ```

4. Target: 80-85% line coverage
