# Changelog

## [2.6.0] - 2024-12-20

### Security Fixes (Deep Audit)

#### Critical (2)
- C1: Added SQLCipher support for database encryption (metadata protection)
- C2: Removed `original` field from RedactionResult (PHI exposure prevention)

#### High (2)
- H1: PIN minimum increased to 6 digits, added complexity validation
- H2: Renamed KDF parameters for clarity, removed confusing iterations param

#### Medium (6)
- M1: Audit log hashes increased from 64-bit to 128-bit (collision resistance)
- M2: ReviewItem no longer stores PHI spans, only token references
- M3: Added API rate limiting via slowapi
- M4: Removed session_id from /status response
- M5: Added upload file size validation (50MB limit)
- M6: Fixed misleading O(n log n) comment in merger (actually O(n²))

#### Low (6)
- L1: Reduced confidence for bare 9-digit SSN patterns (0.85 vs 0.99)
- L2: Removed XOR fallback cipher - now requires cryptography library
- L3: Enhanced span validation (text length must match span length)
- L4: Gateway model list now configurable, added claude-4 models
- L5: Added decryption failure logging to token store
- L6: Added warning when Safe Harbor transforms are disabled

### Dependencies
- Added slowapi for rate limiting
- Added sqlcipher3-binary for database encryption (optional but recommended)

### Breaking Changes
- `RedactionResult.original` field removed - use `input_hash` for correlation
- `ReviewItem.span` field removed - use `token`, `entity_type`, `confidence`
- Config: `kdf_memory_mb` renamed to `scrypt_memory_mb`
- Config: `kdf_iterations` removed (PBKDF2 uses fixed 600K)
- PIN minimum now 6 digits (was 4)
- cryptography library now required (XOR fallback removed)

## [2.4.0] - 2024-12-20

### Security Fixes (Phase 1)
- S1: PBKDF2 iterations increased to 600,000 (OWASP 2023)
- S2: Fixed timing-safe PIN comparison
- S5: Added PIN complexity validation (6-12 digits)
- S6: Cryptographic session IDs (128-bit via secrets.token_hex)
- API6: TOCTOU mutex on unlock/lock operations

### HIPAA Compliance (Phase 2)
- H1: Full Safe Harbor date handling (year-only extraction)
- H2: Ages >89 generalized to "90+"
- H3: ZIP truncation with HIPAA zero-prefix handling

### Data Protection (Phase 3)
- DL1: Removed original text from RedactionResult
- API2: Token listing no longer exposes original PHI
- API3: Review items use redacted context

### Detection Quality (Phase 4)
- D1: Gender-aware coreference resolution
- D2: Valid date range checking (1900-2100)
- D3: Age range validation (0-120)
- D4: Updated credit card prefixes (Mastercard 2-series)
- D5: Full Unicode name support
- IV3: Entity type validation with 79 known types

### Gateway & API (Phase 5)
- GW1: Gateway stub now raises GatewayStubError (no silent success)
- GW2: Proper httpx exception handling
- GW3: GatewayRateLimitError with Retry-After tracking
- GW4: Response schema validation
- API4: Audit limit capped at 1000
- API5: Model whitelist validation

### Storage & Polish (Phase 6)
- L9: Full UUID for review items (collision prevention)
- L12: Shared thread pool (module-level executor)
- P2: Future cancellation on timeout
- P3: Audit log management (export, retention status)
- E1: normalize_text(None) returns empty string
- E3: RTL/bidi override character stripping (30 chars)

### Infrastructure
- FastCoref integration with graceful fallback
- Added requirements.txt and pyproject.toml
- Added CHANGELOG.md

### Stats
- ~50 issues identified and fixed
- 6 phases of QA completed
- All imports verified working

## [2.3.0] - 2024-12

Initial reference architecture implementation.
