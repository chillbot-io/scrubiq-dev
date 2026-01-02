# Chief Resident Pipeline Architecture

## 30,000 Foot View

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              USER INPUT                                          │
│                    (Text, Documents, Images, Chat)                               │
└─────────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           FILE PROCESSOR                                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │   PDF       │  │   DOCX      │  │   Images    │  │   Plain     │            │
│  │   Parser    │  │   Parser    │  │   (OCR)     │  │   Text      │            │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘            │
│         │                │                │                │                    │
│         └────────────────┴────────────────┴────────────────┘                    │
│                                   │                                              │
│                                   ▼                                              │
│                        ┌───────────────────┐                                     │
│                        │   IMAGE PHI       │◄─── Runs BEFORE text extraction    │
│                        │   PROCESSOR       │     on image-based inputs          │
│                        │   ┌───────────┐   │                                     │
│                        │   │ Face      │ ✅│     YuNet (MIT)                     │
│                        │   │ Barcode   │ ✅│     pyzbar (MIT)                    │
│                        │   │ Signature │ ⏳│     YOLOX (training)               │
│                        │   │ Handwrite │ ──│──►  OCR → Text Pipeline            │
│                        │   └───────────┘   │                                     │
│                        └─────────┬─────────┘                                     │
│                                  │                                               │
│                                  ▼                                               │
│                        Extracted Text + Redacted Image Regions                   │
└─────────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         TEXT PIPELINE                                            │
│                                                                                  │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │ STAGE 1: NORMALIZE                                                        │   │
│  │ • Unicode normalization (NFKC)                                            │   │
│  │ • Whitespace cleanup                                                      │   │
│  │ • OCR artifact correction                                                 │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                      │                                           │
│                                      ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │ STAGE 2: DETECT                                     [PARALLEL]            │   │
│  │                                                                           │   │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐         │   │
│  │  │  CHECKSUM   │ │   PATTERN   │ │   ML BERT   │ │ DICTIONARY  │         │   │
│  │  │  DETECTOR   │ │   DETECTOR  │ │  DETECTORS  │ │  DETECTOR   │         │   │
│  │  │             │ │             │ │             │ │             │         │   │
│  │  │ • Luhn SSN  │ │ • Regex     │ │ • PHI-BERT  │ │ • Names     │         │   │
│  │  │ • Luhn CC   │ │ • Dates     │ │ • PII-BERT  │ │ • Providers │         │   │
│  │  │ • MRN fmt   │ │ • Phones    │ │   (ONNX)    │ │ • Facilities│         │   │
│  │  │             │ │ • Addresses │ │             │ │             │         │   │
│  │  │ TIER 1 ▲▲▲  │ │ TIER 2 ▲▲   │ │ TIER 3 ▲    │ │ TIER 4      │         │   │
│  │  │ (highest)   │ │             │ │             │ │ (lowest)    │         │   │
│  │  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘         │   │
│  │                                                                           │   │
│  │  + STRUCTURED EXTRACTOR (label-based: "DOB:", "Patient:", etc.)          │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                      │                                           │
│                                      ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │ STAGE 3: MERGE                                                            │   │
│  │ • Combine overlapping spans                                               │   │
│  │ • Higher tier wins conflicts                                              │   │
│  │ • Normalize entity types                                                  │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                      │                                           │
│                                      ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │ STAGE 4: COREFERENCE RESOLUTION (FastCoref)                               │   │
│  │ • "he" → [PATIENT_1]                                                      │   │
│  │ • "the patient" → [PATIENT_1]                                             │   │
│  │ • "Dr. Smith... he" → [PROVIDER_1]                                        │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                      │                                           │
│                                      ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │ STAGE 5: SAFE HARBOR                                                      │   │
│  │ • Apply 18 HIPAA Safe Harbor identifiers                                  │   │
│  │ • Age > 89 → 90+                                                          │   │
│  │ • Dates → year only (if configured)                                       │   │
│  │ • Geographic → state level                                                │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                      │                                           │
│                                      ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │ STAGE 6: ALLOWLIST FILTER                                                 │   │
│  │ • Skip known-safe terms (drug names, procedures, etc.)                    │   │
│  │ • User-configurable allowlists                                            │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                      │                                           │
│                                      ▼                                           │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │ STAGE 7: TOKENIZE                                                         │   │
│  │ • Replace PHI with tokens: "John Smith" → [PATIENT_1]                     │   │
│  │ • Store mapping in encrypted TokenStore (AES-256-GCM)                     │   │
│  │ • Consistent tokens across conversation                                   │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                      │                                           │
└──────────────────────────────────────┼──────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              REDACTED TEXT                                       │
│            "[PATIENT_1] presented with chest pain on [DATE_1]..."               │
└─────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                               LLM GATEWAY                                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │  Anthropic  │  │   OpenAI    │  │   Gemini    │  │   Ollama    │            │
│  │   Claude    │  │   GPT-4     │  │             │  │   (local)   │            │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘            │
│                                                                                  │
│  • BYOK (Bring Your Own Key)                                                    │
│  • BAA Gateway option for managed keys                                          │
└─────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            LLM RESPONSE                                          │
│           "Based on [PATIENT_1]'s symptoms on [DATE_1], I recommend..."         │
└─────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         STAGE 8: RESTORE                                         │
│  • [PATIENT_1] → "John Smith"                                                   │
│  • [DATE_1] → "January 15, 2024"                                                │
│  • Lookup from encrypted TokenStore                                             │
└─────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              USER OUTPUT                                         │
│         "Based on John Smith's symptoms on January 15, I recommend..."          │
└─────────────────────────────────────────────────────────────────────────────────┘


## Security Layer (Runs Throughout)

┌─────────────────────────────────────────────────────────────────────────────────┐
│                           SECURITY INFRASTRUCTURE                                │
│                                                                                  │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐                 │
│  │   TOKEN STORE   │  │   AUDIT LOG     │  │   KEY MANAGER   │                 │
│  │                 │  │                 │  │                 │                 │
│  │ • AES-256-GCM   │  │ • Hash-chained  │  │ • PIN-based     │                 │
│  │ • SQLCipher DB  │  │ • Tamper-proof  │  │ • Scrypt KDF    │                 │
│  │ • Per-session   │  │ • All operations│  │ • Session keys  │                 │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘                 │
│                                                                                  │
│  ┌─────────────────┐  ┌─────────────────┐                                       │
│  │  REVIEW QUEUE   │  │ SESSION TIMEOUT │                                       │
│  │                 │  │                 │                                       │
│  │ • Low-conf PHI  │  │ • Auto-lock     │                                       │
│  │ • Human review  │  │ • Re-auth       │                                       │
│  └─────────────────┘  └─────────────────┘                                       │
└─────────────────────────────────────────────────────────────────────────────────┘


## Image PHI Pipeline Detail (Current State)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         IMAGE INPUT                                              │
│            (JPEG, PNG, PDF page, scanned document)                              │
└─────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      IMAGE PHI PROCESSOR                                         │
│                                                                                  │
│   ┌───────────────────────────────────────────────────────────────────────┐     │
│   │                    DETECTION (parallel)                                │     │
│   │                                                                        │     │
│   │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │     │
│   │  │    FACE      │  │   BARCODE    │  │  SIGNATURE   │  │ HANDWRITING│ │     │
│   │  │   YuNet      │  │   pyzbar     │  │   YOLOX      │  │   REGIONS  │ │     │
│   │  │    (MIT)     │  │    (MIT)     │  │ (Apache 2.0) │  │            │ │     │
│   │  │              │  │              │  │              │  │            │ │     │
│   │  │  ✅ DONE     │  │  ✅ DONE     │  │  ⏳ TRAINING │  │  ➡️ OCR    │ │     │
│   │  │              │  │              │  │              │  │            │ │     │
│   │  │ • ID photos  │  │ • PDF417     │  │ • Biometric  │  │ • Dr notes │ │     │
│   │  │ • Portraits  │  │ • QR codes   │  │ • Must black │  │ • Patient  │ │     │
│   │  │              │  │ • CODE128    │  │   redact     │  │   written  │ │     │
│   │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └─────┬──────┘ │     │
│   │         │                 │                 │                │        │     │
│   │         ▼                 ▼                 ▼                ▼        │     │
│   │  ┌──────────────────────────────────────────────────────────────────┐│     │
│   │  │                    PHI REGIONS LIST                              ││     │
│   │  │  [{type: "face", bbox: [x,y,w,h], conf: 0.95}, ...]             ││     │
│   │  └──────────────────────────────────────────────────────────────────┘│     │
│   └───────────────────────────────────────────────────────────────────────┘     │
│                                       │                                          │
│                                       ▼                                          │
│   ┌───────────────────────────────────────────────────────────────────────┐     │
│   │                         REDACTION                                      │     │
│   │                                                                        │     │
│   │  Face      → Black box / Blur / Pixelate (configurable)               │     │
│   │  Barcode   → Black box (data hashed for audit)                        │     │
│   │  Signature → Black box ONLY (biometric, no blur)                      │     │
│   │  Handwriting → Extract via OCR, then text pipeline                    │     │
│   │                                                                        │     │
│   └───────────────────────────────────────────────────────────────────────┘     │
│                                       │                                          │
└───────────────────────────────────────┼──────────────────────────────────────────┘
                                        │
                          ┌─────────────┴─────────────┐
                          │                           │
                          ▼                           ▼
              ┌─────────────────────┐     ┌─────────────────────┐
              │   REDACTED IMAGE    │     │   EXTRACTED TEXT    │
              │   (PHI regions      │     │   (from handwriting │
              │    blacked out)     │     │    via OCR)         │
              └─────────────────────┘     └──────────┬──────────┘
                                                     │
                                                     ▼
                                          ┌─────────────────────┐
                                          │   TEXT PIPELINE     │
                                          │   (stages 1-7)      │
                                          └─────────────────────┘
```


## Detector Tier Authority

```
    HIGHEST AUTHORITY                              LOWEST AUTHORITY
    ─────────────────►                            ◄─────────────────

    ┌───────────┐     ┌───────────┐     ┌───────────┐     ┌───────────┐
    │  TIER 1   │     │  TIER 2   │     │  TIER 3   │     │  TIER 4   │
    │           │     │           │     │           │     │           │
    │ CHECKSUM  │  >  │  PATTERN  │  >  │    ML     │  >  │ DICTIONARY│
    │           │     │           │     │           │     │           │
    │ • Luhn ✓  │     │ • Regex   │     │ • PHI-BERT│     │ • Name    │
    │ • Verhoeff│     │ • Format  │     │ • PII-BERT│     │   lists   │
    │           │     │           │     │           │     │           │
    │ ALWAYS    │     │ HIGH      │     │ LEARNED   │     │ LOOKUP    │
    │ CORRECT   │     │ PRECISION │     │ PATTERNS  │     │ BASED     │
    └───────────┘     └───────────┘     └───────────┘     └───────────┘

    When spans conflict, higher tier WINS.
    Example: ML says "123-45-6789" is PHONE, Checksum says SSN → SSN wins
```


## Deployment Modes

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          DEPLOYMENT OPTIONS                                      │
│                                                                                  │
│  ┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────┐     │
│  │     DESKTOP APP     │  │   HEADLESS SERVER   │  │      SDK/LIB        │     │
│  │      (Tauri)        │  │     (Docker)        │  │   (pip install)     │     │
│  │                     │  │                     │  │                     │     │
│  │  • Local-first      │  │  • Multi-client     │  │  • Embed in apps    │     │
│  │  • Full UI          │  │  • REST API         │  │  • Python native    │     │
│  │  • File drag/drop   │  │  • Kubernetes-ready │  │  • One-liner usage  │     │
│  │                     │  │                     │  │                     │     │
│  │  chief-resident     │  │  chief-resident     │  │  from chief_resident│     │
│  │                     │  │  --server           │  │  import redact      │     │
│  └─────────────────────┘  └─────────────────────┘  └─────────────────────┘     │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘
```


## Current Blockers (Jan 2, 2026)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  BLOCKED                                                                         │
│  ════════                                                                        │
│                                                                                  │
│  ❌ Signature Detection                                                          │
│     └─► Training YOLOX on Tobacco-800 (Lambda GPU, ~2 hours)                    │
│                                                                                  │
│  WORKAROUND ACTIVE                                                               │
│  ═══════════════════                                                             │
│                                                                                  │
│  ⚠️  Handwriting Detection                                                       │
│     └─► Using OCR extraction → text pipeline (no dedicated detector)            │
│                                                                                  │
│  WORKING                                                                         │
│  ═══════                                                                         │
│                                                                                  │
│  ✅ Face Detection (YuNet)                                                       │
│  ✅ Barcode Detection (pyzbar)                                                   │
│  ✅ Full text pipeline (8 stages)                                                │
│  ✅ Token store + encryption                                                     │
│  ✅ Audit logging                                                                │
└─────────────────────────────────────────────────────────────────────────────────┘
```
