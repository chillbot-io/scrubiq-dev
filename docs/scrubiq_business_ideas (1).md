# scrubIQ Business Ideas Memo

**Date:** January 6, 2025  
**Author:** Ben + Claude  
**Status:** Planning / Exploration

---

## Executive Summary

Three high-value integrations that extend scrubIQ beyond the core SDK:

| Integration | Target Buyer | Time to Ship | Revenue Model |
|-------------|--------------|--------------|---------------|
| **GitHub Action** | DevOps / Security | 1-2 weeks | Free + Pro tiers |
| **Power Platform Connector** | Enterprise IT | 2-3 weeks | Drives API usage |
| **OpenAI-Compatible Proxy** | Developers | 2-3 weeks | Usage-based |

These target different personas but share the same core value prop: **"Use AI safely with sensitive data."**

---

## 1. GitHub Action: PHI Scanner

### The Problem

Developers accidentally commit PHI/PII to repositories:
- Test data with real patient info
- Config files with credentials
- Logs with sensitive data
- Sample data that's actually production data

### The Solution

```yaml
# .github/workflows/phi-scan.yml
name: PHI Security Scan

on: [pull_request, push]

jobs:
  phi-scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - uses: scrubiq/phi-scan-action@v1
        with:
          paths: src/ tests/ config/
          fail_on_phi: true
          entity_types: |
            SSN
            CREDIT_CARD
            MRN
            DOB
```

### Features

- **Block PRs** containing PHI before merge
- **PR Comments** showing exactly what was found and where
- **SARIF Output** for GitHub Security tab integration
- **Fast Pattern Scanning** - no API required for basic detection
- **Enhanced ML Detection** - optional API integration for better accuracy
- **Allowlists** - ignore test markers like `SAMPLE_` or `REDACTED`

### User Experience

```
┌─────────────────────────────────────────────────────────────┐
│  Pull Request #142: Add patient intake form                 │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ❌ PHI Security Scan — Failed                              │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ ## ⚠️ PHI/PII Detected                              │   │
│  │                                                     │   │
│  │ Found **3** potential PHI/PII instances:            │   │
│  │                                                     │   │
│  │ - `tests/fixtures/patients.json:15` - **SSN**       │   │
│  │ - `tests/fixtures/patients.json:16` - **DOB**       │   │
│  │ - `src/config.py:42` - **EMAIL**                    │   │
│  │                                                     │   │
│  │ ---                                                 │   │
│  │ *Scanned by [scrubIQ](https://scrubiq.io)*          │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Implementation

**CLI Scanner** (ships with action):
```bash
pip install scrubiq-scanner

# Scan locally before commit
scrubiq-scan --paths src/ tests/ --fail-on-phi

# Output formats
scrubiq-scan --output-format sarif -o results.sarif
scrubiq-scan --output-format json -o results.json
```

**Built-in Patterns** (no API needed):
- SSN: `\d{3}-\d{2}-\d{4}`
- Credit Card: Luhn-validated patterns
- Phone: US format variations
- Email: Standard regex
- MRN: `MRN[\s:#]*\d{6,10}`
- DOB: Date patterns with context
- IP Address: IPv4 format

**Optional API Enhancement**:
- ML-based name detection
- Context-aware classification
- Custom entity types
- Lower false positive rate

### Pricing

| Tier | Price | Limits |
|------|-------|--------|
| Free | $0 | Unlimited public repos, 100 private scans/month |
| Pro | $9/month | Unlimited scans, priority support |
| Enterprise | Custom | On-prem, custom patterns, SSO, audit logs |

### Go-to-Market

1. **Publish to GitHub Marketplace** (free listing)
2. **Blog post**: "We scanned 1000 healthcare repos and found..."
3. **HN launch**: "Show HN: GitHub Action that blocks PHI in PRs"
4. **Target**: HIPAA-conscious orgs, healthcare startups, fintechs

---

## 2. Power Platform Connector

### The Problem

Enterprise IT teams build workflows in Power Automate/Logic Apps that touch sensitive data:
- Email processing
- Document workflows
- Customer service automation
- HR processes

They want to use AI (Copilot, Azure OpenAI) but compliance says no.

### The Solution

```
Power Automate Flow
        │
        ▼
┌───────────────────────┐
│  scrubIQ Connector    │
│                       │
│  Actions:             │
│  • Redact Text        │
│  • Restore Text       │
│  • Detect PHI         │
│  • Delete Session     │
└───────────────────────┘
        │
        ▼
    api.scrubiq.io
```

### Connector Actions

| Action | Description | Use Case |
|--------|-------------|----------|
| **Redact Text** | Replace PHI with tokens | Before sending to AI |
| **Restore Text** | Replace tokens with original | After AI response |
| **Detect PHI** | Check if PHI present (no modification) | Conditional routing |
| **Delete Session** | Clean up tokens | Data minimization |

### Example Flows

**HIPAA-Safe Email Auto-Reply**:
```
Trigger: Email arrives
    ↓
Action: scrubIQ → Redact Text
    ↓
Action: Azure OpenAI → Summarize
    ↓
Action: scrubIQ → Restore Text
    ↓
Action: Send reply
    ↓
Action: scrubIQ → Delete Session
```

**PHI Gate for Teams**:
```
Trigger: Teams message posted
    ↓
Condition: scrubIQ → Detect PHI → has_phi?
    ↓
Yes: Notify compliance, redact, log
No: Continue normally
```

### OpenAPI Spec

```yaml
swagger: '2.0'
info:
  title: scrubIQ
  description: HIPAA-compliant PHI/PII redaction for AI workflows
  version: '1.0.0'
host: api.scrubiq.io
basePath: /v1

paths:
  /redact:
    post:
      operationId: RedactText
      summary: Redact PHI/PII from text
      x-ms-visibility: important
      # ... full spec in implementation notes

  /restore:
    post:
      operationId: RestoreText
      summary: Restore tokens to original values
      
  /detect:
    post:
      operationId: DetectPHI
      summary: Check for PHI without modifying
      
  /session/{session_id}:
    delete:
      operationId: DeleteSession
      summary: Delete session and tokens
```

### Publishing Path

1. **Independent Publisher** (faster approval)
   - Community-supported connector
   - Listed in Power Platform connector gallery
   - Good for initial traction

2. **Verified Publisher** (later)
   - Microsoft-reviewed
   - Higher trust signal
   - Required for some enterprise deployments

### Pricing

Free connector → drives API usage → API pricing applies

| API Tier | Price | Requests |
|----------|-------|----------|
| Free | $0 | 1,000/month |
| Pro | $49/month | 50,000/month |
| Enterprise | Custom | Unlimited + SLA |

---

## 3. OpenAI-Compatible Proxy

### The Problem

Developers want to use GPT-4, Claude, etc. but:
- Can't send PHI to external APIs
- Compliance blocks adoption
- Don't want to rewrite their apps

### The Solution

Drop-in proxy that requires **zero code changes**:

```python
# Before (blocked by compliance)
from openai import OpenAI
client = OpenAI()

# After (just change base URL)
from openai import OpenAI
client = OpenAI(base_url="https://api.scrubiq.io/openai/v1")

# Or just set environment variable
# OPENAI_API_BASE=https://api.scrubiq.io/openai/v1
```

### How It Works

```
Your App
    │
    │  POST /v1/chat/completions
    │  "Summarize case for John Smith, SSN 123-45-6789"
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  scrubIQ Proxy                                          │
│                                                         │
│  1. Intercept request                                   │
│  2. Redact all messages                                 │
│     "Summarize case for [NAME_1], SSN [SSN_1]"         │
│  3. Forward to real OpenAI                              │
│  4. Get response (contains tokens)                      │
│  5. Restore tokens in response                          │
│  6. Return to client (with real PHI)                    │
│                                                         │
└─────────────────────────────────────────────────────────┘
    │
    ▼
Real OpenAI API (never sees PHI)
```

### Supported Endpoints

| Endpoint | Status | Notes |
|----------|--------|-------|
| `/v1/chat/completions` | Full | Including streaming |
| `/v1/completions` | Full | Legacy completions |
| `/v1/embeddings` | Full | Redacts input text |
| `/v1/models` | Passthrough | No modification |

### Multi-Provider Support

Same proxy works with multiple backends:

```python
# OpenAI
client = OpenAI(base_url="https://api.scrubiq.io/openai/v1")

# Anthropic (translate to OpenAI format)
client = OpenAI(base_url="https://api.scrubiq.io/anthropic/v1")

# Azure OpenAI
client = AzureOpenAI(
    azure_endpoint="https://api.scrubiq.io/azure",
    # ... rest of config
)
```

### Request Headers

| Header | Required | Description |
|--------|----------|-------------|
| `Authorization` | Yes | Your real OpenAI/Anthropic key |
| `X-ScrubIQ-Key` | Optional | scrubIQ API key (if not using default) |
| `X-ScrubIQ-Session` | Optional | Session ID for token consistency |
| `X-ScrubIQ-Restore` | Optional | `true`/`false` - auto-restore in response |

### Response Metadata

```json
{
  "id": "chatcmpl-abc123",
  "choices": [...],
  "x_scrubiq": {
    "session_id": "proxy_a1b2c3",
    "phi_redacted": true,
    "tokens_restored": true,
    "entities_detected": 3
  }
}
```

### Pricing

Usage-based, on top of your LLM costs:

| Tier | Price | Includes |
|------|-------|----------|
| Free | $0 | 1,000 requests/month |
| Pay-as-you-go | $0.001/request | No monthly fee |
| Pro | $49/month | 100,000 requests included |
| Enterprise | Custom | Volume discounts, SLA |

### Azure Marketplace

List as SaaS offering:
- Categories: AI + ML, Security, Healthcare
- Industries: Healthcare, Financial Services, Government
- Transact through Microsoft (they handle billing)

---

## The Bigger Picture: M365 Copilot

### The Ultimate Prize

Microsoft 365 Copilot is rolling out to enterprises, but healthcare/finance are terrified:

> "Summarize this email thread" → Patient names sent to Azure  
> "Draft a response about the patient" → PHI in the prompt  
> "Analyze this spreadsheet" → Could be a patient census  

### scrubIQ as Copilot Safety Layer

```
User: "Summarize this email about [PATIENT_1]"
              │
              ▼
┌─────────────────────────────────────┐
│  scrubIQ Copilot Plugin             │
│                                     │
│  1. Intercepts prompt               │
│  2. Pulls referenced content        │
│  3. Redacts PHI before Copilot sees │
│  4. Restores in response            │
└─────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  M365 Copilot (sees only tokens)    │
└─────────────────────────────────────┘
              │
              ▼
User sees: "The email discusses [PATIENT_1]'s
           upcoming surgery on [DATE_1]..."

Toggle: [Privacy Mode] to see actual names
```

### Path to Copilot Integration

```
Phase 1: Prove Value
├── GitHub Action (developers)
├── Power Platform Connector (IT)
└── OpenAI Proxy (developers)

Phase 2: Office Wedge
├── Outlook Add-in
├── Word Add-in
└── Excel Add-in

Phase 3: Copilot Integration
├── Teams Bot
├── Copilot Plugin SDK
└── Microsoft Partnership
```

### Enterprise Pricing for Copilot

This is big enterprise software territory:
- $10-50/user/month
- Site licenses
- BAA included
- On-prem option

---

## Full Microsoft Ecosystem Map

### Tier 1: Direct AI Integration

| Platform | Marketplace | Effort | Revenue |
|----------|-------------|--------|---------|
| M365 Copilot Plugin | Commercial Marketplace | 8-12 weeks | Per-user subscription |
| Azure OpenAI Gateway | Azure Marketplace | 4-6 weeks | Usage-based |
| Teams AI Bot | Teams App Store | 4-6 weeks | Freemium |

### Tier 2: Office Add-ins

| Platform | Marketplace | Effort | Revenue |
|----------|-------------|--------|---------|
| Outlook Add-in | AppSource | 3-4 weeks | Freemium |
| Word Add-in | AppSource | 3-4 weeks | Freemium |
| Excel Add-in | AppSource | 3-4 weeks | Freemium |
| PowerPoint Add-in | AppSource | 2-3 weeks | Free |

### Tier 3: Platform Connectors

| Platform | Marketplace | Effort | Revenue |
|----------|-------------|--------|---------|
| Power Platform Connector | Power Platform | 1-2 weeks | Free (API usage) |
| Logic Apps Connector | Azure Marketplace | 1-2 weeks | Free (API usage) |
| Sentinel Playbook | Azure Marketplace | 2-3 weeks | Free + Consulting |

### Tier 4: Developer Tools

| Platform | Marketplace | Effort | Revenue |
|----------|-------------|--------|---------|
| VS Code Extension | VS Code Marketplace | 2-3 weeks | Free (goodwill) |
| GitHub Action | GitHub Marketplace | 1-2 weeks | Freemium |
| Azure DevOps Extension | Azure DevOps | 2-3 weeks | Free + Enterprise |

---

## Recommended Launch Sequence

### Month 1-2: Prove Value (Free/OSS)

```
Week 1-2: GitHub Action
├── CLI scanner with builtin patterns
├── Action wrapper + SARIF output
├── PR commenting
├── Publish to marketplace
└── HN launch

Week 3-4: Power Platform Connector
├── OpenAPI spec
├── Connector packaging
├── Submit to Microsoft
└── Certification
```

### Month 2-3: Developer Adoption

```
Week 5-6: OpenAI Proxy
├── Core proxy routes
├── Streaming support
├── Multi-provider
└── Deploy + docs

Week 7-8: VS Code Extension
├── Sidebar panel
├── Selection → redact → send
├── Marketplace listing
└── Demo video
```

### Month 4-6: Enterprise Wedge

```
Outlook Add-in
├── "Compose with Privacy" button
├── Attachment scanning
└── AppSource listing

Word Add-in
├── Document redaction
├── Privacy review before sharing
└── SharePoint integration
```

### Month 6+: Microsoft Partnership

```
- Copilot Plugin SDK exploration
- Microsoft for Startups application
- Co-sell partnership
- Joint case studies
```

---

## Key Metrics to Track

| Metric | Target (6 months) |
|--------|-------------------|
| GitHub Action installs | 1,000+ |
| Power Platform connector users | 100+ orgs |
| OpenAI Proxy requests/month | 100,000+ |
| API paying customers | 50+ |
| Enterprise pipeline | $500K+ |

---

## Competitive Moat

1. **Healthcare-First Detection** - PHI-BERT, medical NER, HIPAA expertise
2. **Token Store Architecture** - Reversible redaction, cross-session consistency
3. **Defense in Depth** - ML + patterns + checksums + dictionaries
4. **Local-First Option** - Self-host for air-gapped environments
5. **Audit Trail** - Hash-chained logs for compliance

---

## Next Steps

1. [ ] Ship GitHub Action (Week 1-2)
2. [ ] Submit Power Platform Connector (Week 3-4)
3. [ ] Deploy OpenAI Proxy (Week 5-6)
4. [ ] HN launch with all three
5. [ ] Microsoft for Startups application
6. [ ] First enterprise pilot

---

## ADDENDUM: Purview Connector for E3 Customers

**Added:** January 6, 2025  
**Status:** High Priority - Potential Primary Revenue Driver

---

### The E3 vs E5 Gap (The Opportunity)

| Feature | E3 (~$36/user/mo) | E5 (~$57/user/mo) |
|---------|-------------------|-------------------|
| MIP Labels (manual) | ✅ | ✅ |
| MIP Labels (auto) | ❌ Limited | ✅ Full |
| Sensitive Info Types | Basic built-in | Custom + ML |
| Auto-labeling policies | ❌ | ✅ |
| Trainable classifiers | ❌ | ✅ |
| Exact data match | ❌ | ✅ |

**The pain:** Healthcare orgs on E3 want auto-labeling but can't justify $21/user/month upgrade.

**Example:** 5,000 employee hospital × $21/user/month = **$1.26M/year** just for auto-labeling.

**scrubIQ wedge:** Third-party auto-labeler that works with E3 licenses at 70-90% less cost.

---

### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Microsoft 365 (E3)                                             │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  SharePoint  │  │   OneDrive   │  │   Exchange   │          │
│  │  Documents   │  │    Files     │  │    Emails    │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                   │
│         └────────────┬────┴────────────────┘                   │
│                      │                                          │
│                      ▼                                          │
│         ┌────────────────────────────┐                         │
│         │  Microsoft Graph API       │                         │
│         │  (Subscriptions/Webhooks)  │                         │
│         └────────────┬───────────────┘                         │
└──────────────────────┼──────────────────────────────────────────┘
                       │
                       │ New/modified file event
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  scrubIQ Purview Connector                                      │
│                                                                 │
│  1. Receive webhook: "Document created/modified"                │
│  2. Fetch document via Graph API                                │
│  3. Extract text (Office docs, PDFs, images via OCR)            │
│  4. Run PHI/PII detection (PHI-BERT, patterns, etc.)            │
│  5. Classify: PHI detected? → "Highly Confidential - PHI"       │
│  6. Apply MIP label via Graph API                               │
│  7. Log to audit trail                                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  Microsoft Purview (E3)                                         │
│                                                                 │
│  Labels now applied:                                            │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 🔴 Highly Confidential - PHI    (auto-applied by scrubIQ)│   │
│  │ 🟠 Confidential - PII           (auto-applied by scrubIQ)│   │
│  │ 🟡 Internal                     (auto-applied by scrubIQ)│   │
│  │ 🟢 Public                       (default)                │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  DLP policies now enforce based on labels                       │
│  (E3 DLP works fine once labels are applied!)                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

### Why This Works

**E3 HAS manual labels + DLP enforcement.** Customers CAN:
- Create sensitivity labels (Highly Confidential, Confidential, etc.)
- Apply labels manually
- Enforce DLP based on labels
- Block sharing of labeled docs externally

**E3 LACKS auto-labeling.** Customers CAN'T:
- Auto-apply labels based on content
- Use trainable classifiers
- Use exact data match

**scrubIQ fills exactly this gap** via Graph API label application, which works on E3.

---

### Product Features

| Feature | Description |
|---------|-------------|
| **Real-time Classification** | Webhook-triggered on file create/modify |
| **Batch Scanning** | "Scan this SharePoint site" overnight job |
| **Healthcare Classifiers** | PHI-BERT, MRN, NPI, DEA - stuff Purview doesn't have |
| **Label Mapping UI** | Map scrubIQ entity types → customer's MIP labels |
| **Audit Dashboard** | What was classified, when, by what rule |
| **Override Workflow** | User disagrees? Route to compliance for review |
| **Confidence Thresholds** | Only label if detection confidence > X% |
| **Entity Count Rules** | "Label as PHI if 3+ patient identifiers found" |

---

### Label Mapping UI

```
┌─────────────────────────────────────────────────────────────────┐
│  scrubIQ → Purview Label Mapping                    [Save]      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  When scrubIQ detects:              Apply this MIP label:       │
│                                                                 │
│  ┌─────────────────────────┐       ┌─────────────────────────┐ │
│  │ ☑ SSN                   │  ───► │ 🔴 Highly Confidential  │ │
│  │ ☑ Credit Card           │       │    - PHI                │ │
│  │ ☑ MRN                   │       └─────────────────────────┘ │
│  │ ☑ Medical Condition     │                                   │
│  │ ☑ Diagnosis             │                                   │
│  └─────────────────────────┘                                   │
│                                                                 │
│  ┌─────────────────────────┐       ┌─────────────────────────┐ │
│  │ ☑ Name                  │  ───► │ 🟠 Confidential         │ │
│  │ ☑ DOB                   │       │    - PII                │ │
│  │ ☑ Phone                 │       └─────────────────────────┘ │
│  │ ☑ Email                 │                                   │
│  │ ☑ Address               │                                   │
│  └─────────────────────────┘                                   │
│                                                                 │
│  ┌─────────────────────────┐       ┌─────────────────────────┐ │
│  │ ☐ No PHI/PII detected   │  ───► │ 🟢 General              │ │
│  └─────────────────────────┘       └─────────────────────────┘ │
│                                                                 │
│  Advanced: [Configure thresholds] [Entity count rules]          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

### Dashboard

```
┌─────────────────────────────────────────────────────────────────┐
│  scrubIQ Purview Dashboard                          [Settings]  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Today's Activity                                               │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌───────────┐ │
│  │   2,847     │ │    423      │ │     12      │ │    3      │ │
│  │  Scanned    │ │  Labeled    │ │  Escalated  │ │  Blocked  │ │
│  └─────────────┘ └─────────────┘ └─────────────┘ └───────────┘ │
│                                                                 │
│  Labels Applied (7 days)                                        │
│  ████████████████████████████ Highly Confidential  1,247        │
│  ██████████████████ Confidential  892                           │
│  ████████ Internal  423                                         │
│  ██ Public  156                                                 │
│                                                                 │
│  Top Sources                                                    │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 📁 /sites/ClinicalOps/Shared Documents     847 labeled  │   │
│  │ 📁 /sites/HR/Employee Records              423 labeled  │   │
│  │ 📁 /sites/Finance/Invoices                 312 labeled  │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  Recent Activity                                     [View All] │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 🔴 patient_records.xlsx    → Highly Confidential  2m ago │   │
│  │ 🟠 employee_list.docx      → Confidential         5m ago │   │
│  │ ⚠️ board_meeting.pptx      → NEEDS REVIEW        12m ago │   │
│  │ 🟢 marketing_copy.docx     → General             15m ago │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

### Graph API Integration

**Required Permissions:**

```json
{
  "requiredResourceAccess": [
    {
      "resourceAppId": "00000003-0000-0000-c000-000000000000",
      "resourceAccess": [
        { "id": "...", "type": "Role" },  // Files.Read.All
        { "id": "...", "type": "Role" },  // Files.ReadWrite.All
        { "id": "...", "type": "Role" },  // InformationProtectionPolicy.Read.All
        { "id": "...", "type": "Role" },  // Sites.Read.All
        { "id": "...", "type": "Role" }   // Subscription.Read.All (webhooks)
      ]
    }
  ]
}
```

**Label Application API:**

```http
PATCH https://graph.microsoft.com/v1.0/sites/{site-id}/drive/items/{item-id}
Content-Type: application/json

{
  "sensitivityLabel": {
    "labelId": "cb1234-highly-confidential-phi",
    "assignmentMethod": "privileged"
  }
}
```

This works on E3 licenses - no E5 required.

---

### Deployment Options

| Option | Description | Target Customer |
|--------|-------------|-----------------|
| **Cloud SaaS** | scrubIQ hosts, customer grants Graph permissions | SMB healthcare, quick deployment |
| **Customer Tenant** | Deploy as Azure Function in customer's Azure | Mid-market, data residency concerns |
| **On-Premises** | Docker/K8s behind customer firewall, Graph calls out | Enterprise, air-gapped requirements |

---

### Pricing Model

| Tier | Price | Includes |
|------|-------|----------|
| **Starter** | $2/user/month | Up to 100 users, 10K docs/month |
| **Professional** | $4/user/month | Unlimited users, 100K docs/month, batch scanning |
| **Enterprise** | $6/user/month | Unlimited everything, on-prem option, BAA, custom classifiers |

**Minimum:** $500/month (ensures serious customers only)

---

### ROI Calculator

```
Customer: Regional Hospital, 3,000 users on E3

Option A: Upgrade to E5 for auto-labeling
  $21/user/month × 3,000 users = $63,000/month = $756,000/year

Option B: Stay E3 + scrubIQ Purview Connector
  $4/user/month × 3,000 users = $12,000/month = $144,000/year

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Annual Savings: $612,000 (81% reduction)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Plus: Healthcare-specific classifiers Microsoft doesn't have
Plus: Better detection (PHI-BERT vs generic regex)
Plus: Unified audit trail across M365 + AI usage
```

---

### Competitive Analysis

| Capability | Microsoft E5 | scrubIQ | Trellix/Symantec |
|------------|--------------|---------|------------------|
| Auto-labeling | ✅ Generic | ✅ Healthcare-optimized | ✅ Generic |
| Custom classifiers | ✅ Trainable | ✅ PHI-BERT pre-trained | ✅ Rules-based |
| Healthcare entities | ⚠️ Basic (SSN, CC) | ✅ MRN, NPI, DEA, ICD-10, etc. | ⚠️ Basic |
| Works with E3 | ❌ | ✅ | ✅ |
| On-prem option | ❌ | ✅ | ✅ |
| Audit dashboard | ✅ Purview portal | ✅ Dedicated | ✅ |
| Price | +$21/user/mo | $4-6/user/mo | $8-15/user/mo |

**scrubIQ advantage:** Healthcare-specific + E3 compatible + cheapest.

---

### Implementation Phases

**Phase 1: MVP (4-6 weeks)**
- Graph API integration (webhooks + label application)
- SharePoint document scanning
- Basic label mapping UI
- Core healthcare classifiers (PHI-BERT, patterns)

**Phase 2: Production (6-8 weeks)**
- OneDrive support
- Exchange email scanning
- Batch scanner for existing content
- Audit dashboard
- Multi-tenant SaaS deployment

**Phase 3: Enterprise (8-12 weeks)**
- On-premises deployment option
- Custom classifier training
- Advanced rules engine
- SIEM integration
- SOC 2 Type II certification

---

### Go-to-Market

**Target Customers:**
- Healthcare systems on M365 E3 (500-10,000 users)
- Regional hospitals
- Medical groups / physician practices
- Health insurance companies
- Pharma/biotech (for clinical trial data)

**Sales Motion:**
1. Identify E3 healthcare orgs via LinkedIn/ZoomInfo
2. Lead with ROI calculator ("Save $500K vs E5 upgrade")
3. Pilot with one SharePoint site (prove value in 2 weeks)
4. Expand to full tenant

**Partners:**
- Microsoft Solution Partners (healthcare vertical)
- Healthcare IT consultants
- M365 migration firms (catch them during E3 deployment)

---

### Revised Launch Sequence

```
Phase 1: Developer Traction (Month 1-2)
├── GitHub Action (OSS goodwill, HN visibility)
├── OpenAI Proxy (developer adoption)
└── Power Platform Connector (enterprise foot in door)

Phase 2: Enterprise Revenue (Month 3-5)
├── Purview Connector MVP ← PRIMARY REVENUE DRIVER
├── First 3 pilot customers
├── Case study + ROI proof
└── Azure Marketplace listing

Phase 3: Platform Expansion (Month 6+)
├── Outlook/Word Add-ins
├── M365 Copilot integration
├── Microsoft Co-sell partnership
└── Series A fundraise (if needed)
```

---

### Why Purview Connector is the Money Maker

1. **Recurring per-user revenue** (not usage-based API calls)
2. **Clear ROI story** that sells itself (vs E5 upgrade cost)
3. **Sticky product** (once labels are flowing, they won't rip it out)
4. **Land and expand** (start with SharePoint → add OneDrive → add Exchange → add Copilot)
5. **Enterprise pricing** ($4-6/user × 1000s of users = real revenue)
6. **Healthcare moat** (PHI-BERT + medical entities = defensible differentiation)

---

### Financial Projections

| Milestone | Timeline | ARR |
|-----------|----------|-----|
| First 3 pilots | Month 4 | $0 (free pilots) |
| 5 paying customers (avg 1,000 users) | Month 6 | $240K |
| 15 customers | Month 12 | $720K |
| 50 customers | Month 24 | $2.4M |
| 150 customers | Month 36 | $7.2M |

**Assumptions:** $4/user avg, 1,000 user avg customer size, 80% annual retention

---

### Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Microsoft adds auto-labeling to E3 | Unlikely (E5 is cash cow), but our healthcare classifiers remain differentiated |
| Graph API rate limits | Batch processing, smart queuing, customer-tenant deployment option |
| HIPAA/BAA requirements | Offer on-prem deployment, sign BAAs, pursue HITRUST certification |
| Long enterprise sales cycles | Start with pilots, prove ROI fast, get champions |
| Competition from Trellix/Symantec | Healthcare focus + price advantage + modern UX |

---

*"E5 auto-labeling for E3 prices, built for healthcare."*

---

*"We make AI safe for healthcare."*
