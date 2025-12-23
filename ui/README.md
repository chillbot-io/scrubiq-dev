# Chief Resident UI

**Healthcare AI Privacy Infrastructure - Desktop Interface**

Detect and redact PHI/PII from clinical text before sending to LLMs. Local-first. HIPAA-conscious.

---

## Quick Start

### Prerequisites

- **Node.js 18+** ([download](https://nodejs.org/))
- **Python 3.11+** with the Chief Resident backend running

### 1. Start the Backend

```bash
cd /path/to/chief_resident
python -m uvicorn chief_resident.api.app:app --host 127.0.0.1 --port 8741
```

Wait for: `Uvicorn running on http://127.0.0.1:8741`

> ⚠️ First startup takes 2-3 minutes while ML models load.

### 2. Start the Frontend

```bash
cd /path/to/chief_resident/ui
npm install
npm run dev
```

### 3. Open the App

Go to **http://localhost:5173** in your browser.

---

## Usage

### Unlock the Vault

1. Enter a 6+ digit PIN
2. Click **Unlock Vault**
3. First time? This creates your vault. Remember your PIN.

### Send a Message

1. Type clinical text in the chat input
2. Press Enter or click Send
3. PHI is automatically detected and replaced with tokens

**Example input:**
```
Patient John Smith DOB 03/15/1985 SSN 123-45-6789
```

**Privacy Mode output:**
```
Patient [NAME_PATIENT] DOB [DATE_DOB] SSN [SSN]
```

### Privacy Toggle

- **Privacy Mode (ON):** Shows tokens like `[PATIENT_1]` - safe for screen sharing
- **Research Mode (OFF):** Shows original PHI with highlighting - for authorized review

### Lock the Session

Click the 🔒 padlock icon in the bottom-left to lock. Session auto-locks after 15 minutes of inactivity.

---

## What Gets Detected

| Type | Examples |
|------|----------|
| Names | Patient names, providers, relatives |
| SSN | Full (123-45-6789) and partial (last 4) |
| Dates | DOB, admission dates, any dates |
| Contact | Phone, fax, email |
| IDs | MRN, NPI, DEA, Medicare |
| Financial | Credit cards, account numbers |
| Location | Addresses, ZIP codes |

---

## Troubleshooting

### "Stuck on Unlocking..."
- Backend not running. Start it first (Step 1).
- Check terminal for errors.

### "3 minute delay on first message"
- Normal. ML models loading. Subsequent messages are fast.

### "404 errors in console"
- Check backend is on port 8741
- Check frontend proxy in `vite.config.ts`

### "Toggle buttons disappear when collapsed"
- Update to latest `styles.css`

---

## Architecture

```
┌─────────────┐     HTTP      ┌─────────────┐
│   Browser   │ ◄──────────► │   FastAPI   │
│  (React)    │  localhost    │  (Python)   │
│  port 5173  │    :8741      │  Detection  │
└─────────────┘               └─────────────┘
                                    │
                              ┌─────▼─────┐
                              │  SQLite   │
                              │ (SQLCipher)│
                              └───────────┘
```

- **Frontend:** React + TypeScript + Vite
- **Backend:** FastAPI + Python detection pipeline
- **Storage:** SQLCipher encrypted database
- **PHI:** Never leaves your machine

---

## Known Limitations (Beta)

- No conversation persistence (refresh = new session)
- No file upload UI yet
- Simulated LLM responses (real integration coming)
- Single conversation at a time

---

## Feedback

Found a bug? Something confusing?

1. Note what you did
2. Note what you expected
3. Note what actually happened
4. Tell Ben

---

**Chief Resident v1.0-beta** | December 2024
