# Chief Resident UI - Beta Checklist

**Target:** February 16, 2026  
**Rule:** Complete each phase IN ORDER. No skipping ahead.

---

## Phase 1: It Runs (Days 1-2)

Do not write any new code until all boxes are checked.

- [ ] `npm install` completes without errors
- [ ] `npm run dev` starts the dev server
- [ ] Browser opens to localhost:5173
- [ ] Vault screen displays (brass lock, PIN input, button)
- [ ] No console errors in browser DevTools

**Phase 1 complete when:** You see the vault screen with no red errors.

---

## Phase 2: Auth Works (Days 3-4)

- [ ] FastAPI backend runs on port 8741
- [ ] Typing PIN and clicking Unlock calls `/unlock` API
- [ ] Wrong PIN shows error message
- [ ] Correct PIN shows main app (3-column layout)
- [ ] Lock button calls `/lock` API
- [ ] Lock button returns to vault screen

**Phase 2 complete when:** You can unlock, see the app, and lock again.

---

## Phase 3: Redaction Works (Days 5-7)

- [ ] Typing a message and pressing Enter/Send calls `/redact` API
- [ ] User message appears in chat area
- [ ] Detected PHI replaced with tokens: `[PATIENT_1]`, `[SSN_1]`, etc.
- [ ] Detected entities appear in right panel (RedactionPanel)
- [ ] Confidence bars show in redaction panel
- [ ] Token names match between message and panel

**Phase 3 complete when:** You type "Patient John Smith SSN 123-45-6789" and see `[PATIENT_1]` and `[SSN_1]` in the message.

---

## Phase 4: Privacy Toggle Works (Days 8-9)

- [ ] Privacy toggle is visible in header
- [ ] Toggle ON (Privacy Mode, default): Shows tokens `[PATIENT_1]` - context preserved, PHI hidden
- [ ] Toggle OFF (Research Mode): Shows actual PHI with highlighting - for authorized review only
- [ ] Redaction panel shows original values only in Research Mode

**Phase 4 complete when:** You can switch between seeing `[PATIENT_1]` and seeing "John Smith" highlighted.

---

## Phase 5: Core Polish (Days 10-12)

- [ ] Loading state shows while API calls are in progress
- [ ] Error state shows if API call fails
- [ ] Empty state shows when no messages yet
- [ ] New Chat button clears messages and redaction panel
- [ ] Sidebar collapse/expand works
- [ ] Redaction panel collapse/expand works
- [ ] Message timestamps display correctly

**Phase 5 complete when:** All happy paths AND error paths work.

---

## Phase 6: Simulated Response (Days 13-14)

- [ ] After user message, a simulated assistant response appears
- [ ] Assistant response mentions how many entities were redacted
- [ ] Messages alternate user/assistant correctly

**Phase 6 complete when:** It feels like a conversation (even if LLM is fake).

---

## Beta Ready Checklist

Before giving to testers:

- [ ] All Phase 1-6 boxes checked
- [ ] Tested on Windows
- [ ] Tested on Mac (if available)
- [ ] No console errors during normal use
- [ ] App doesn't crash on any normal flow
- [ ] README exists with install instructions

---

## DO NOT TOUCH UNTIL AFTER BETA

These features are **OFF LIMITS** until beta testers confirm core works.

### UI Features (Backlog)
- [ ] Conversation persistence (save/load chats)
- [ ] Multiple conversations in sidebar (switching between chats)
- [ ] Settings page
- [ ] File upload UI
- [ ] Streaming responses (tokens appear as they arrive)
- [ ] Keyboard shortcuts
- [ ] Dark mode
- [ ] Mobile responsive
- [ ] Animations beyond basic transitions
- [ ] Export conversation
- [ ] Copy button for redacted text
- [ ] Entity type filters in redaction panel
- [ ] Search within conversations

### Backend Integration (Backlog)
- [ ] Real LLM integration (Claude/Ollama)
- [ ] Conversation storage in SQLite
- [ ] Audit log viewer
- [ ] Review queue for low-confidence detections
- [ ] Allowlist management UI

### Desktop App (After UI Beta)
- [ ] Electron/Tauri shell
- [ ] PyInstaller backend bundle
- [ ] Sidecar process management
- [ ] Native installers (Windows/Mac/Linux)
- [ ] Auto-update mechanism
- [ ] Code signing

---

## The Rules

1. **No skipping phases.** Phase 3 doesn't start until Phase 2 is 100% checked.

2. **No backlog items.** If you catch yourself working on something from "DO NOT TOUCH" - stop immediately, add a note to BACKLOG.md, return to your current phase.

3. **Stuck for 2 hours?** Ask for help. Don't pivot to a different feature.

4. **Frustrated?** Read CONSTITUTION.md. Then take a break. Then come back.

5. **"But it would be quick to just..."** No. Write it in BACKLOG.md. Return to current phase.

---

## Progress Tracker

| Phase | Started | Completed | Notes |
|-------|---------|-----------|-------|
| 1. It Runs | | | |
| 2. Auth Works | | | |
| 3. Redaction Works | | | |
| 4. Privacy Toggle | | | |
| 5. Core Polish | | | |
| 6. Simulated Response | | | |
| Beta Ready | | | |

---

## Definition of Done

**Beta is ready when:**
- A tester can install it following the README
- They can unlock with a PIN
- They can type a clinical note with PHI
- They see PHI replaced with tokens
- They can toggle to see original PHI (research mode)
- They can lock the session
- Nothing crashes

**Beta is NOT:**
- Pretty
- Feature-complete
- Ready for real patients
- Perfect

Beta is: **proof that the core concept works.**
