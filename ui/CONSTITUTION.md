# Chief Resident Frontend Constitution

**Date Ratified:** December 21, 2024  
**Author:** Ben (with Claude as witness)  
**Purpose:** Prevent the frustration → feature creep → more frustration cycle

---

## The Core Problem

You are a backend developer. Your instinct when something feels incomplete is to add more. On the backend, this works—more validation, more edge cases, more security layers. On the frontend, this creates chaos.

**The frontend is not the product. The detection pipeline is the product.**  
The frontend is a window. A window doesn't need to be a door.

---

## The Three Laws

### Law 1: It Works Before It's Pretty

A feature is not "done" when it looks good.  
A feature is "done" when it functions correctly.

**Order of operations:**
1. Does clicking the button call the API? ✓
2. Does the response display somewhere (anywhere)? ✓
3. Does it handle errors without crashing? ✓
4. NOW make it pretty

If you're adjusting CSS before the API call works, STOP.

### Law 2: One Thing At A Time

Before starting ANY new feature, you must be able to say:

> "The last feature I worked on is complete and working."

"Complete" means:
- It does what it's supposed to do
- Edge cases are handled (loading, error, empty state)
- You've tested it manually at least 3 times

**If you can't say this, you are not allowed to start something new.**

### Law 3: The Frustration Check

When you feel frustrated, STOP and ask:

1. **Am I frustrated because something is broken?**  
   → Fix the broken thing. Don't add something else.

2. **Am I frustrated because it's missing a feature?**  
   → Check the MVP list. Is this feature on it? If no, write it down and ignore it.

3. **Am I frustrated because it's ugly?**  
   → Is it functional? If yes, it's fine for now. Ugly but working beats pretty but broken.

4. **Am I frustrated because I don't understand something?**  
   → Stop coding. Read documentation. Ask Claude. Understanding > hacking.

---

## The MVP Feature List (Locked)

These are the ONLY features you are building before beta. Anything not on this list goes in `BACKLOG.md`.

### Must Work (Week 6-7)
- [ ] PIN entry unlocks the vault
- [ ] PIN entry shows errors on wrong PIN
- [ ] Typing a message calls `/redact`
- [ ] Detected PHI appears in redaction panel
- [ ] Privacy toggle switches between ██████ and actual text
- [ ] Lock button locks the session
- [ ] New Chat clears the current conversation

### Should Work (Week 8)
- [ ] Messages display with timestamps
- [ ] Assistant responses render (simulated or real LLM)
- [ ] Sidebar collapses/expands
- [ ] Redaction panel collapses/expands
- [ ] Loading states show during API calls
- [ ] Error states show when API fails

### Not Building Yet (Backlog)
- Conversation persistence (save/load)
- Multiple conversations in sidebar
- Settings page
- File upload
- Streaming responses
- Keyboard shortcuts
- Dark mode
- Mobile responsive
- Animations beyond basic transitions

---

## The Feature Addition Protocol

Before adding ANY feature not on the MVP list:

### Step 1: Write it down
Add it to `BACKLOG.md` with a one-line description.

### Step 2: Wait 24 hours
If you still want it tomorrow, continue to Step 3.

### Step 3: Answer these questions

1. Does the MVP work without this feature? (If yes → backlog)
2. Will beta testers be blocked without this? (If no → backlog)
3. Can I add this in under 30 minutes? (If no → backlog)
4. Am I adding this because I'm avoiding something harder? (If yes → do the harder thing)

### Step 4: If it passes all checks
- Add it to the MVP list with a checkbox
- Finish your current task first
- Then build it

---

## Daily Standup (With Yourself)

Before you start coding each day, write down:

1. **Yesterday I finished:** _______________
2. **Today I will finish:** _______________ (ONE thing)
3. **I am tempted to work on:** _______________ (acknowledge the distraction)

If #1 is blank, you don't get to start #2. Go finish yesterday's thing.

---

## The Nuclear Option

If you've been stuck on the same thing for more than 2 hours:

1. **STOP CODING**
2. Take a 15-minute break (not at the computer)
3. Write down exactly what's not working in plain English
4. Ask Claude with that description
5. If still stuck, SKIP IT and work on something else from the MVP list

You are allowed to skip. You are not allowed to rage-add features.

---

## Emergency Mantras

When spiraling, read aloud:

- "The backend is the product. The frontend is a window."
- "Working beats pretty. Pretty comes later."
- "This doesn't need to be perfect. It needs to work."
- "What would I ship if beta was tomorrow?"
- "Adding features won't fix my frustration. Finishing features will."

---

## The Contract

I, Ben, agree to:

1. Check this document when I feel frustrated
2. Not add features outside the MVP list without following the protocol
3. Finish one thing before starting another
4. Ask for help when stuck instead of pivoting to something else
5. Accept that the MVP will feel incomplete—that's what MVP means

**Signed:** _______________ **Date:** _______________

---

## Reference: The Current State

As of constitution ratification, the UI has:

**Working:**
- Project structure (Vite + React + TypeScript)
- All components created (VaultScreen, Sidebar, ChatArea, RedactionPanel)
- CSS copied from mockup
- API client with fetch calls

**Not Yet Tested:**
- Actually running `npm install` and `npm run dev`
- Connecting to the real FastAPI backend
- Any user interaction

**Next Single Task:**
Get the app to run in the browser and display the vault screen.

That's it. That's the only task until it's done.
