# Chief Resident Frontend Audit

## Executive Summary

The frontend is **80% ready for beta launch**. The architecture is solid, but there are several UX gaps, missing error states, and polish items that would hurt first impressions. This audit covers critical bugs, UX issues, missing features, and release blockers.

---

## 🔴 Critical Issues (Release Blockers)

### 1. No Error Boundary
**Location:** Entire app  
**Impact:** Any React error crashes the whole app with a white screen  
**Fix:** Add `<ErrorBoundary>` component at App root

```tsx
// components/ErrorBoundary.tsx
class ErrorBoundary extends React.Component {
  state = { hasError: false, error: null };
  
  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }
  
  render() {
    if (this.state.hasError) {
      return (
        <div className="h-screen flex items-center justify-center bg-zinc-950">
          <div className="text-center">
            <h1 className="text-xl text-red-400 mb-2">Something went wrong</h1>
            <button onClick={() => window.location.reload()}>Reload</button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
```

### 2. No Offline/Network Error Handling
**Location:** `api.ts`, all API calls  
**Impact:** If backend is down, user sees cryptic errors or nothing  
**Fix:** Add global fetch wrapper with retry + offline detection

```tsx
// In App.tsx
const [isOffline, setIsOffline] = useState(!navigator.onLine);

useEffect(() => {
  window.addEventListener('online', () => setIsOffline(false));
  window.addEventListener('offline', () => setIsOffline(true));
}, []);

// Show banner when offline
{isOffline && <OfflineBanner />}
```

### 3. No Loading State for Conversation History
**Location:** `handleSelectConversation` in `App.tsx`  
**Impact:** When clicking a conversation, nothing happens for 1-2 seconds  
**Fix:** Add loading spinner while fetching conversation

### 4. Session Timeout Not Handled
**Location:** All authenticated API calls  
**Impact:** If session expires, user gets 401 errors everywhere  
**Fix:** Intercept 401 in API client, redirect to lock screen

```typescript
async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  // ... existing code ...
  
  if (response.status === 401) {
    window.dispatchEvent(new CustomEvent('session-expired'));
    throw new ApiError(401, 'Session expired');
  }
}
```

---

## 🟠 UX Issues (Should Fix Before Launch)

### 5. No Confirmation for Delete
**Location:** `Sidebar.tsx` - handleDelete  
**Impact:** One misclick deletes a conversation forever  
**Fix:** Add confirmation dialog

```tsx
const [deleteTarget, setDeleteTarget] = useState<string | null>(null);

// Show modal: "Delete this conversation? This cannot be undone."
```

### 6. Privacy Mode Toggle is Confusing
**Location:** `ChatArea.tsx`  
**Problem:** "Privacy Mode ON" shows tokens, "Privacy Mode OFF" shows original - this is backwards from user mental model  
**Current behavior:**
- Privacy ON → Shows `[PATIENT_1]` tokens
- Privacy OFF → Shows "John Smith" original

**Expected behavior:** 
- "Show Original" toggle → Shows original PHI
- Default → Shows redacted tokens

**Fix:** Rename to "Show Original" or "Research Mode" toggle

### 7. No Feedback When Models Are Loading
**Location:** `InputArea.tsx`  
**Impact:** User can't type for 10-30 seconds after unlock, no explanation  
**Current:** Input just disabled  
**Fix:** Show explicit loading state with progress

```tsx
{!modelsReady && (
  <div className="text-sm text-amber-500 mb-2">
    Loading detection models... This takes 10-30 seconds on first use.
  </div>
)}
```

### 8. Empty Sidebar Groups Still Show Headers
**Location:** `Sidebar.tsx`  
**Impact:** Shows "Yesterday" with nothing under it  
**Status:** ✅ Fixed in latest version (groups.filter)

### 9. No Keyboard Shortcuts
**Location:** Entire app  
**Missing:**
- `Cmd+N` - New chat
- `Cmd+,` - Settings
- `Cmd+K` - Quick search conversations
- `Escape` - Close modals

### 10. Drag Overlay Position Wrong
**Location:** `InputArea.tsx` line 291  
**Issue:** `absolute inset-0` positions relative to parent, not viewport  
**Fix:** Use `fixed` or ensure parent has `relative`

---

## 🟡 Missing Features (Nice to Have)

### 11. No Search/Filter Conversations
**Location:** Sidebar  
**Impact:** Users with 50+ conversations can't find anything  
**Fix:** Add search input at top of sidebar

### 12. No Message Editing
**Location:** MessageBubble  
**Impact:** Typo in question = start over  
**Fix:** Add edit button on user messages (re-run redaction)

### 13. No Copy Conversation/Export
**Location:** ChatArea  
**Impact:** Can't export conversation for records  
**Fix:** Add "Export as PDF/Markdown" button

### 14. No Dark/Light Mode Toggle
**Location:** Settings  
**Impact:** Some users prefer light mode  
**Current:** Hard-coded dark theme  
**Note:** Low priority - dark mode is fine for healthcare

### 15. No Token Management UI
**Location:** Settings or dedicated page  
**Impact:** Can't see/manage stored token mappings  
**API exists:** `getTokens()`, `deleteToken()`  
**Fix:** Add "Token Vault" section in settings

### 16. Redaction Panel UX Issues
**Location:** `RedactionPanel.tsx`  
- Clicking a token should highlight it in the message
- Should group by entity type with collapse
- No search/filter

### 17. No Typing Indicator
**Location:** ChatArea  
**Impact:** Long responses have no feedback during generation  
**Current:** Text just streams in  
**Fix:** Add "Claude is typing..." indicator before first token

---

## 🔵 Code Quality Issues

### 18. Inconsistent Provider/Model Handling
**Location:** Multiple files  
**Issue:** `selectedProvider` passed around but sometimes ignored
```tsx
// InputArea.tsx - has selectedProvider but doesn't use it
// MessageBubble.tsx - uses selectedProvider for display only
// ChatArea.tsx - passes both to chatStream correctly
```

### 19. Message Type Mismatch
**Location:** `api.ts` vs components  
**Issue:** `Message` interface has `role: 'user' | 'assistant'` but backend can send `'system'`

### 20. Memory Leak in Polling
**Location:** `App.tsx` - model ready polling  
**Issue:** If component unmounts during interval, could leak  
**Current:** Cleanup exists but could race  
**Fix:** Use `useRef` for mounted state

### 21. No Request Deduplication
**Location:** `Sidebar.tsx` - loadConversations  
**Issue:** Multiple useEffects can trigger simultaneous fetches  
**Fix:** Add request deduplication or loading flag

### 22. LocalStorage Keys Not Namespaced
**Location:** `App.tsx` - greeting cache  
**Current:** `chief-resident-greeting`  
**Risk:** Collision with other apps  
**Fix:** Already namespaced, but consider adding version

---

## 🟢 What's Working Well

1. **Streaming chat** - Smooth SSE implementation
2. **File upload with progress** - Good polling and status updates  
3. **Privacy mode toggle** - Core functionality works
4. **Responsive layout** - Sidebar collapse works
5. **Authentication flow** - PIN entry is solid
6. **Dark theme** - Consistent styling
7. **TypeScript types** - Good API type coverage
8. **Component structure** - Clean separation

---

## Recommended Priority Order

### Before Beta (This Week)
1. ✅ Error boundary
2. ✅ Delete confirmation  
3. ✅ Session timeout handling
4. ✅ Loading state for conversation fetch
5. ✅ Models loading feedback

### Before Public Launch
6. Rename Privacy Mode toggle
7. Keyboard shortcuts
8. Search conversations
9. Export conversations
10. Token management UI

### Post-Launch
11. Message editing
12. Typing indicator
13. Redaction panel improvements
14. Light mode (if requested)

---

## Quick Wins (< 30 min each)

| Issue | File | Effort |
|-------|------|--------|
| Delete confirmation | Sidebar.tsx | 15 min |
| Loading indicator on conversation select | App.tsx | 10 min |
| Models loading message | InputArea.tsx | 10 min |
| Offline banner | App.tsx | 20 min |
| Typing indicator | ChatArea.tsx | 15 min |

---

## Estimated Effort

| Category | Issues | Est. Hours |
|----------|--------|------------|
| Critical | 4 | 4-6h |
| UX Issues | 6 | 6-8h |
| Missing Features | 7 | 16-24h |
| Code Quality | 5 | 3-4h |
| **Total** | **22** | **29-42h** |

---

*Audit completed: January 2026*
