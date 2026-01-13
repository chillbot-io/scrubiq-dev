/**
 * API client for Chief Resident FastAPI backend.
 * 
 * In development: Vite proxies /api/* to localhost:8741
 * In production: FastAPI serves both API (/api/*) and static files
 */

// API base - always /api (works in both dev and prod)
const API_BASE = '/api';

// Types matching FastAPI schemas
export interface StatusResponse {
  initialized: boolean;
  unlocked: boolean;
  timeout_remaining: number | null;
  tokens_count: number;
  review_pending: number;
  models_ready: boolean;
  models_loading: boolean;
  // Model preloading (happens during PIN entry)
  preload_complete: boolean;
  // Vault status for UI messaging
  is_new_vault: boolean;
  vault_needs_upgrade: boolean;
}

export interface RedactResponse {
  redacted_text: string;
  // FIX: Include normalized input so spans can be correctly aligned
  // Span positions are relative to normalized text, not original
  normalized_input: string;
  spans: SpanInfo[];
  tokens_created: string[];
  needs_review: ReviewInfo[];
  processing_time_ms: number;
}

export interface SpanInfo {
  start: number;
  end: number;
  text: string;
  entity_type: string;
  confidence: number;
  detector: string;
  token: string | null;
}

export interface ReviewInfo {
  id: string;
  token: string;
  type: string;
  confidence: number;
  reason: string;
  context_redacted: string;
  suggested: string;
}

export interface RestoreResponse {
  restored_text: string;
  tokens_restored: string[];
  unknown_tokens: string[];
}

export interface TokenInfo {
  token: string;
  type: string;
  safe_harbor: string;
}

export interface FileInfo {
  name: string;
  size: number;
  pages?: number;
  phiCount: number;
  jobId?: string;  // For downloading redacted image
  hasRedactedImage?: boolean;
}

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  redacted_content?: string;
  // FIX: Normalized content for proper span alignment
  // Spans are detected on normalized text, must use this for slicing
  normalized_content?: string;
  spans?: SpanInfo[];
  timestamp: Date;
  // File attachments (for display)
  files?: FileInfo[];
  // Pending state for user-side loading
  isPending?: boolean;
}

// API Error
export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = 'ApiError';
  }
}

// Session expired event - listen for this in App.tsx
export const SESSION_EXPIRED_EVENT = 'chief-resident-session-expired';

// Get CSRF token from cookie for double-submit protection
function getCsrfToken(): string | null {
  const match = document.cookie.match(/(?:^|;\s*)csrf_token=([^;]*)/);
  return match ? decodeURIComponent(match[1]) : null;
}

// Store CSRF token from unlock response (also set as cookie by server)
let _csrfToken: string | null = null;

export function setCsrfToken(token: string | null): void {
  _csrfToken = token;
}

async function request<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE}${endpoint}`;

  // Build headers with CSRF token for state-changing requests
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(options.headers as Record<string, string>),
  };

  // Add CSRF token for state-changing methods (POST, PUT, DELETE, PATCH)
  const method = options.method?.toUpperCase() || 'GET';
  if (['POST', 'PUT', 'DELETE', 'PATCH'].includes(method)) {
    const csrfToken = _csrfToken || getCsrfToken();
    if (csrfToken) {
      headers['X-CSRF-Token'] = csrfToken;
    }
  }

  const response = await fetch(url, {
    ...options,
    headers,
  });

  // Handle session timeout
  if (response.status === 401) {
    window.dispatchEvent(new CustomEvent(SESSION_EXPIRED_EVENT));
    throw new ApiError(401, 'Session expired - please unlock again');
  }

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
    throw new ApiError(response.status, error.detail || `HTTP ${response.status}`);
  }

  return response.json();
}

// Auth
export async function getStatus(): Promise<StatusResponse> {
  return request('/status');
}

export async function unlock(pin: string): Promise<{ success: boolean; error?: string; csrf_token?: string }> {
  const response = await request<{ success: boolean; error?: string; csrf_token?: string }>('/unlock', {
    method: 'POST',
    body: JSON.stringify({ pin }),
  });

  // Store CSRF token on successful unlock
  if (response.success && response.csrf_token) {
    setCsrfToken(response.csrf_token);
  }

  return response;
}

export async function lock(): Promise<{ success: boolean }> {
  const response = await request<{ success: boolean }>('/lock', { method: 'POST' });

  // Clear CSRF token on lock
  setCsrfToken(null);

  return response;
}

// Core
export async function redact(text: string): Promise<RedactResponse> {
  return request('/redact', {
    method: 'POST',
    body: JSON.stringify({ text }),
  });
}

export async function restore(
  text: string,
  mode: 'redacted' | 'safe_harbor' | 'research' = 'research'
): Promise<RestoreResponse> {
  return request('/restore', {
    method: 'POST',
    body: JSON.stringify({ text, mode }),
  });
}

// Chat (full flow: redact → LLM → restore)
export interface ChatRequest {
  text: string;
  model?: string;
  provider?: string;
  conversation_id?: string;
  file_ids?: string[];  // Job IDs of uploaded files to include as context
}

export interface ChatResponse {
  user_redacted: string;
  // FIX: Include normalized input for proper span alignment in UI
  user_normalized: string;
  assistant_redacted: string;
  assistant_restored: string;
  model: string;
  provider: string;
  tokens_used: number;
  latency_ms: number;
  spans: SpanInfo[];
  conversation_id: string | null;
  error: string | null;
}

export async function chat(
  text: string,
  model: string = 'claude-3.5-sonnet',
  provider?: string,
  conversationId?: string,
  fileIds?: string[]
): Promise<ChatResponse> {
  return request('/chat', {
    method: 'POST',
    body: JSON.stringify({ 
      text, 
      model, 
      provider,
      conversation_id: conversationId,
      file_ids: fileIds,
    }),
  });
}

// Streaming chat events
export interface StreamRedactionEvent {
  type: 'redaction';
  user_original: string;  // Original text before redaction (for privacy mode OFF)
  user_redacted: string;
  user_normalized: string;
  spans: SpanInfo[];
  conversation_id: string;
}

export interface StreamTokenEvent {
  type: 'token';
  text: string;
}

export interface StreamDoneEvent {
  type: 'done';
  assistant_redacted: string;
  assistant_restored: string;
  assistant_spans?: SpanInfo[];
}

export interface StreamErrorEvent {
  type: 'error';
  error: string;
  error_type: string;
}

export type StreamEvent = StreamRedactionEvent | StreamTokenEvent | StreamDoneEvent | StreamErrorEvent;

/**
 * Streaming chat - returns an async iterator of events.
 */
export async function* chatStream(
  text: string,
  model: string = 'claude-3.5-sonnet',
  provider?: string,
  conversationId?: string,
  fileIds?: string[]
): AsyncGenerator<StreamEvent> {
  const url = `${API_BASE}/chat/stream`;
  
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      model,
      provider,
      conversation_id: conversationId,
      file_ids: fileIds,
    }),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Stream failed' }));
    throw new ApiError(response.status, error.detail || `HTTP ${response.status}`);
  }

  const reader = response.body?.getReader();
  if (!reader) throw new Error('No response body');

  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    
    // Parse SSE events
    const lines = buffer.split('\n');
    buffer = lines.pop() || ''; // Keep incomplete line in buffer

    for (const line of lines) {
      if (line.startsWith('data: ')) {
        try {
          const event = JSON.parse(line.slice(6)) as StreamEvent;
          yield event;
        } catch {
          // Ignore parse errors
        }
      }
    }
  }
}

// Conversations
export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ConversationDetail extends Conversation {
  messages: MessageResponse[];
}

export interface MessageResponse {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  redacted_content: string | null;
  normalized_content: string | null;
  spans: SpanInfo[] | null;
  model: string | null;
  provider: string | null;
  created_at: string;
}

export async function getConversations(limit: number = 50): Promise<Conversation[]> {
  return request(`/conversations?limit=${limit}`);
}

export async function createConversation(title?: string): Promise<Conversation> {
  return request('/conversations', {
    method: 'POST',
    body: JSON.stringify({ title: title || 'New conversation' }),
  });
}

export async function getConversation(id: string): Promise<ConversationDetail> {
  return request(`/conversations/${id}`);
}

export async function updateConversation(id: string, title: string): Promise<Conversation> {
  return request(`/conversations/${id}`, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  });
}

export async function deleteConversation(id: string): Promise<{ success: boolean }> {
  return request(`/conversations/${id}`, { method: 'DELETE' });
}

// Providers
export interface ProvidersResponse {
  available: string[];
  models: Record<string, string[]>;
}

export async function getProviders(): Promise<ProvidersResponse> {
  return request('/providers');
}

// Tokens
export async function getTokens(): Promise<TokenInfo[]> {
  return request('/tokens');
}

export async function deleteToken(token: string): Promise<{ success: boolean }> {
  const encoded = encodeURIComponent(token);
  return request(`/tokens/${encoded}`, { method: 'DELETE' });
}

// Health check
export async function healthCheck(): Promise<boolean> {
  try {
    await request('/health');
    return true;
  } catch {
    return false;
  }
}

// Greeting
export interface GreetingResponse {
  greeting: string;
  cached: boolean;
}

export async function getGreeting(): Promise<GreetingResponse> {
  return request('/greeting');
}

// File Upload
export interface UploadResponse {
  job_id: string;
  filename: string;
  status: string;
}

export interface UploadStatusResponse {
  job_id: string;
  filename: string;
  status: 'uploading' | 'queued' | 'loading_models' | 'processing' | 'extracting' | 'ocr' | 'detecting' | 'complete' | 'failed';
  progress: number;
  pages_total: number | null;
  pages_processed: number | null;
  phi_count: number | null;
  error: string | null;
}

export interface UploadResultResponse {
  job_id: string;
  filename: string;
  redacted_text: string;
  spans: SpanInfo[];
  pages: number;
  processing_time_ms: number;
  ocr_confidence: number | null;
  has_redacted_image: boolean;
}

/**
 * Upload a file for processing.
 * Returns immediately with job_id - poll with getUploadStatus for progress.
 */
export async function uploadFile(
  file: File,
  conversationId?: string
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  if (conversationId) {
    formData.append('conversation_id', conversationId);
  }

  const url = `${API_BASE}/upload`;
  const response = await fetch(url, {
    method: 'POST',
    body: formData,
    // Don't set Content-Type - browser sets it with boundary for multipart
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Upload failed' }));
    throw new ApiError(response.status, error.detail || `HTTP ${response.status}`);
  }

  return response.json();
}

/**
 * Get upload job status (for polling).
 */
export async function getUploadStatus(jobId: string): Promise<UploadStatusResponse> {
  return request(`/uploads/${jobId}`);
}

/**
 * Get upload result (only available when status is 'complete').
 */
export async function getUploadResult(jobId: string): Promise<UploadResultResponse> {
  return request(`/uploads/${jobId}/result`);
}

/**
 * Get URL for downloading redacted image.
 * Only available when upload result has_redacted_image is true.
 */
export function getRedactedImageUrl(jobId: string): string {
  return `${API_BASE}/uploads/${jobId}/image`;
}

/**
 * List all upload jobs.
 */
export async function listUploads(conversationId?: string): Promise<UploadStatusResponse[]> {
  const query = conversationId ? `?conversation_id=${conversationId}` : '';
  return request(`/uploads${query}`);
}

// Settings
export interface SettingsResponse {
  confidence_threshold: number;
  safe_harbor: boolean;
  coreference: boolean;
  entity_types: string[] | null;
  exclude_types: string[] | null;
  allowlist: string[];
  review_threshold: number;
  device: string;
  llm_provider: string;
  llm_model: string;
}

export interface SettingsUpdateRequest {
  confidence_threshold?: number;
  safe_harbor?: boolean;
  coreference?: boolean;
  entity_types?: string[] | null;
  exclude_types?: string[] | null;
  allowlist?: string[];
  review_threshold?: number;
  device?: string;
  llm_provider?: string;
  llm_model?: string;
}

export interface EntityTypesResponse {
  types: string[];
  categories: Record<string, string[]>;
}

export interface ProviderInfo {
  name: string;
  models: string[];
  default_model: string;
  env_var: string;
  available: boolean;
  docs: string;
}

export interface ProvidersDetailResponse {
  providers: Record<string, ProviderInfo>;
}

export interface ThresholdsResponse {
  global: number;
  review: number;
  per_type: Record<string, number>;
}

/**
 * Get current settings.
 */
export async function getSettings(): Promise<SettingsResponse> {
  return request('/settings');
}

/**
 * Update settings (partial update).
 */
export async function updateSettings(settings: SettingsUpdateRequest): Promise<SettingsResponse> {
  return request('/settings', {
    method: 'PUT',
    body: JSON.stringify(settings),
  });
}

/**
 * Get available entity types organized by category.
 */
export async function getEntityTypes(): Promise<EntityTypesResponse> {
  return request('/settings/entity-types');
}

/**
 * Get available LLM providers and models.
 */
export async function getProvidersDetail(): Promise<ProvidersDetailResponse> {
  return request('/settings/providers');
}

/**
 * Get current allowlist.
 */
export async function getAllowlist(): Promise<string[]> {
  return request('/settings/allowlist');
}

/**
 * Update allowlist.
 */
export async function updateAllowlist(
  action: 'add' | 'remove' | 'set',
  values: string[]
): Promise<{ success: boolean; count: number; allowlist: string[] }> {
  return request('/settings/allowlist', {
    method: 'POST',
    body: JSON.stringify({ action, values }),
  });
}

/**
 * Get detection thresholds.
 */
export async function getThresholds(): Promise<ThresholdsResponse> {
  return request('/settings/thresholds');
}

/**
 * Update detection thresholds.
 */
export async function updateThresholds(
  thresholds: { global?: number; review?: number; per_type?: Record<string, number> }
): Promise<ThresholdsResponse> {
  return request('/settings/thresholds', {
    method: 'PUT',
    body: JSON.stringify(thresholds),
  });
}

// =============================================================================
// MEMORY & SEARCH (Claude-like recall)
// =============================================================================

export interface SearchResult {
  content: string;
  conversation_id: string;
  conversation_title: string;
  role: 'user' | 'assistant';
  relevance: number;
  created_at: string;
}

export interface Memory {
  id: string;
  conversation_id: string;
  entity_token: string | null;
  fact: string;
  category: string;
  confidence: number;
  source_message_id: string | null;
  created_at: string;
}

export interface MemoryStats {
  total: number;
  by_category: Record<string, number>;
  top_entities: Record<string, number>;
}

/**
 * Search across all conversations using full-text search.
 * Returns messages matching the query, ranked by relevance.
 */
export async function searchConversations(
  query: string,
  limit: number = 10,
  excludeCurrent: boolean = true
): Promise<SearchResult[]> {
  const params = new URLSearchParams({
    q: query,
    limit: limit.toString(),
    exclude_current: excludeCurrent.toString(),
  });
  return request(`/search?${params}`);
}

/**
 * Get stored memories (extracted facts from conversations).
 */
export async function getMemories(options?: {
  entityToken?: string;
  category?: string;
  limit?: number;
  minConfidence?: number;
}): Promise<Memory[]> {
  const params = new URLSearchParams();
  if (options?.entityToken) params.set('entity_token', options.entityToken);
  if (options?.category) params.set('category', options.category);
  if (options?.limit) params.set('limit', options.limit.toString());
  if (options?.minConfidence) params.set('min_confidence', options.minConfidence.toString());
  
  const query = params.toString();
  return request(`/memories${query ? `?${query}` : ''}`);
}

/**
 * Manually add a memory.
 */
export async function addMemory(
  fact: string,
  category: string = 'general',
  entityToken?: string,
  confidence: number = 0.9,
  conversationId?: string
): Promise<Memory> {
  const params = conversationId ? `?conversation_id=${conversationId}` : '';
  return request(`/memories${params}`, {
    method: 'POST',
    body: JSON.stringify({
      fact,
      category,
      entity_token: entityToken,
      confidence,
    }),
  });
}

/**
 * Delete a specific memory.
 */
export async function deleteMemory(memoryId: string): Promise<{ success: boolean }> {
  return request(`/memories/${memoryId}`, { method: 'DELETE' });
}

/**
 * Get memory statistics.
 */
export async function getMemoryStats(): Promise<MemoryStats> {
  return request('/memories/stats');
}

/**
 * Extract memories from a conversation.
 * Uses LLM to analyze and extract structured facts.
 */
export async function extractMemories(
  conversationId: string
): Promise<{ conversation_id: string; memories_extracted: number }> {
  return request(`/memories/extract/${conversationId}`, { method: 'POST' });
}
