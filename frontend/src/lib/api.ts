// Client for rion_web.py. Chat streams as Server-Sent Events over a POST.

export type ChatEvent =
  | { type: 'token'; t: string }
  | { type: 'source'; file: string; score: number }
  | { type: 'websource'; url: string; title: string }
  | { type: 'reset'; reason: string }
  | { type: 'fact'; field: string; entities: string }
  | { type: 'note'; text: string }
  | { type: 'stats'; tokens: number; tps: number }
  | { type: 'done'; secs?: number; trace_id?: string; memory?: string }
  | { type: 'error'; message: string }
  | { type: 'tool'; phase: 'start'; server: string; tool: string; args: Record<string, unknown>; by: 'user' | 'model' }
  | { type: 'tool'; phase: 'end'; server: string; tool: string; ok: boolean; text: string; ms: number; by: 'user' | 'model' }

export interface McpTool {
  name: string
  title?: string | null
  description: string
  input_schema: JsonSchema
  model_name: string
}
export interface McpServer {
  name: string
  transport: 'stdio' | 'http' | 'sse'
  status: 'idle' | 'connecting' | 'connected' | 'error' | 'disabled'
  error: string | null
  log_tail: string
  tools: McpTool[]
  server_info: { name?: string; version?: string } | null
  calls: number
  disabled: boolean
  config: { command?: string; args?: string[]; url?: string; env?: Record<string, string>; headers?: Record<string, string> }
}
export interface JsonSchema {
  type?: string | string[]
  properties?: Record<string, JsonSchema>
  required?: string[]
  description?: string
  enum?: unknown[]
  default?: unknown
  items?: JsonSchema
  title?: string
}
export interface ToolCallResult { ok: boolean; is_error: boolean; text: string; ms: number }
export interface AttachedTool { server: string; tool: string; args: Record<string, unknown> }

export type ModelState = 'down' | 'loading' | 'ready' | 'busy' | 'error'

export interface Status {
  state: ModelState
  error: string | null
  ckpt: string
  think: boolean
  device: string
  log: string[]
}

export interface ModelInfo { id: string; name: string; size: string; think: boolean }

export interface SystemInfo {
  heal: null | { step: number; max_steps: number; tok_s: number; loss: number; active: boolean; age_s: number }
  gpus: { index: number; name: string; mem_used: number; mem_total: number; util: number }[]
}

export interface LiveSettings {
  temp: number; top_k: number; max_new: number; repetition_penalty: number; min_p: number; dry: number
  k: number; min_score: number; no_facts: boolean; no_tools: boolean; no_memory: boolean
}
export interface Settings {
  live: LiveSettings
  spec: Record<keyof LiveSettings, { min: number | null; max: number | null; default: number | boolean; type: string }>
  ckpt: string; think: boolean; gpu: string; heal_active: boolean; settings_path: string; mcp_path: string
  version: string; changelog: { version: string; date: string; title: string; notes: string[] }[]
  research: ResearchSettings
  cloud: CloudSettings
}

export interface CloudSettings {
  enabled: boolean; url: string; model: string
  ready: boolean; why: string; has_key: boolean; key_path: string
}

export interface Lessons {
  days: number; turns: number; enabled: boolean; tips: string[]
  routes: Record<string, number>; outcomes: Record<string, number>; median_secs: Record<string, number>
  tools_used: Record<string, number>; tools_never_used: string[]
  web_retry: { tries: number; rescued: number }; thought_retries: number
  gaps: { topic: string; count: number; examples: string[] }[]; rated_down: number
  prompt?: { turns: number; median_tokens?: number; median_prefill_ms?: number; max_fill?: number; trimmed?: number }
}

export interface ResearchSettings {
  depth: number; max_topics: number; k: number; section_len: number; summary: boolean; temp: number
  citations: 'numbers' | 'names'; save_traces: boolean; style: 'deep' | 'short'; web: boolean; usage_log: boolean
}
export interface DocMeta { id: string; title: string; kind: 'doc' | 'research'; created: string; updated: string; words: number; question?: string | null }
export interface Doc {
  id: string; title: string; content: string; kind: 'doc' | 'research'; created: string; updated: string
  meta: { question?: string; sources?: { n: number; file?: string | null; url?: string | null; title: string }[]; secs?: number; sections?: number; model?: string; settings?: ResearchSettings; from?: string; trace_id?: string | null }
}
/** A `/` command for the chat box, from skills/*.md. */
export interface Skill { name: string; description: string; action: 'prompt' | 'research' | 'doc'; placeholder: string; template: string }
export interface NoteInfo { file: string; title: string; folder: string }
export interface Note { file: string; title: string; content: string }
export interface Reindex { state: 'idle' | 'running' | 'done' | 'error'; message: string; t: number }

export type ResearchEvent =
  | { type: 'stage'; text: string }
  | { type: 'plan'; entities: string[]; sections: { title: string; group: string | null }[] }
  | { type: 'section'; i: number; phase: 'start' }
  | { type: 'section'; i: number; phase: 'end'; text: string }
  | { type: 'source'; i: number; file: string; score: number }
  | { type: 'token'; i: number; t: string }
  | { type: 'summary'; t: string }
  | { type: 'done'; doc_id: string; secs: number; trace_id: string | null }
  | { type: 'error'; message: string }

async function getJSON<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`)
  return r.json() as Promise<T>
}

async function postJSON<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error((j as { error?: string }).error ?? `HTTP ${r.status}`)
  return j as T
}

export const api = {
  status: () => getJSON<Status>('/api/status'),
  models: () => getJSON<{ models: ModelInfo[] }>('/api/models').then((r) => r.models),
  system: () => getJSON<SystemInfo>('/api/system'),
  setModel: (ckpt: string, think?: boolean, gpu?: string) => postJSON('/api/model', { ckpt, think, gpu }),
  clear: () => postJSON('/api/clear', {}),
  settings: () => getJSON<Settings>('/api/settings'),
  saveSettings: (live: Partial<LiveSettings>) => postJSON<{ ok: boolean; applied_now: boolean }>('/api/settings', { live }),
  saveResearch: (research: Partial<ResearchSettings>) => postJSON<{ research: ResearchSettings }>('/api/settings', { research }),
  docs: () => getJSON<{ docs: DocMeta[] }>('/api/docs').then((r) => r.docs),
  doc: (id: string) => getJSON<Doc>(`/api/docs/${id}`),
  saveDoc: (d: Partial<Doc>) => postJSON<Doc>('/api/docs/save', d),
  deleteDoc: (id: string) => postJSON('/api/docs/delete', { id }),
  docToNotes: (id: string) => postJSON<{ file: string }>('/api/docs/to-notes', { id }),
  reindex: () => getJSON<Reindex>('/api/reindex'),
  skills: () => getJSON<{ skills: Skill[] }>('/api/skills').then((r) => r.skills),
  rate: (id: string, rating: number) => postJSON<{ ok: boolean }>('/api/rate', { id, rating }),
  traces: () => getJSON<{ total: number; up: number; down: number; dir: string }>('/api/traces'),
  lessons: () => getJSON<Lessons>('/api/lessons'),
  saveCloud: (cloud: Partial<Pick<CloudSettings, 'enabled' | 'url' | 'model'>>) => postJSON<{ ok: boolean }>('/api/settings', { cloud }),
  askCloud: (message: string) => postJSON<{ text: string; model: string; ms: number }>('/api/cloud', { message }),
  remember: (text: string, question?: string, chat?: string) =>
    postJSON<{ ok: boolean; action: 'new' | 'same' | 'replaced'; file: string; message: string }>('/api/remember', { text, question, chat }),
  forget: (file: string) => postJSON<{ ok: boolean; file: string }>('/api/forget', { file }),
  notes: () => getJSON<{ notes: NoteInfo[] }>('/api/notes').then((r) => r.notes),
  note: (file: string) => getJSON<Note>(`/api/note?file=${encodeURIComponent(file)}`),
  mcp: () => getJSON<{ servers: McpServer[]; config_path: string }>('/api/mcp'),
  mcpAdd: (name: string, config: Record<string, unknown>) => postJSON<{ servers: McpServer[] }>('/api/mcp/add', { name, config }),
  mcpImport: (json: string) => postJSON<{ added: string[]; skipped: string[]; servers: McpServer[] }>('/api/mcp/import', { json }),
  mcpRemove: (name: string) => postJSON<{ servers: McpServer[] }>('/api/mcp/remove', { name }),
  mcpToggle: (name: string, enabled: boolean) => postJSON<{ servers: McpServer[] }>('/api/mcp/toggle', { name, enabled }),
  mcpReconnect: (name: string) => postJSON<{ servers: McpServer[] }>('/api/mcp/reconnect', { name }),
  importPdf: (data: string) => postJSON<{ title: string; content: string; pages: number }>('/api/import/pdf', { data }),
  speech: () => getJSON<{ available: boolean }>('/api/speech').then((r) => r.available),
  transcribe: (pcm: string, rate: number) => postJSON<{ text: string }>('/api/transcribe', { pcm, rate }).then((r) => r.text),
  mcpCall: (server: string, tool: string, args: Record<string, unknown>) =>
    postJSON<ToolCallResult>('/api/mcp/call', { server, tool, args }),
}

/** Waits (up to timeoutMs) for the model to be ready -- e.g. while it drains a stopped answer. */
export async function waitReady(timeoutMs = 90_000): Promise<Status> {
  const t0 = Date.now()
  for (;;) {
    const s = await api.status()
    if (s.state === 'ready') return s
    if (s.state === 'error' || s.state === 'down' || Date.now() - t0 > timeoutMs)
      throw new Error(s.error ?? `model is ${s.state}`)
    await new Promise((r) => setTimeout(r, 500))
  }
}

/** POSTs JSON and calls onEvent for each SSE event until the stream ends or is aborted. */
export async function streamSSE<E>(url: string, body: unknown, onEvent: (e: E) => void, signal?: AbortSignal) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })
  if (!r.ok || !r.body) {
    const j = await r.json().catch(() => ({}))
    throw new Error((j as { error?: string }).error ?? `HTTP ${r.status}`)
  }
  const reader = r.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let i: number
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const frame = buf.slice(0, i)
      buf = buf.slice(i + 2)
      const data = frame.split('\n').filter((l) => l.startsWith('data: ')).map((l) => l.slice(6)).join('')
      if (data) onEvent(JSON.parse(data) as E)
    }
  }
}

/** POSTs a message and calls onEvent for each SSE event until done/error/abort. */
/** A text file dropped into the composer; Rion answers from it instead of the vault. */
export interface AttachedFile { name: string; text: string }

export async function streamChat(message: string, onEvent: (e: ChatEvent) => void, signal: AbortSignal,
  tool?: AttachedTool | null, regenerate = false, file?: AttachedFile | null) {
  const r = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, tool: tool ?? undefined, regenerate: regenerate || undefined, file: file ?? undefined }),
    signal,
  })
  if (!r.ok || !r.body) {
    const j = await r.json().catch(() => ({}))
    throw new Error((j as { error?: string }).error ?? `HTTP ${r.status}`)
  }
  const reader = r.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let i: number
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const frame = buf.slice(0, i)
      buf = buf.slice(i + 2)
      const data = frame.split('\n').filter((l) => l.startsWith('data: ')).map((l) => l.slice(6)).join('')
      if (data) onEvent(JSON.parse(data) as ChatEvent)
    }
  }
}
