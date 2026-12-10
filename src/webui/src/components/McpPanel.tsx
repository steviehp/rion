import { AnimatePresence, motion } from 'motion/react'
import {
  ChevronRight, ClipboardPaste, Globe, Loader2, Play, Plug, Plus, RefreshCw, Terminal, Trash2, X,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, type McpServer, type McpTool, type ToolCallResult } from '../lib/api'
import { SchemaForm, defaultsFor, missingRequired } from './SchemaForm'

const STATUS: Record<McpServer['status'], { dot: string; label: string }> = {
  connected: { dot: 'bg-emerald-400 shadow-[0_0_8px] shadow-emerald-400/60', label: 'Connected' },
  connecting: { dot: 'bg-amber-400 animate-pulse', label: 'Connecting…' },
  error: { dot: 'bg-rose-500', label: 'Error — retrying' },
  disabled: { dot: 'bg-zinc-500', label: 'Off' },
  idle: { dot: 'bg-zinc-500', label: 'Idle' },
}

// Well-known servers: one click fills the form (nothing runs until you press Connect).
const PRESETS = [
  { name: 'filesystem', cmd: 'npx -y @modelcontextprotocol/server-filesystem ~/Documents', hint: 'read & search files in a folder' },
  { name: 'fetch', cmd: 'uvx mcp-server-fetch', hint: 'fetch web pages as markdown' },
  { name: 'git', cmd: 'uvx mcp-server-git --repository ~/Projects/rion', hint: 'inspect a git repo' },
  { name: 'memory', cmd: 'npx -y @modelcontextprotocol/server-memory', hint: 'a persistent knowledge graph' },
]

const inputCls =
  'w-full rounded-xl border border-[var(--line)] bg-[var(--bg)]/60 px-3 py-2 text-[13.5px] outline-none transition-colors focus:border-violet-500/60'

function parsePairs(text: string, sep: '=' | ':'): Record<string, string> {
  const out: Record<string, string> = {}
  for (const line of text.split('\n')) {
    const i = line.indexOf(sep)
    if (i > 0) out[line.slice(0, i).trim()] = line.slice(i + 1).trim()
  }
  return out
}

function Switch({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button role="switch" aria-checked={on} onClick={() => onChange(!on)}
      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${on ? 'bg-gradient-to-r from-violet-500 to-cyan-400' : 'bg-[var(--line)]'}`}>
      <motion.span layout transition={{ type: 'spring', stiffness: 500, damping: 32 }}
        className={`absolute top-0.5 size-4 rounded-full bg-white shadow ${on ? 'right-0.5' : 'left-0.5'}`} />
    </button>
  )
}

function AddServer({ onDone }: { onDone: (servers: McpServer[]) => void }) {
  const [tab, setTab] = useState<'command' | 'url' | 'paste'>('command')
  const [name, setName] = useState('')
  const [cmd, setCmd] = useState('')
  const [env, setEnv] = useState('')
  const [url, setUrl] = useState('')
  const [transport, setTransport] = useState<'http' | 'sse'>('http')
  const [headers, setHeaders] = useState('')
  const [paste, setPaste] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const submit = async () => {
    setBusy(true)
    setErr(null)
    try {
      let r
      if (tab === 'paste') r = await api.mcpImport(paste)
      else if (tab === 'command') r = await api.mcpAdd(name.trim(), { command: cmd.trim(), env: parsePairs(env, '=') })
      else r = await api.mcpAdd(name.trim(), { url: url.trim(), transport, headers: parsePairs(headers, ':') })
      onDone(r.servers)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const tabs = [
    { id: 'command', icon: <Terminal size={13} />, label: 'Command' },
    { id: 'url', icon: <Globe size={13} />, label: 'URL' },
    { id: 'paste', icon: <ClipboardPaste size={13} />, label: 'Paste config' },
  ] as const

  return (
    <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
      className="overflow-hidden">
      <div className="mb-4 space-y-3 rounded-2xl border border-violet-500/30 bg-violet-500/[0.04] p-3.5">
        <div className="flex gap-1 rounded-xl bg-[var(--line)] p-1">
          {tabs.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)}
              className={`relative flex flex-1 items-center justify-center gap-1.5 rounded-lg py-1.5 text-[12.5px] font-medium transition-colors ${tab === t.id ? 'text-[var(--fg)]' : 'text-[var(--muted)] hover:text-[var(--fg)]'}`}>
              {tab === t.id && <motion.span layoutId="mcp-tab" className="absolute inset-0 rounded-lg bg-[var(--bg)] shadow-sm" />}
              <span className="relative flex items-center gap-1.5">{t.icon}{t.label}</span>
            </button>
          ))}
        </div>

        {tab !== 'paste' && (
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Name (e.g. github)" className={inputCls} />
        )}
        {tab === 'command' && (
          <>
            <input value={cmd} onChange={(e) => setCmd(e.target.value)} spellCheck={false}
              placeholder="npx -y @modelcontextprotocol/server-filesystem ~/Documents" className={`${inputCls} font-mono text-[12.5px]`} />
            <textarea value={env} onChange={(e) => setEnv(e.target.value)} rows={2} spellCheck={false}
              placeholder={'Environment, one per line (optional)\nGITHUB_TOKEN=…'} className={`${inputCls} font-mono text-[12.5px]`} />
            <div className="flex flex-wrap gap-1.5">
              {PRESETS.map((p) => (
                <button key={p.name} title={p.hint} onClick={() => { setName(p.name); setCmd(p.cmd) }}
                  className="rounded-full border border-[var(--line)] px-2.5 py-1 text-[11.5px] text-[var(--muted)] hover:border-violet-500/40 hover:text-[var(--fg)]">
                  {p.name}
                </button>
              ))}
            </div>
          </>
        )}
        {tab === 'url' && (
          <>
            <input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://example.com/mcp" spellCheck={false}
              className={`${inputCls} font-mono text-[12.5px]`} />
            <div className="flex gap-2 text-[12.5px]">
              {(['http', 'sse'] as const).map((t) => (
                <label key={t} className="flex cursor-pointer items-center gap-1.5 text-[var(--muted)]">
                  <input type="radio" checked={transport === t} onChange={() => setTransport(t)} className="accent-violet-500" />
                  {t === 'http' ? 'Streamable HTTP' : 'SSE (legacy)'}
                </label>
              ))}
            </div>
            <textarea value={headers} onChange={(e) => setHeaders(e.target.value)} rows={2} spellCheck={false}
              placeholder={'Headers, one per line (optional)\nAuthorization: Bearer …'} className={`${inputCls} font-mono text-[12.5px]`} />
          </>
        )}
        {tab === 'paste' && (
          <textarea value={paste} onChange={(e) => setPaste(e.target.value)} rows={7} spellCheck={false}
            placeholder={'Paste a Claude / Cursor MCP config:\n{\n  "mcpServers": {\n    "fetch": { "command": "uvx", "args": ["mcp-server-fetch"] }\n  }\n}'}
            className={`${inputCls} font-mono text-[12px]`} />
        )}

        {err && <p className="text-[12.5px] text-rose-400">{err}</p>}
        <div className="flex items-center justify-between gap-2">
          <p className="text-[11.5px] text-[var(--muted)]">Command servers run on this computer with your permissions.</p>
          <motion.button whileTap={{ scale: 0.97 }} disabled={busy} onClick={submit}
            className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-violet-500 to-cyan-500 px-3.5 py-2 text-[13px] font-medium text-white shadow-lg shadow-violet-500/20 disabled:opacity-50">
            {busy ? <Loader2 size={14} className="animate-spin" /> : <Plug size={14} />} Connect
          </motion.button>
        </div>
      </div>
    </motion.div>
  )
}

function ToolRow({ server, tool }: { server: string; tool: McpTool }) {
  const [open, setOpen] = useState(false)
  const [args, setArgs] = useState(() => defaultsFor(tool.input_schema))
  const [running, setRunning] = useState(false)
  const [res, setRes] = useState<ToolCallResult | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const run = async () => {
    const miss = missingRequired(tool.input_schema, args)
    if (miss) { setErr(miss); return }
    setErr(null); setRunning(true); setRes(null)
    try { setRes(await api.mcpCall(server, tool.name, args)) } catch (e) { setErr((e as Error).message) } finally { setRunning(false) }
  }

  return (
    <div className="rounded-xl border border-transparent transition-colors hover:border-[var(--line)]">
      <button onClick={() => setOpen((o) => !o)} className="flex w-full items-start gap-2 px-2.5 py-2 text-left">
        <motion.span animate={{ rotate: open ? 90 : 0 }} className="mt-0.5 text-[var(--muted)]"><ChevronRight size={13} /></motion.span>
        <div className="min-w-0">
          <div className="font-mono text-[12.5px] text-[var(--fg)]">{tool.name}</div>
          {tool.description && <div className="line-clamp-2 text-[12px] leading-snug text-[var(--muted)]">{tool.description}</div>}
        </div>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden">
            <div className="space-y-2.5 px-2.5 pb-3 pl-7">
              <SchemaForm schema={tool.input_schema} value={args} onChange={setArgs} />
              <div className="flex items-center gap-2">
                <button onClick={run} disabled={running}
                  className="flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-2.5 py-1.5 text-[12.5px] font-medium hover:border-violet-500/40 disabled:opacity-50">
                  {running ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} />} Try it
                </button>
                <span className="font-mono text-[11px] text-[var(--muted)]" title="Name Rion uses to call this tool">{tool.model_name}</span>
              </div>
              {err && <p className="text-[12px] text-rose-400">{err}</p>}
              {res && (
                <pre className={`max-h-56 overflow-auto whitespace-pre-wrap rounded-xl bg-[var(--line)] p-2.5 font-mono text-[12px] ${res.ok ? '' : 'text-rose-400'}`}>
                  {res.text || '(empty)'}
                  <span className="mt-1 block text-[11px] text-[var(--muted)]">{res.ok ? 'ok' : 'error'} · {res.ms} ms</span>
                </pre>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

function ServerCard({ s, onChange }: { s: McpServer; onChange: (servers: McpServer[]) => void }) {
  const [open, setOpen] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [busy, setBusy] = useState(false)
  const st = STATUS[s.status]
  const act = async (fn: () => Promise<{ servers: McpServer[] }>) => {
    setBusy(true)
    try { onChange((await fn()).servers) } catch { /* the next poll shows the state */ } finally { setBusy(false) }
  }
  const what = s.config.url ?? [s.config.command, ...(s.config.args ?? [])].join(' ')

  return (
    <motion.div layout initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.97 }}
      className="overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--panel)]">
      <div className="flex items-center gap-3 px-3.5 py-3">
        <button onClick={() => setOpen((o) => !o)} className="flex min-w-0 flex-1 items-center gap-3 text-left">
          <span className={`size-2 shrink-0 rounded-full ${st.dot}`} />
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="truncate text-[14px] font-medium">{s.name}</span>
              <span className="rounded-md bg-[var(--line)] px-1.5 py-0.5 text-[10.5px] font-medium uppercase tracking-wide text-[var(--muted)]">{s.transport}</span>
            </div>
            <div className="truncate text-[12px] text-[var(--muted)]">
              {st.label}{s.status === 'connected' ? ` · ${s.tools.length} tool${s.tools.length === 1 ? '' : 's'}` : ''}
              {s.calls ? ` · ${s.calls} call${s.calls === 1 ? '' : 's'}` : ''}
            </div>
          </div>
        </button>
        <button title="Reconnect" disabled={busy || s.disabled} onClick={() => act(() => api.mcpReconnect(s.name))}
          className="rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)] disabled:opacity-30">
          <RefreshCw size={14} className={s.status === 'connecting' ? 'animate-spin' : ''} />
        </button>
        <Switch on={!s.disabled} onChange={(v) => act(() => api.mcpToggle(s.name, v))} />
      </div>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden">
            <div className="space-y-2 border-t border-[var(--line)] px-2 py-2.5">
              <div className="truncate px-2.5 font-mono text-[11.5px] text-[var(--muted)]" title={what}>{what}</div>
              {s.error && (
                <div className="mx-1.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-2.5 text-[12px] text-rose-400">
                  {s.error}
                  {s.log_tail && <pre className="mt-1.5 max-h-32 overflow-auto whitespace-pre-wrap font-mono text-[11px] opacity-80">{s.log_tail}</pre>}
                </div>
              )}
              {s.tools.map((t) => <ToolRow key={t.name} server={s.name} tool={t} />)}
              <div className="flex justify-end px-1.5 pt-1">
                {confirm ? (
                  <span className="flex items-center gap-2 text-[12px]">
                    Remove {s.name}?
                    <button onClick={() => act(() => api.mcpRemove(s.name))} className="rounded-lg bg-rose-500/90 px-2.5 py-1 font-medium text-white">Remove</button>
                    <button onClick={() => setConfirm(false)} className="rounded-lg px-2 py-1 text-[var(--muted)] hover:text-[var(--fg)]">Cancel</button>
                  </span>
                ) : (
                  <button onClick={() => setConfirm(true)} className="flex items-center gap-1 rounded-lg px-2 py-1 text-[12px] text-[var(--muted)] hover:text-rose-400">
                    <Trash2 size={12} /> Remove
                  </button>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  )
}

export function McpPanel({ servers, configPath, onChange, onClose }: {
  servers: McpServer[]; configPath: string; onChange: (s: McpServer[]) => void; onClose: () => void
}) {
  const [adding, setAdding] = useState(servers.length === 0)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  const connected = servers.filter((s) => s.status === 'connected')
  const toolCount = connected.reduce((n, s) => n + s.tools.length, 0)

  return (
    <>
      <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}
        className="fixed inset-0 z-40 bg-black/30 backdrop-blur-[2px]" />
      <motion.aside initial={{ x: '100%' }} animate={{ x: 0 }} exit={{ x: '100%' }}
        transition={{ type: 'spring', stiffness: 380, damping: 38 }}
        className="fixed inset-y-0 right-0 z-50 flex w-[min(480px,100vw)] flex-col border-l border-[var(--line)] bg-[var(--bg)]/95 shadow-2xl backdrop-blur-2xl">
        <div className="flex items-start gap-3 px-5 pb-3 pt-5">
          <div className="grid size-9 place-items-center rounded-xl bg-gradient-to-br from-violet-500 to-cyan-400 text-white shadow-lg shadow-violet-500/25">
            <Plug size={17} />
          </div>
          <div className="min-w-0 flex-1">
            <h2 className="text-[17px] font-semibold tracking-tight">MCP servers</h2>
            <p className="text-[12.5px] text-[var(--muted)]">
              {connected.length} connected · {toolCount} tool{toolCount === 1 ? '' : 's'} Rion can use
            </p>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]"><X size={18} /></button>
        </div>
        <div className="flex-1 overflow-y-auto px-5 pb-5">
          {!adding && (
            <motion.button whileTap={{ scale: 0.98 }} onClick={() => setAdding(true)}
              className="mb-4 flex w-full items-center justify-center gap-2 rounded-2xl border border-dashed border-[var(--line)] py-3 text-[13.5px] font-medium text-[var(--muted)] transition-colors hover:border-violet-500/50 hover:text-[var(--fg)]">
              <Plus size={16} /> Add a server
            </motion.button>
          )}
          <AnimatePresence>{adding && <AddServer onDone={(s) => { onChange(s); setAdding(false) }} />}</AnimatePresence>
          <div className="space-y-2.5">
            <AnimatePresence initial={false}>
              {servers.map((s) => <ServerCard key={s.name} s={s} onChange={onChange} />)}
            </AnimatePresence>
          </div>
          {servers.length === 0 && !adding && (
            <p className="py-10 text-center text-[13px] text-[var(--muted)]">No servers yet.</p>
          )}
          <p className="mt-6 text-center text-[11px] text-[var(--muted)]">
            Saved to <span className="font-mono">{configPath}</span> · same format as Claude Desktop
          </p>
        </div>
      </motion.aside>
    </>
  )
}
