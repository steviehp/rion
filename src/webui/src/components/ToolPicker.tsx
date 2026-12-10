import { AnimatePresence, motion } from 'motion/react'
import { Plug, Search, Settings2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { McpServer, McpTool } from '../lib/api'

export function ToolPicker({ servers, onPick, onManage, disabled }: {
  servers: McpServer[]; onPick: (server: string, tool: McpTool) => void; onManage: () => void; disabled?: boolean
}) {
  const [open, setOpen] = useState(false)
  const [q, setQ] = useState('')
  const box = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])
  useEffect(() => { if (open) setTimeout(() => input.current?.focus(), 50) }, [open])

  const groups = useMemo(() => {
    const needle = q.trim().toLowerCase()
    return servers
      .filter((s) => s.status === 'connected')
      .map((s) => ({
        server: s.name,
        tools: s.tools.filter((t) => !needle || `${s.name} ${t.name} ${t.description}`.toLowerCase().includes(needle)),
      }))
      .filter((g) => g.tools.length)
  }, [servers, q])
  const total = servers.filter((s) => s.status === 'connected').reduce((n, s) => n + s.tools.length, 0)

  return (
    <div ref={box} className="relative">
      <motion.button whileTap={{ scale: 0.9 }} disabled={disabled} onClick={() => setOpen((o) => !o)}
        title="Use an MCP tool"
        className={`grid size-9 place-items-center rounded-full transition-colors disabled:opacity-30 ${open ? 'bg-violet-500/15 text-violet-400' : 'text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]'}`}>
        <Plug size={17} />
      </motion.button>
      <AnimatePresence>
        {open && (
          <motion.div initial={{ opacity: 0, y: 8, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.98 }} transition={{ duration: 0.15 }}
            className="absolute bottom-12 left-0 z-30 w-[min(380px,80vw)] overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--bg)]/95 shadow-2xl backdrop-blur-xl">
            <div className="flex items-center gap-2 border-b border-[var(--line)] px-3 py-2.5">
              <Search size={14} className="text-[var(--muted)]" />
              <input ref={input} value={q} onChange={(e) => setQ(e.target.value)} placeholder={`Search ${total} tools…`}
                className="flex-1 bg-transparent text-[13.5px] outline-none placeholder:text-[var(--muted)]" />
            </div>
            <div className="max-h-72 overflow-y-auto p-1.5">
              {groups.map((g) => (
                <div key={g.server} className="mb-1">
                  <div className="px-2.5 pb-1 pt-1.5 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">{g.server}</div>
                  {g.tools.map((t) => (
                    <button key={t.name} onClick={() => { onPick(g.server, t); setOpen(false); setQ('') }}
                      className="block w-full rounded-xl px-2.5 py-1.5 text-left hover:bg-[var(--line)]">
                      <div className="font-mono text-[12.5px]">{t.name}</div>
                      {t.description && <div className="line-clamp-1 text-[11.5px] text-[var(--muted)]">{t.description}</div>}
                    </button>
                  ))}
                </div>
              ))}
              {total === 0 && (
                <p className="px-3 py-5 text-center text-[13px] text-[var(--muted)]">No MCP servers connected yet.</p>
              )}
              {total > 0 && groups.length === 0 && (
                <p className="px-3 py-5 text-center text-[13px] text-[var(--muted)]">No tools match “{q}”.</p>
              )}
            </div>
            <button onClick={() => { onManage(); setOpen(false) }}
              className="flex w-full items-center gap-2 border-t border-[var(--line)] px-3.5 py-2.5 text-[13px] text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">
              <Settings2 size={14} /> Manage MCP servers
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
