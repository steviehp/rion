import { AnimatePresence, motion } from 'motion/react'
import { FileText, MessageSquare, Moon, PanelLeftClose, Pencil, Pin, PinOff, Plug, Plus, Search, Settings, Sun, Telescope, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, type McpServer, type SystemInfo } from '../lib/api'
import type { Chat } from '../lib/chats'
import type { View } from '../App'

function groupLabel(iso: string) {
  const d = new Date(iso), now = new Date()
  const days = Math.floor((now.setHours(0, 0, 0, 0) - new Date(d).setHours(0, 0, 0, 0)) / 864e5)
  return days <= 0 ? 'Today' : days === 1 ? 'Yesterday' : days < 7 ? 'This week' : 'Older'
}

function HealCard() {
  const [sys, setSys] = useState<SystemInfo | null>(null)
  useEffect(() => {
    let live = true
    const tick = () => api.system().then((s) => live && setSys(s)).catch(() => {})
    tick()
    const t = setInterval(tick, 15000)
    return () => { live = false; clearInterval(t) }
  }, [])
  const h = sys?.heal
  if (!h) return null
  const pct = Math.min(100, (h.step / h.max_steps) * 100)
  const etaDays = h.tok_s ? ((h.max_steps - h.step) * 4096) / h.tok_s / 86400 : 0
  return (
    <div className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-3">
      <div className="flex items-center gap-2 text-[12px]">
        <span className={`size-1.5 rounded-full ${h.active ? 'bg-emerald-400 shadow-[0_0_8px] shadow-emerald-400' : 'bg-zinc-500'}`} />
        <span className="font-medium">Rion-4B healing</span>
        <span className="ml-auto tabular-nums text-[var(--muted)]">{pct.toFixed(1)}%</span>
      </div>
      <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-[var(--line)]">
        <motion.div className="h-full rounded-full bg-gradient-to-r from-violet-500 to-cyan-400"
          initial={{ width: 0 }} animate={{ width: `${pct}%` }} transition={{ duration: 1, ease: 'easeOut' }} />
      </div>
      <div className="mt-1.5 flex justify-between text-[11px] tabular-nums text-[var(--muted)]">
        <span>step {h.step.toLocaleString()}</span>
        <span>{h.active ? `~${etaDays.toFixed(1)} days left` : 'stopped'}</span>
      </div>
    </div>
  )
}

const VIEWS: { v: View; label: string; icon: React.ReactNode }[] = [
  { v: 'chat', label: 'Chat', icon: <MessageSquare size={15} /> },
  { v: 'docs', label: 'Documents', icon: <FileText size={15} /> },
  { v: 'research', label: 'Research', icon: <Telescope size={15} /> },
]

export function Sidebar({ chats, activeId, onSelect, onNew, onDelete, onRename, onPin, onCollapse, dark, onTheme, mcpServers, onOpenMcp, onSearch, onSettings, view, onView }: {
  chats: Chat[]; activeId: string | null; onSelect: (id: string) => void; onNew: () => void
  onDelete: (id: string) => void; onRename: (id: string, title: string) => void; onPin: (id: string) => void
  onCollapse: () => void; dark: boolean; onTheme: () => void
  mcpServers: McpServer[]; onOpenMcp: () => void; onSearch: () => void; onSettings: () => void
  view: View; onView: (v: View) => void
}) {
  const connected = mcpServers.filter((s) => s.status === 'connected').length
  const failing = mcpServers.some((s) => s.status === 'error')
  const [renaming, setRenaming] = useState<string | null>(null)
  const groups = new Map<string, Chat[]>()
  if (chats.some((c) => c.pinned)) groups.set('Pinned', [])
  for (const c of chats) {
    const g = c.pinned ? 'Pinned' : groupLabel(c.created)
    groups.set(g, [...(groups.get(g) ?? []), c])
  }
  return (
    <aside className="flex h-full w-[272px] shrink-0 flex-col border-r border-[var(--line)] bg-[var(--panel)] backdrop-blur-xl">
      <div className="flex items-center gap-2.5 px-4 pb-3 pt-4">
        <div className="orb size-6 rounded-full" />
        <span className="text-[17px] font-semibold tracking-tight">Rion</span>
        <button onClick={onCollapse} title="Hide sidebar" className="ml-auto rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">
          <PanelLeftClose size={17} />
        </button>
      </div>
      <div className="px-3">
        <motion.button whileTap={{ scale: 0.98 }} onClick={onNew}
          className="flex w-full items-center gap-2 rounded-xl border border-[var(--line)] px-3 py-2.5 text-[14px] font-medium transition-colors hover:border-violet-500/40 hover:bg-violet-500/5">
          <Plus size={16} /> New chat
        </motion.button>
        <button onClick={onSearch}
          className="mt-1.5 flex w-full items-center gap-2 rounded-xl px-3 py-2 text-[13.5px] text-[var(--muted)] transition-colors hover:bg-[var(--line)] hover:text-[var(--fg)]">
          <Search size={15} /> Search
          <kbd className="ml-auto rounded-md border border-[var(--line)] px-1.5 py-0.5 font-mono text-[10.5px]">Ctrl K</kbd>
        </button>
        <div className="mt-2 flex gap-1 rounded-xl bg-[var(--line)]/60 p-1">
          {VIEWS.map((x) => (
            <button key={x.v} onClick={() => onView(x.v)} title={x.label}
              className={`relative flex flex-1 items-center justify-center gap-1.5 rounded-lg py-1.5 text-[12px] font-medium ${view === x.v ? 'text-[var(--fg)]' : 'text-[var(--muted)] hover:text-[var(--fg)]'}`}>
              {view === x.v && <motion.span layoutId="side-view" className="absolute inset-0 rounded-lg bg-[var(--bg)] shadow-sm" />}
              <span className="relative flex items-center gap-1.5">{x.icon}{x.label === 'Documents' ? 'Docs' : x.label}</span>
            </button>
          ))}
        </div>
      </div>
      <nav className="mt-3 flex-1 overflow-y-auto px-2">
        {[...groups.entries()].map(([g, cs]) => (
          <div key={g} className="mb-3">
            <div className="px-2.5 pb-1 pt-2 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">{g}</div>
            <AnimatePresence initial={false}>
              {cs.map((c) => (
                <motion.div key={c.id} layout initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, height: 0 }}
                  className={`group relative flex cursor-pointer items-center gap-2 rounded-xl px-2.5 py-2 text-[13.5px] transition-colors ${c.id === activeId && view === 'chat' ? 'bg-[var(--line)] text-[var(--fg)]' : 'text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]'}`}
                  onClick={() => onSelect(c.id)}>
                  {c.id === activeId && view === 'chat' && <motion.span layoutId="active-chat" className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-gradient-to-b from-violet-500 to-cyan-400" />}
                  <MessageSquare size={14} className="shrink-0 opacity-60" />
                  {renaming === c.id ? (
                    <input autoFocus defaultValue={c.title} onClick={(e) => e.stopPropagation()}
                      onBlur={(e) => { onRename(c.id, e.target.value); setRenaming(null) }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') e.currentTarget.blur()
                        else if (e.key === 'Escape') { e.currentTarget.value = c.title; e.currentTarget.blur() }
                      }}
                      className="min-w-0 flex-1 rounded-md bg-[var(--bg)] px-1.5 py-0.5 text-[13px] text-[var(--fg)] outline-none ring-1 ring-violet-500/50" />
                  ) : (
                    <span className="truncate" onDoubleClick={(e) => { e.stopPropagation(); setRenaming(c.id) }}>{c.title}</span>
                  )}
                  {renaming !== c.id && (
                    <span className="ml-auto hidden shrink-0 items-center group-hover:flex [@media(hover:none)]:flex">
                      <button title={c.pinned ? 'Unpin' : 'Pin to top'} onClick={(e) => { e.stopPropagation(); onPin(c.id) }}
                        className="rounded-md p-1 text-[var(--muted)] hover:text-[var(--fg)]">{c.pinned ? <PinOff size={13} /> : <Pin size={13} />}</button>
                      <button title="Rename" onClick={(e) => { e.stopPropagation(); setRenaming(c.id) }}
                        className="rounded-md p-1 text-[var(--muted)] hover:text-[var(--fg)]"><Pencil size={13} /></button>
                      <button title="Delete chat" onClick={(e) => { e.stopPropagation(); onDelete(c.id) }}
                        className="rounded-md p-1 text-[var(--muted)] hover:text-rose-400"><Trash2 size={13} /></button>
                    </span>
                  )}
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        ))}
        {chats.length === 0 && <p className="px-3 py-6 text-center text-[13px] text-[var(--muted)]">No chats yet</p>}
      </nav>
      <div className="space-y-2.5 p-3">
        <button onClick={onOpenMcp}
          className="group flex w-full items-center gap-2.5 rounded-2xl border border-[var(--line)] bg-[var(--panel)] px-3 py-2.5 text-left transition-colors hover:border-violet-500/40">
          <span className="grid size-7 place-items-center rounded-lg bg-gradient-to-br from-violet-500/20 to-cyan-400/20 text-violet-400">
            <Plug size={14} />
          </span>
          <span className="min-w-0 flex-1">
            <span className="block text-[13px] font-medium">MCP servers</span>
            <span className="block text-[11.5px] text-[var(--muted)]">
              {mcpServers.length === 0 ? 'Connect tools' : `${connected} of ${mcpServers.length} connected`}
            </span>
          </span>
          {failing && <span className="size-1.5 rounded-full bg-rose-500" title="A server has an error" />}
        </button>
        <HealCard />
        <div className="flex items-center gap-1">
          <button onClick={onSettings} className="flex flex-1 items-center gap-2 rounded-xl px-3 py-2 text-[13px] text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">
            <Settings size={15} /> Settings
          </button>
          <button onClick={onTheme} title={dark ? 'Light mode' : 'Dark mode'}
            className="rounded-xl p-2 text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">
            {dark ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </div>
    </aside>
  )
}
