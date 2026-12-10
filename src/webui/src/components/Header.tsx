import { AnimatePresence, motion } from 'motion/react'
import { Check, ChevronDown, Cpu, PanelLeftOpen } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, type ModelInfo, type Status } from '../lib/api'

const STATE_LABEL: Record<string, string> = {
  ready: 'Ready', busy: 'Answering', loading: 'Loading model…', error: 'Model error', down: 'Offline',
}
const STATE_DOT: Record<string, string> = {
  ready: 'bg-emerald-400', busy: 'bg-violet-400 animate-pulse', loading: 'bg-amber-400 animate-pulse',
  error: 'bg-rose-500', down: 'bg-zinc-500',
}

export function Header({ status, onShowSidebar, sidebarHidden, onModelChanged }: {
  status: Status | null; onShowSidebar: () => void; sidebarHidden: boolean; onModelChanged: () => void
}) {
  const [open, setOpen] = useState(false)
  const [models, setModels] = useState<ModelInfo[]>([])
  const [err, setErr] = useState<string | null>(null)
  const box = useRef<HTMLDivElement>(null)

  useEffect(() => { if (open) api.models().then(setModels).catch(() => {}) }, [open])
  useEffect(() => {
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const current = status?.ckpt.split('/').slice(-2, -1)[0] ?? '…'
  const state = status?.state ?? 'down'

  const pick = async (m: ModelInfo) => {
    setOpen(false)
    setErr(null)
    try { await api.setModel(m.id, m.think); onModelChanged() } catch (e) { setErr(String((e as Error).message)) }
  }

  return (
    <header className="relative z-20 flex h-14 items-center gap-2 px-4">
      {sidebarHidden && (
        <button onClick={onShowSidebar} title="Show sidebar" className="rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">
          <PanelLeftOpen size={18} />
        </button>
      )}
      <div ref={box} className="relative">
        <button onClick={() => setOpen((o) => !o)}
          className="flex items-center gap-2 rounded-xl px-3 py-1.5 text-[15px] font-medium hover:bg-[var(--line)]">
          {current}
          <ChevronDown size={15} className="text-[var(--muted)]" />
        </button>
        <AnimatePresence>
          {open && (
            <motion.div initial={{ opacity: 0, y: -6, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -6, scale: 0.98 }} transition={{ duration: 0.15 }}
              className="absolute left-0 top-11 w-80 overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--bg)]/95 p-1.5 shadow-2xl backdrop-blur-xl">
              <div className="px-2.5 pb-1.5 pt-1 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">Model</div>
              {models.map((m) => (
                <button key={m.id} onClick={() => pick(m)}
                  className="flex w-full items-center gap-3 rounded-xl px-2.5 py-2 text-left hover:bg-[var(--line)]">
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[14px]">{m.name}</div>
                    <div className="text-[12px] text-[var(--muted)]">
                      {m.size.toUpperCase()}{m.think ? ' · thinking' : ''}{m.size === '4b' ? ' · needs a free GPU' : ''}
                    </div>
                  </div>
                  {status?.ckpt === m.id && <Check size={15} className="text-violet-400" />}
                </button>
              ))}
              {models.length === 0 && <div className="px-2.5 py-3 text-[13px] text-[var(--muted)]">Loading…</div>}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
      <div className="ml-auto flex items-center gap-3 text-[12.5px] text-[var(--muted)]">
        {err && <span className="text-rose-400">{err}</span>}
        <span className="hidden items-center gap-1.5 sm:flex"><Cpu size={13} /> {status?.device ?? '—'}</span>
        <span className="flex items-center gap-1.5 rounded-full border border-[var(--line)] px-2.5 py-1">
          <span className={`size-1.5 rounded-full ${STATE_DOT[state]}`} />
          {STATE_LABEL[state]}
        </span>
      </div>
    </header>
  )
}
