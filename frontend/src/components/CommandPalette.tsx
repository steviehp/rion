// Ctrl/Cmd+K palette: actions plus a fuzzy-ish search over chat titles. Arrow keys + Enter.
import { AnimatePresence, motion } from 'motion/react'
import { CornerDownLeft, MessageSquare, Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'

export type PaletteItem = { id: string; label: string; hint?: string; icon: React.ReactNode; group: string; run: () => void }

const score = (q: string, s: string) => {
  // every query char appears in order; earlier and contiguous matches rank higher
  const a = s.toLowerCase()
  let i = 0, last = -1, pts = 0
  for (const ch of q.toLowerCase()) {
    const j = a.indexOf(ch, i)
    if (j < 0) return -1
    pts += j === last + 1 ? 3 : 1
    last = j
    i = j + 1
  }
  return pts - a.length * 0.01
}

export function CommandPalette({ open, onClose, actions, chats }: {
  open: boolean; onClose: () => void; actions: PaletteItem[]
  chats: { id: string; title: string; onOpen: () => void }[]
}) {
  const [q, setQ] = useState('')
  const [sel, setSel] = useState(0)
  const input = useRef<HTMLInputElement>(null)
  const list = useRef<HTMLDivElement>(null)

  useEffect(() => { if (open) { setQ(''); setSel(0) } }, [open])

  const items = useMemo(() => {
    const all: PaletteItem[] = [
      ...actions,
      ...chats.map((c) => ({ id: 'chat:' + c.id, label: c.title || 'Untitled chat', icon: <MessageSquare size={15} />, group: 'Chats', run: c.onOpen })),
    ]
    if (!q.trim()) return all.filter((i) => i.group !== 'Chats').concat(all.filter((i) => i.group === 'Chats').slice(0, 6))
    return all
      .map((i) => ({ i, s: score(q.trim(), i.label) }))
      .filter((x) => x.s >= 0)
      .sort((a, b) => b.s - a.s)
      .map((x) => x.i)
      .slice(0, 30)
  }, [q, actions, chats])

  useEffect(() => { setSel(0) }, [q])
  useEffect(() => {
    list.current?.querySelector(`[data-idx="${sel}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [sel])

  const run = (i: PaletteItem | undefined) => { if (!i) return; onClose(); setTimeout(i.run, 0) }

  let lastGroup = ''
  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}
            className="fixed inset-0 z-[60] bg-black/40 backdrop-blur-sm" />
          <div className="pointer-events-none fixed inset-x-0 top-[14vh] z-[61] flex justify-center px-4">
            <motion.div initial={{ opacity: 0, scale: 0.96, y: -12 }} animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.96, y: -12 }} transition={{ type: 'spring', stiffness: 500, damping: 36 }}
              className="pointer-events-auto w-full max-w-[560px] overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--bg)]/95 shadow-2xl backdrop-blur-2xl"
              onKeyDown={(e) => {
                if (e.key === 'ArrowDown') { e.preventDefault(); setSel((s) => Math.min(s + 1, items.length - 1)) }
                else if (e.key === 'ArrowUp') { e.preventDefault(); setSel((s) => Math.max(s - 1, 0)) }
                else if (e.key === 'Enter') { e.preventDefault(); run(items[sel]) }
                else if (e.key === 'Escape') { e.preventDefault(); onClose() }
              }}>
              <div className="flex items-center gap-3 border-b border-[var(--line)] px-4 py-3.5">
                <Search size={17} className="text-[var(--muted)]" />
                <input ref={input} autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search chats and commands…"
                  className="flex-1 bg-transparent text-[15px] outline-none placeholder:text-[var(--muted)]" />
                <kbd className="rounded-md border border-[var(--line)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--muted)]">esc</kbd>
              </div>
              <div ref={list} className="max-h-[50vh] overflow-y-auto p-1.5">
                {items.length === 0 && <p className="px-3 py-8 text-center text-[13px] text-[var(--muted)]">Nothing matches “{q}”.</p>}
                {items.map((it, idx) => {
                  const header = it.group !== lastGroup ? it.group : null
                  lastGroup = it.group
                  return (
                    <div key={it.id}>
                      {header && <div className="px-3 pb-1 pt-2 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">{header}</div>}
                      <button data-idx={idx} onMouseMove={() => setSel(idx)} onClick={() => run(it)}
                        className={`relative flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-[14px] ${sel === idx ? 'text-[var(--fg)]' : 'text-[var(--muted)]'}`}>
                        {sel === idx && <motion.span layoutId="pal-sel" transition={{ type: 'spring', stiffness: 600, damping: 40 }}
                          className="absolute inset-0 rounded-xl bg-[var(--line)]" />}
                        <span className="relative">{it.icon}</span>
                        <span className="relative min-w-0 flex-1 truncate">{it.label}</span>
                        {it.hint && <kbd className="relative font-mono text-[11px] text-[var(--muted)]">{it.hint}</kbd>}
                        {sel === idx && !it.hint && <CornerDownLeft size={13} className="relative text-[var(--muted)]" />}
                      </button>
                    </div>
                  )
                })}
              </div>
            </motion.div>
          </div>
        </>
      )}
    </AnimatePresence>
  )
}
