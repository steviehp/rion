// App-wide overlays: the toast (one at a time, callable from anywhere), the keyboard shortcuts
// sheet (press ?), and the "what's new" card shown once after the version changes.
import { AnimatePresence, motion } from 'motion/react'
import { Keyboard, Loader2, Sparkles, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { Settings } from '../lib/api'
import { setToastSink, type Toast } from '../lib/toast'

// ---- toast (call toast() from lib/toast) -------------------------------------------------------
export function Toaster() {
  const [t, setT] = useState<Toast | null>(null)
  useEffect(() => { setToastSink(setT); return () => setToastSink(null) }, [])
  useEffect(() => {
    if (!t || t.busy) return
    const id = setTimeout(() => setT(null), 3500)
    return () => clearTimeout(id)
  }, [t])
  return (
    <AnimatePresence>
      {t && (
        <motion.div key={t.n} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 10 }}
          className="pointer-events-none fixed bottom-6 left-1/2 z-[70] flex max-w-[90vw] -translate-x-1/2 items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3.5 py-2 text-[12.5px] shadow-xl">
          {t.busy && <Loader2 size={13} className="shrink-0 animate-spin" />}{t.text}
        </motion.div>
      )}
    </AnimatePresence>
  )
}

// ---- shortcuts ---------------------------------------------------------------------------------
const SHORTCUTS: [string, string][] = [
  ['Ctrl K', 'Search chats and actions'],
  ['Ctrl Shift O', 'New chat'],
  ['Ctrl ,', 'Settings'],
  ['Alt 1 / 2 / 3', 'Chat, Documents, Research'],
  ['Enter', 'Send (Shift+Enter for a new line)'],
  ['Ctrl S', 'Save the open document'],
  ['Esc', 'Close a dialog or discard an AI suggestion'],
  ['?', 'This list'],
]

export function ShortcutsSheet({ open, onClose }: { open: boolean; onClose: () => void }) {
  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}
            className="fixed inset-0 z-50 bg-black/40 backdrop-blur-sm" />
          <motion.div initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.96 }}
            className="fixed left-1/2 top-1/2 z-50 w-[min(420px,92vw)] -translate-x-1/2 -translate-y-1/2 rounded-3xl border border-[var(--line)] bg-[var(--bg)] p-5 shadow-2xl">
            <div className="mb-3 flex items-center gap-2 text-[16px] font-semibold">
              <Keyboard size={17} className="text-violet-400" /> Keyboard shortcuts
              <button onClick={onClose} className="ml-auto rounded-lg p-1 text-[var(--muted)] hover:bg-[var(--line)]"><X size={16} /></button>
            </div>
            {SHORTCUTS.map(([k, d]) => (
              <div key={k} className="flex items-center justify-between border-t border-[var(--line)] py-2 text-[13px]">
                <span className="text-[var(--muted)]">{d}</span>
                <kbd className="rounded-md border border-[var(--line)] px-1.5 py-0.5 font-mono text-[11px]">{k}</kbd>
              </div>
            ))}
          </motion.div>
        </>
      )}
    </AnimatePresence>
  )
}

// ---- what's new --------------------------------------------------------------------------------
const SEEN = 'rion.seenVersion'
const firstSentence = (md: string) =>
  md.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1').replace(/\*\*|`/g, '').split(/(?<=[.!?])\s/)[0]
const newer = (a: string, b: string) => {
  const pa = a.split('.').map(Number), pb = b.split('.').map(Number)
  for (let i = 0; i < 3; i++) if ((pa[i] ?? 0) !== (pb[i] ?? 0)) return (pa[i] ?? 0) > (pb[i] ?? 0)
  return false
}

/** Shows the build-log entries added since this browser last opened the app. On a first visit it
 *  shows nothing and just remembers the version. */
export function WhatsNew({ info }: { info: Pick<Settings, 'version' | 'changelog'> | null }) {
  const [seen] = useState(() => localStorage.getItem(SEEN))       // as of page load
  const [closed, setClosed] = useState(false)
  useEffect(() => { if (info) localStorage.setItem(SEEN, info.version) }, [info])
  const entries = !closed && info && seen && newer(info.version, seen)
    ? info.changelog.filter((e) => newer(e.version, seen)).slice(0, 3) : []
  return (
    <AnimatePresence>
      {entries.length > 0 && (
        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 16 }}
          className="fixed bottom-5 right-5 z-[60] w-[min(360px,calc(100vw-2.5rem))] rounded-3xl border border-violet-500/30 bg-[var(--bg)]/95 p-4 shadow-2xl backdrop-blur-xl">
          <div className="mb-2 flex items-center gap-2 text-[14px] font-semibold">
            <Sparkles size={15} className="text-violet-400" /> What’s new in Rion
            <button onClick={() => setClosed(true)} className="ml-auto rounded-lg p-1 text-[var(--muted)] hover:bg-[var(--line)]"><X size={15} /></button>
          </div>
          <div className="max-h-72 space-y-3 overflow-y-auto pr-1">
            {entries.map((e) => (
              <div key={e.version}>
                <div className="text-[12.5px] font-medium">v{e.version} · {e.title}</div>
                <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[12px] leading-snug text-[var(--muted)]">
                  {e.notes.slice(0, 4).map((n, i) => <li key={i}>{firstSentence(n)}</li>)}
                </ul>
              </div>
            ))}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
