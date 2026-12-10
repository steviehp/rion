import { AnimatePresence, motion } from 'motion/react'
import { Bot, Check, ChevronRight, Loader2, Plug, User, X } from 'lucide-react'
import { useState } from 'react'
import type { ToolCall } from '../lib/chats'

export function ToolCard({ call }: { call: ToolCall }) {
  const [open, setOpen] = useState(false)
  const running = call.status === 'running'
  const err = call.status === 'error'
  const argStr = JSON.stringify(call.args)
  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
      className={`mb-3 overflow-hidden rounded-2xl border ${err ? 'border-rose-500/30' : 'border-[var(--line)]'} bg-[var(--panel)]`}>
      <button onClick={() => !running && setOpen((o) => !o)}
        className="flex w-full items-center gap-2.5 px-3.5 py-2.5 text-left">
        <span className={`grid size-6 shrink-0 place-items-center rounded-lg ${err ? 'bg-rose-500/15 text-rose-400' : 'bg-violet-500/15 text-violet-400'}`}>
          <Plug size={13} />
        </span>
        <span className="min-w-0 flex-1 truncate text-[13px]">
          <span className="text-[var(--muted)]">{call.server}</span>
          <span className="mx-1 text-[var(--muted)]">›</span>
          <span className="font-medium">{call.tool}</span>
          {argStr !== '{}' && <span className="ml-2 font-mono text-[11.5px] text-[var(--muted)]">{argStr.length > 60 ? argStr.slice(0, 58) + '…' : argStr}</span>}
        </span>
        <span title={call.by === 'model' ? 'Rion called this tool' : 'You ran this tool'} className="text-[var(--muted)]">
          {call.by === 'model' ? <Bot size={13} /> : <User size={13} />}
        </span>
        {running ? <Loader2 size={15} className="animate-spin text-violet-400" />
          : err ? <X size={15} className="text-rose-400" /> : <Check size={15} className="text-emerald-400" />}
        {call.ms !== undefined && <span className="text-[11.5px] tabular-nums text-[var(--muted)]">{call.ms < 1000 ? `${call.ms} ms` : `${(call.ms / 1000).toFixed(1)} s`}</span>}
        {!running && <motion.span animate={{ rotate: open ? 90 : 0 }} className="text-[var(--muted)]"><ChevronRight size={14} /></motion.span>}
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}>
            <div className="space-y-2 border-t border-[var(--line)] px-3.5 py-3">
              {argStr !== '{}' && (
                <div>
                  <div className="mb-1 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">Arguments</div>
                  <pre className="max-h-40 overflow-auto rounded-xl bg-[var(--line)] p-2.5 font-mono text-[12px]">{JSON.stringify(call.args, null, 2)}</pre>
                </div>
              )}
              <div>
                <div className="mb-1 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">{err ? 'Error' : 'Result'}</div>
                <pre className={`max-h-72 overflow-auto whitespace-pre-wrap rounded-xl bg-[var(--line)] p-2.5 font-mono text-[12px] ${err ? 'text-rose-400' : ''}`}>{call.text || '(empty)'}</pre>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  )
}
