import { AnimatePresence, motion } from 'motion/react'
import { ArrowUp, ChevronDown, FileText, Loader2, Mic, Paperclip, Plug, Slash, Square, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, type AttachedFile, type AttachedTool, type McpServer, type McpTool, type Skill } from '../lib/api'
import { toast } from '../lib/toast'
import { startDictation, type Recording } from '../lib/dictation'
import { SchemaForm, defaultsFor, missingRequired } from './SchemaForm'
import { ToolPicker } from './ToolPicker'

// text-like files Rion can read as context (it only sees the first ~1k tokens, see run_rag /ctx)
const TEXT_FILE = /\.(txt|md|markdown|csv|tsv|json|jsonl|ya?ml|toml|ini|log|html?|xml|py|js|ts|tsx|jsx|css|sh|c|h|cpp|rs|go|java|sql)$/i
const MAX_FILE = 512 * 1024

export function Composer({ onSend, onAction, onStop, busy, disabled, placeholder, servers, onManageMcp, seed }: {
  onSend: (text: string, tool?: AttachedTool, file?: AttachedFile) => void
  /** Skills that open another view instead of sending: /research, /doc. */
  onAction: (action: 'research' | 'doc', input: string) => void; onStop: () => void; busy: boolean; disabled: boolean
  placeholder: string; servers: McpServer[]; onManageMcp: () => void
  /** Prefill request (e.g. "Edit" on a past message); `n` changes on every request. */
  seed?: { text: string; n: number }
}) {
  const [text, setText] = useState('')
  const [att, setAtt] = useState<{ server: string; tool: McpTool; args: Record<string, unknown> } | null>(null)
  const [argsOpen, setArgsOpen] = useState(true)
  const [err, setErr] = useState<string | null>(null)
  const [file, setFile] = useState<AttachedFile | null>(null)
  const [dragging, setDragging] = useState(false)
  const ref = useRef<HTMLTextAreaElement>(null)
  const pickRef = useRef<HTMLInputElement>(null)

  // --- dictation: the mic records, rion_web.py transcribes offline, the text lands in the box ---
  const [speechOk, setSpeechOk] = useState(false)
  const [mic, setMic] = useState<'idle' | 'rec' | 'busy'>('idle')
  const [level, setLevel] = useState(0)
  const recRef = useRef<Recording | null>(null)
  useEffect(() => { api.speech().then(setSpeechOk).catch(() => {}) }, [])
  useEffect(() => {
    if (mic !== 'rec') return
    const t = setInterval(() => setLevel(recRef.current?.level() ?? 0), 80)
    return () => clearInterval(t)
  }, [mic])
  useEffect(() => () => recRef.current?.cancel(), [])
  const stopMic = async () => {
    const r = recRef.current
    if (!r) return
    recRef.current = null
    setMic('busy')
    try {
      const said = (await r.stop()).trim()
      if (said) setText((t) => (t.trim() ? t.replace(/\s*$/, ' ') : '') + said)
      else toast('Didn’t catch anything. Try again a little closer to the mic.')
    } catch (e) { toast(`Dictation failed: ${(e as Error).message}`) }
    setMic('idle')
    setTimeout(() => ref.current?.focus(), 30)
  }
  const toggleMic = async () => {
    if (mic === 'rec') return stopMic()
    if (mic !== 'idle') return
    try {
      recRef.current = await startDictation(() => { toast('Stopped at 2 minutes.'); stopMic() })
      setMic('rec')
    } catch (e) {
      const err = e as Error
      toast(err.name === 'NotAllowedError' ? 'Microphone access was blocked. Allow it in the browser to dictate.' : err.message)
    }
  }

  // --- skills: "/name rest" expands a skills/*.md template ---
  const [skills, setSkills] = useState<Skill[]>([])
  const [menuPick, setMenuPick] = useState(0)
  useEffect(() => { api.skills().then(setSkills).catch(() => {}) }, [])
  const slash = /^\/([\w-]*)(\s[\s\S]*)?$/.exec(text)
  const typed = slash ? skills.find((s) => s.name === slash[1]) : undefined
  const menu = slash && slash[2] === undefined ? skills.filter((s) => s.name.startsWith(slash[1].toLowerCase())) : []
  const sel = Math.min(menuPick, Math.max(menu.length - 1, 0))     // the menu shrinks as you type
  const choose = (s: Skill) => { setText(`/${s.name} `); setTimeout(() => ref.current?.focus(), 0) }

  const attachFile = async (f: File | undefined) => {
    if (!f) return
    if (!TEXT_FILE.test(f.name) && !f.type.startsWith('text/')) { toast(`Rion can only read text files, not ${f.name}`); return }
    if (f.size > MAX_FILE) { toast(`${f.name} is too big (max 512 KB)`); return }
    setFile({ name: f.name, text: await f.text() })
    setTimeout(() => ref.current?.focus(), 50)
  }

  useEffect(() => {                       // auto-grow
    const el = ref.current
    if (!el) return
    el.style.height = '0px'
    el.style.height = Math.min(el.scrollHeight, 220) + 'px'
  }, [text, placeholder, att])     // the placeholder changes (loading -> ready) and can change the height

  useEffect(() => { if (!busy) ref.current?.focus() }, [busy])

  useEffect(() => {
    if (!seed) return
    setText(seed.text)
    setTimeout(() => { const el = ref.current; if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length) } }, 30)
  }, [seed])

  const send = () => {
    const t = text.trim()
    if (busy || disabled || (!t && !att && !file)) return
    if (att) {
      const miss = missingRequired(att.tool.input_schema, att.args)
      if (miss) { setErr(miss); setArgsOpen(true); return }
    }
    setErr(null)
    if (typed && !att) {
      const input = (slash?.[2] ?? '').trim()
      if (typed.action !== 'prompt') onAction(typed.action, typed.template.replace('{input}', input).trim())
      else onSend(typed.template.replace('{input}', input || 'this').trim(), undefined, file ?? undefined)
      setText('')
      setFile(null)
      return
    }
    onSend(t, att ? { server: att.server, tool: att.tool.name, args: att.args } : undefined, att ? undefined : file ?? undefined)
    setText('')
    setAtt(null)
    setFile(null)
  }

  const pick = (server: string, tool: McpTool) => {
    setAtt({ server, tool, args: defaultsFor(tool.input_schema) })
    setArgsOpen(Object.keys(tool.input_schema.properties ?? {}).length > 0)
    setErr(null)
    setTimeout(() => ref.current?.focus(), 50)
  }

  const canSend = (!!text.trim() || !!att || !!file) && !disabled && !menu.length

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-5">
      <motion.div layout
        onDragOver={(e) => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setDragging(true) } }}
        onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false) }}
        onDrop={(e) => { e.preventDefault(); setDragging(false); attachFile(e.dataTransfer.files[0]) }}
        className={`relative rounded-[26px] border bg-[var(--panel)] p-2 shadow-2xl shadow-black/10 backdrop-blur-xl transition-colors focus-within:border-violet-500/50 ${dragging ? 'border-cyan-400/70' : 'border-[var(--line)]'}`}>
        {dragging && (
          <div className="pointer-events-none absolute inset-0 z-10 grid place-items-center rounded-[26px] bg-cyan-400/10 text-[13px] font-medium text-cyan-300">
            Drop a text file to ask about it
          </div>
        )}
        <AnimatePresence>
          {menu.length > 0 && (
            <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 6 }}
              className="absolute bottom-full left-0 right-0 z-20 mb-2 overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--bg)]/95 p-1 shadow-2xl backdrop-blur-xl">
              <div className="px-2.5 pb-1 pt-1.5 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">Skills</div>
              {menu.map((s, i) => (
                <button key={s.name} onMouseEnter={() => setMenuPick(i)} onClick={() => choose(s)}
                  className={`flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[13px] ${i === sel ? 'bg-[var(--line)]' : ''}`}>
                  <Slash size={13} className="text-violet-400" />
                  <span className="font-mono font-medium">{s.name}</span>
                  <span className="truncate text-[var(--muted)]">{s.description}</span>
                  {s.action !== 'prompt' && <span className="ml-auto rounded-full bg-[var(--line)] px-2 py-0.5 text-[10.5px] text-[var(--muted)]">opens {s.action === 'doc' ? 'Documents' : 'Research'}</span>}
                </button>
              ))}
            </motion.div>
          )}
        </AnimatePresence>
        {typed && slash?.[2] !== undefined && (
          <div className="mx-1 mb-1.5 mt-0.5 flex items-center gap-2 rounded-2xl border border-violet-500/30 bg-violet-500/[0.06] px-3 py-1.5 text-[12.5px]">
            <Slash size={12} className="text-violet-400" /><span className="font-mono font-medium">{typed.name}</span>
            <span className="truncate text-[var(--muted)]">{typed.description}{typed.placeholder && !slash[2].trim() ? ` · e.g. ${typed.placeholder}` : ''}</span>
          </div>
        )}
        {file && !att && (
          <div className="mx-1 mb-1.5 mt-0.5 flex items-center gap-2 rounded-2xl border border-cyan-400/30 bg-cyan-400/[0.06] px-3 py-2 text-[12.5px]">
            <FileText size={13} className="text-cyan-400" />
            <span className="truncate font-medium">{file.name}</span>
            <span className="text-[var(--muted)]">· {(file.text.length / 1000).toFixed(1)}k chars · Rion answers from this file</span>
            <button onClick={() => setFile(null)} title="Remove file" className="ml-auto rounded-md p-0.5 text-[var(--muted)] hover:text-rose-400"><X size={14} /></button>
          </div>
        )}
        <AnimatePresence initial={false}>
          {att && (
            <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
              className="overflow-hidden">
              <div className="mx-1 mb-1.5 mt-0.5 rounded-2xl border border-violet-500/30 bg-violet-500/[0.06]">
                <div className="flex items-center gap-2 px-3 py-2">
                  <Plug size={13} className="text-violet-400" />
                  <span className="text-[12.5px]"><span className="text-[var(--muted)]">{att.server} ›</span> <span className="font-mono font-medium">{att.tool.name}</span></span>
                  <button onClick={() => setArgsOpen((o) => !o)} className="ml-auto flex items-center gap-1 text-[12px] text-[var(--muted)] hover:text-[var(--fg)]">
                    arguments <motion.span animate={{ rotate: argsOpen ? 180 : 0 }}><ChevronDown size={13} /></motion.span>
                  </button>
                  <button onClick={() => setAtt(null)} title="Remove tool" className="rounded-md p-0.5 text-[var(--muted)] hover:text-rose-400"><X size={14} /></button>
                </div>
                <AnimatePresence initial={false}>
                  {argsOpen && (
                    <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
                      className="overflow-hidden">
                      <div className="max-h-64 overflow-y-auto border-t border-violet-500/20 px-3 py-2.5">
                        <SchemaForm schema={att.tool.input_schema} value={att.args} onChange={(args) => setAtt((a) => a && { ...a, args })} />
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
                {err && <p className="px-3 pb-2 text-[12px] text-rose-400">{err}</p>}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
        <div className="flex items-end gap-1">
          <ToolPicker servers={servers} onPick={pick} onManage={onManageMcp} disabled={busy} />
          <button onClick={() => pickRef.current?.click()} disabled={busy} title="Attach a text file (or drop one here)"
            className="grid size-9 shrink-0 place-items-center rounded-full text-[var(--muted)] transition-colors hover:bg-[var(--line)] hover:text-[var(--fg)] disabled:opacity-40">
            <Paperclip size={16} />
          </button>
          {speechOk && (
            <button onClick={toggleMic} disabled={disabled || mic === 'busy'}
              title={mic === 'rec' ? 'Stop and transcribe' : mic === 'busy' ? 'Transcribing…' : 'Dictate (offline speech-to-text)'}
              className={`relative grid size-9 shrink-0 place-items-center rounded-full transition-colors disabled:opacity-40 ${mic === 'rec' ? 'bg-rose-500/15 text-rose-400' : 'text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]'}`}>
              {mic === 'rec' && (
                <span className="pointer-events-none absolute inset-0 rounded-full ring-2 ring-rose-400/70 transition-transform duration-75"
                  style={{ transform: `scale(${1 + Math.min(level * 2.5, 0.35)})` }} />
              )}
              {mic === 'busy' ? <Loader2 size={16} className="animate-spin" /> : mic === 'rec' ? <Square size={12} fill="currentColor" /> : <Mic size={16} />}
            </button>
          )}
          <input ref={pickRef} type="file" hidden onChange={(e) => { attachFile(e.target.files?.[0]); e.target.value = '' }} />
          <textarea ref={ref} rows={1} value={text} disabled={disabled}
            onChange={(e) => { setText(e.target.value); setMenuPick(0) }}
            onKeyDown={(e) => {
              if (menu.length) {
                if (e.key === 'ArrowDown') { e.preventDefault(); setMenuPick((sel + 1) % menu.length); return }
                if (e.key === 'ArrowUp') { e.preventDefault(); setMenuPick((sel - 1 + menu.length) % menu.length); return }
                if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) { e.preventDefault(); choose(menu[sel]); return }
                if (e.key === 'Escape') { e.preventDefault(); setText(''); return }
              }
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send() }
            }}
            placeholder={mic === 'rec' ? 'Listening… click the mic again when you’re done' : att ? 'Ask about the result — or just send to run the tool' : file ? `Ask about ${file.name} — or just send for a summary` : `${placeholder}  (/ for skills)`}
            className="block max-h-[220px] min-w-0 flex-1 resize-none bg-transparent px-2 py-2 text-[15px] leading-relaxed outline-none placeholder:text-[var(--muted)] disabled:opacity-50" />
          {busy ? (
            <motion.button whileTap={{ scale: 0.9 }} onClick={onStop} title="Stop"
              className="grid size-9 shrink-0 place-items-center rounded-full bg-[var(--fg)] text-[var(--bg)]">
              <Square size={14} fill="currentColor" />
            </motion.button>
          ) : (
            <motion.button whileTap={{ scale: 0.9 }} onClick={send} disabled={!canSend} title={att && !text.trim() ? 'Run tool' : 'Send (Enter)'}
              className="grid size-9 shrink-0 place-items-center rounded-full bg-gradient-to-br from-violet-500 to-cyan-400 text-white shadow-lg shadow-violet-500/25 transition-opacity disabled:opacity-30">
              <ArrowUp size={18} strokeWidth={2.5} />
            </motion.button>
          )}
        </div>
      </motion.div>
      <p className="mt-2 text-center text-[11.5px] text-[var(--muted)]">
        Rion answers from your vault and says so when it doesn't know. Enter to send · Shift+Enter for a new line
      </p>
    </div>
  )
}
