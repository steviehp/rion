// Research: Rion breaks a question into topics, reads your notes for each, writes a section per
// topic, then a key-findings summary, and saves the whole thing as a cited report page.
import { AnimatePresence, motion } from 'motion/react'
import { ArrowUp, Check, Clock, FileText, Loader2, PenLine, RotateCcw, Settings2, Square, Telescope } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, streamSSE, waitReady, type Doc, type DocMeta, type ResearchEvent, type ResearchSettings } from '../lib/api'
import { RateButtons, SpeakButton } from './AnswerActions'
import { MarkdownView } from './MarkdownView'

type Section = { title: string; group: string | null; text: string; state: 'waiting' | 'writing' | 'done'; sources: string[] }
type Run = {
  question: string; stage: string; entities: string[]; sections: Section[]; summary: string
  state: 'running' | 'done' | 'error' | 'stopped'; error?: string
}

const noteName = (f: string) => f.split('/').pop()!.replace(/\.md$/, '').replace(/[-_]/g, ' ')
const SUGGESTIONS = ['Tell me about Ferrari and Lamborghini', 'Compare Ford and Toyota', 'What do my notes say about Rion’s memory?']

export function ResearchView({ seed, onSeedUsed, onOpenDoc, onOpenNote, onOpenSettings, ready }: {
  seed: string | null; onSeedUsed: () => void; onOpenDoc: (id: string) => void; onOpenNote: (file: string) => void
  onOpenSettings: () => void; ready: boolean
}) {
  const [q, setQ] = useState('')
  const [run, setRun] = useState<Run | null>(null)
  const [report, setReport] = useState<Doc | null>(null)
  const [past, setPast] = useState<DocMeta[]>([])
  const [settings, setSettings] = useState<ResearchSettings | null>(null)
  const abort = useRef<AbortController | null>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  const loadPast = () => api.docs().then((ds) => setPast(ds.filter((d) => d.kind === 'research'))).catch(() => {})
  useEffect(() => {
    loadPast()
    api.settings().then((s) => setSettings(s.research)).catch(() => {})
  }, [])
  useEffect(() => {
    if (!seed) return
    setQ(seed)
    setRun(null); setReport(null)
    onSeedUsed()
    setTimeout(() => inputRef.current?.focus(), 50)
  }, [seed]) // eslint-disable-line react-hooks/exhaustive-deps

  const patchSection = (i: number, f: (s: Section) => Section) =>
    setRun((r) => r && { ...r, sections: r.sections.map((s, j) => (j === i ? f(s) : s)) })

  const start = async (question = q.trim()) => {
    if (!question || run?.state === 'running') return
    setReport(null)
    setRun({ question, stage: 'Starting', entities: [], sections: [], summary: '', state: 'running' })
    const ctl = new AbortController()
    abort.current = ctl
    try {
      if (!ready) await waitReady()
      await streamSSE<ResearchEvent>('/api/research', { question }, (e) => {
        switch (e.type) {
          case 'stage': setRun((r) => r && { ...r, stage: e.text }); break
          case 'plan':
            setRun((r) => r && {
              ...r, stage: 'Reading your notes', entities: e.entities,
              sections: e.sections.map((s) => ({ ...s, text: '', state: 'waiting', sources: [] })),
            })
            break
          case 'section':
            if (e.phase === 'start') patchSection(e.i, (s) => ({ ...s, state: 'writing' }))
            else patchSection(e.i, (s) => ({ ...s, state: 'done', text: e.text }))
            break
          case 'source': patchSection(e.i, (s) => (s.sources.includes(e.file) ? s : { ...s, sources: [...s.sources, e.file] })); break
          case 'token': patchSection(e.i, (s) => ({ ...s, text: s.text + e.t })); break
          case 'summary': setRun((r) => r && { ...r, summary: r.summary + e.t }); break
          case 'error': setRun((r) => r && { ...r, state: 'error', error: e.message }); break
          case 'done':
            setRun((r) => r && { ...r, state: 'done' })
            api.doc(e.doc_id).then(setReport).catch(() => {})
            loadPast()
            break
        }
      }, ctl.signal)
    } catch (err) {
      const stopped = (err as Error).name === 'AbortError'
      setRun((r) => r && { ...r, state: stopped ? 'stopped' : 'error', error: stopped ? undefined : (err as Error).message })
    }
  }

  const openPast = async (id: string) => {
    try {
      const d = await api.doc(id)
      setRun(null); setReport(d); setQ(d.meta?.question ?? d.title)
    } catch { /* deleted meanwhile */ }
  }

  const running = run?.state === 'running'
  const done = run ? run.sections.filter((s) => s.state === 'done').length : 0
  const total = run?.sections.length ?? 0
  const chip = 'rounded-full bg-[var(--line)] px-2.5 py-0.5 text-[var(--muted)]'

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-3xl px-4 pb-16 pt-6">
        {/* question */}
        <div className="mb-2 flex items-center gap-2.5">
          <span className="grid size-8 place-items-center rounded-xl bg-gradient-to-br from-cyan-400/20 to-violet-500/20 text-cyan-400"><Telescope size={16} /></span>
          <div>
            <div className="text-[18px] font-semibold tracking-tight">Research</div>
            <div className="text-[12.5px] text-[var(--muted)]">{settings?.style === 'short'
              ? 'Rion reads your notes topic by topic and writes a short cited report.'
              : 'Rion reads your notes, Wikipedia and the web topic by topic, and writes a long cited report.'}</div>
          </div>
        </div>
        <div className="mt-4 rounded-3xl border border-[var(--line)] bg-[var(--panel)] p-2 shadow-lg shadow-black/5 focus-within:border-cyan-400/40">
          <textarea ref={inputRef} value={q} onChange={(e) => setQ(e.target.value)} rows={2} disabled={running}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); start() } }}
            placeholder="What should Rion research?"
            className="w-full resize-none bg-transparent px-3 py-2 text-[15px] outline-none placeholder:text-[var(--muted)]" />
          <div className="flex items-center gap-1.5 px-1.5 pb-0.5">
            {settings && (
              <button onClick={onOpenSettings} title="Research settings"
                className="flex items-center gap-1.5 rounded-full border border-[var(--line)] px-2.5 py-1 text-[11.5px] text-[var(--muted)] hover:text-[var(--fg)]">
                <Settings2 size={12} /> {settings.style === 'short' ? 'Short' : `Deep${settings.web ? ' + web' : ''}`} · {settings.max_topics} topics · depth {settings.depth}
              </button>
            )}
            {running ? (
              <button onClick={() => abort.current?.abort()} title="Stop"
                className="ml-auto grid size-8 place-items-center rounded-full bg-[var(--fg)] text-[var(--bg)]"><Square size={12} fill="currentColor" /></button>
            ) : (
              <button onClick={() => start()} disabled={!q.trim()} title="Start research"
                className="ml-auto grid size-8 place-items-center rounded-full bg-gradient-to-br from-cyan-400 to-violet-500 text-white disabled:opacity-30"><ArrowUp size={16} /></button>
            )}
          </div>
        </div>

        {!run && !report && (
          <>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {SUGGESTIONS.map((s) => (
                <button key={s} onClick={() => { setQ(s); start(s) }}
                  className="rounded-full border border-[var(--line)] px-3 py-1.5 text-[12.5px] text-[var(--muted)] hover:border-cyan-400/40 hover:text-[var(--fg)]">{s}</button>
              ))}
            </div>
            {past.length > 0 && (
              <div className="mt-8">
                <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">Past research</div>
                <div className="grid gap-2 sm:grid-cols-2">
                  {past.slice(0, 12).map((d) => (
                    <button key={d.id} onClick={() => openPast(d.id)}
                      className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-3 text-left transition-colors hover:border-cyan-400/40">
                      <div className="line-clamp-2 text-[13.5px] font-medium">{d.question ?? d.title}</div>
                      <div className="mt-1 flex items-center gap-1.5 text-[11.5px] text-[var(--muted)]"><Clock size={11} />{new Date(d.updated).toLocaleDateString()} · {d.words} words</div>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </>
        )}

        {/* live progress */}
        <AnimatePresence>
          {run && !report && (
            <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="mt-6">
              <div className="mb-3 flex items-center gap-2 text-[13px]">
                {running ? <Loader2 size={14} className="animate-spin text-cyan-400" /> : run.state === 'done' ? <Check size={14} className="text-emerald-400" /> : null}
                <span className={running ? 'shimmer font-medium' : 'font-medium'}>
                  {run.state === 'error' ? 'Research stopped' : run.state === 'stopped' ? 'Stopped' : run.state === 'done' ? 'Done' : run.stage}
                </span>
                {total > 0 && <span className="text-[var(--muted)]">· {done} of {total} parts</span>}
                {run.entities.length > 0 && <span className="text-[var(--muted)]">· {run.entities.join(', ')}</span>}
              </div>
              {total > 0 && (
                <div className="mb-4 h-1 overflow-hidden rounded-full bg-[var(--line)]">
                  <motion.div className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-violet-500"
                    animate={{ width: `${(100 * (done + (run.summary ? 1 : 0))) / (total + 1)}%` }} transition={{ duration: 0.4 }} />
                </div>
              )}
              {run.error && <div className="mb-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[13px] text-rose-400">{run.error}</div>}
              <div className="space-y-2">
                {run.sections.map((s, i) => (
                  <motion.div key={i} layout initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.03 }}
                    className={`rounded-2xl border p-3 ${s.state === 'writing' ? 'border-cyan-400/40 bg-cyan-400/5' : 'border-[var(--line)] bg-[var(--panel)]'}`}>
                    <div className="flex items-center gap-2 text-[13px]">
                      {s.state === 'done' ? <Check size={13} className="text-emerald-400" />
                        : s.state === 'writing' ? <Loader2 size={13} className="animate-spin text-cyan-400" />
                          : <span className="size-[13px] rounded-full border border-[var(--line)]" />}
                      <span className="font-medium">{s.group && s.group !== s.title ? `${s.group} · ${s.title}` : s.title}</span>
                    </div>
                    {s.sources.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {s.sources.map((f) => (
                          <button key={f} onClick={() => onOpenNote(f)}
                            className="inline-flex items-center gap-1 rounded-full bg-[var(--line)] px-2 py-0.5 text-[11px] capitalize text-[var(--muted)] hover:text-[var(--fg)]">
                            <FileText size={10} className="text-violet-400" />{noteName(f)}
                          </button>
                        ))}
                      </div>
                    )}
                    {s.text && <p className={`mt-1.5 text-[13.5px] leading-relaxed text-[var(--muted)] ${s.state === 'writing' ? 'caret' : ''}`}>{s.text}</p>}
                  </motion.div>
                ))}
                {run.summary && (
                  <div className="rounded-2xl border border-violet-500/30 bg-violet-500/5 p-3">
                    <div className="mb-1 text-[13px] font-medium">Key findings</div>
                    <MarkdownView text={run.summary} className="text-[13.5px]" />
                  </div>
                )}
              </div>
              {(run.state === 'error' || run.state === 'stopped') && (
                <button onClick={() => start(run.question)} className="mt-3 flex items-center gap-1.5 rounded-xl border border-[var(--line)] px-3 py-1.5 text-[12.5px] hover:border-cyan-400/40">
                  <RotateCcw size={13} /> Try again
                </button>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        {/* the finished page */}
        {report && (
          <motion.article initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}
            className="mt-6 overflow-hidden rounded-3xl border border-[var(--line)] bg-[var(--panel)] shadow-xl shadow-black/5">
            <div className="border-b border-[var(--line)] bg-gradient-to-br from-cyan-400/10 via-transparent to-violet-500/10 px-6 py-5">
              <div className="mb-3 flex flex-wrap gap-1.5 text-[11px]">
                <span className="rounded-full bg-cyan-400/15 px-2.5 py-0.5 font-medium text-cyan-400">Research report</span>
                {report.meta?.sections !== undefined && <span className={chip}>{report.meta.sections} parts</span>}
                <span className={chip}>{report.meta?.sources?.length ?? 0} sources</span>
                {report.meta?.secs !== undefined && <span className={chip}>{report.meta.secs}s</span>}
                <span className={chip}>{new Date(report.created).toLocaleDateString()}</span>
              </div>
              <div className="flex flex-wrap gap-2">
                <button onClick={() => onOpenDoc(report.id)}
                  className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-violet-500 to-indigo-500 px-3 py-1.5 text-[12.5px] font-medium text-white"><PenLine size={13} /> Edit in Documents</button>
                <button onClick={() => start(report.meta?.question ?? report.title)}
                  className="flex items-center gap-1.5 rounded-xl border border-[var(--line)] px-3 py-1.5 text-[12.5px] hover:border-cyan-400/40"><RotateCcw size={13} /> Run again</button>
                <button onClick={() => { setReport(null); setRun(null); setQ('') }}
                  className="rounded-xl px-3 py-1.5 text-[12.5px] text-[var(--muted)] hover:text-[var(--fg)]">New research</button>
                <span className="ml-auto flex items-center gap-2 text-[12.5px] text-[var(--muted)]">
                  <SpeakButton id={`report-${report.id}`} text={report.content.replace(/\n## Sources\n[\s\S]*$/, '')} />
                  {report.meta?.trace_id && <RateButtons traceId={report.meta.trace_id} />}
                </span>
              </div>
            </div>
            <div className="px-6 py-5">
              <MarkdownView text={report.content.replace(/^> Researched by.*\n/m, '').replace(/\n## Sources\n[\s\S]*?(?=\n## |$)/, '')}
                onOpenNote={onOpenNote} className="text-[15px]" />
            </div>
            {(report.meta?.sources?.length ?? 0) > 0 && (
              <div className="border-t border-[var(--line)] p-4">
                <div className="mb-2 px-1 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">Sources</div>
                <div className="grid gap-2 sm:grid-cols-2">
                  {report.meta!.sources!.map((s) => {
                    const card = 'flex items-center gap-2.5 rounded-2xl border border-[var(--line)] bg-[var(--bg)] p-2.5 text-left transition-colors'
                    const inner = (web: boolean) => (
                      <>
                        <span className={`grid size-7 shrink-0 place-items-center rounded-lg font-mono text-[11px] font-semibold ${web ? 'bg-cyan-400/15 text-cyan-400' : 'bg-violet-500/15 text-violet-400'}`}>{s.n}</span>
                        <span className="min-w-0">
                          <span className="block truncate text-[13px] font-medium">{s.title}</span>
                          <span className="block truncate text-[11px] text-[var(--muted)]">{web ? s.url!.replace(/^https?:\/\/(www\.)?/, '').split('/')[0] : s.file}</span>
                        </span>
                      </>
                    )
                    return s.file ? (
                      <button key={s.file} onClick={() => onOpenNote(s.file!)} className={`${card} hover:border-violet-500/40`}>{inner(false)}</button>
                    ) : s.url && /^https?:\/\//.test(s.url) ? (
                      <a key={s.url} href={s.url} target="_blank" rel="noreferrer noopener" className={`${card} hover:border-cyan-400/40`}>{inner(true)}</a>
                    ) : null
                  })}
                </div>
              </div>
            )}
          </motion.article>
        )}
      </div>
    </div>
  )
}
