// Documents: your own Markdown docs (editable, autosaved, AI edits) and your vault notes (read-only,
// [[wikilinks]] clickable). Research reports are docs too, opened in reading mode.
import { AnimatePresence, motion } from 'motion/react'
import {
  ArrowLeft, BookOpen, Check, Columns2, Copy, Download, Eye, EyeOff, FilePlus2, MoreHorizontal,
  PanelLeft, PenLine, Sparkles, Telescope, Trash2, Wand2, X,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, streamSSE, type ChatEvent, type Doc, type DocMeta, type Note, type NoteInfo } from '../lib/api'
import { toast } from '../lib/toast'
import { fileToMarkdown } from '../lib/importers'
import { SpeakButton } from './AnswerActions'
import { DocsList, type DocsTab } from './DocsList'
import { MarkdownView } from './MarkdownView'

export type DocsTarget = { kind: 'doc'; id: string } | { kind: 'note'; file: string } | { kind: 'new'; title?: string; content?: string }
type Mode = 'edit' | 'split' | 'read'
type AiKind = 'rewrite' | 'shorten' | 'expand' | 'continue' | 'grammar'
const AI: { k: AiKind; label: string; q: string; retrieve?: boolean; hint: string }[] = [
  { k: 'rewrite', label: 'Rewrite', q: 'Rewrite this text so it reads clearly.', hint: 'Clearer wording' },
  { k: 'shorten', label: 'Shorten', q: 'Shorten this text.', hint: 'Fewer words, same meaning' },
  { k: 'expand', label: 'Expand', q: 'Expand this text with more detail.', retrieve: true, hint: 'Adds detail from your notes' },
  { k: 'continue', label: 'Continue', q: 'Continue this text.', hint: 'Writes the next part' },
  { k: 'grammar', label: 'Fix grammar', q: 'Fix the spelling and grammar of this text.', hint: 'Spelling and grammar only' },
]

const words = (t: string) => (t.match(/\S+/g) ?? []).length
const stripFront = (t: string) => t.replace(/^---\n[\s\S]*?\n---\n*/, '')
const frontProps = (t: string): [string, string][] => {
  const m = /^---\n([\s\S]*?)\n---/.exec(t)
  if (!m) return []
  return m[1].split('\n').map((l) => l.split(/:\s*/)).filter((p) => p.length >= 2 && p[1]).map(([k, ...v]) => [k, v.join(': ')])
}
const isCard = (n: Note) => n.file.startsWith('Remembered/')
const cardStatus = (n: Note) => frontProps(n.content).find(([k]) => k === 'status')?.[1] ?? 'active'
const metaOf = (d: Doc): DocMeta => ({ id: d.id, title: d.title, kind: d.kind, created: d.created, updated: d.updated, words: words(d.content), question: d.meta?.question })

export function DocsView({ target, onTargetHandled, onResearch, narrow }: {
  target: DocsTarget | null; onTargetHandled: () => void; onResearch: (q: string) => void; narrow: boolean
}) {
  const [tab, setTab] = useState<DocsTab>('docs')
  const [docs, setDocs] = useState<DocMeta[]>([])
  const [notes, setNotes] = useState<NoteInfo[]>([])
  const [listOpen, setListOpen] = useState(!narrow)
  const [doc, setDoc] = useState<Doc | null>(null)
  const [note, setNote] = useState<Note | null>(null)
  const [history, setHistory] = useState<string[]>([])          // notes visited by following links
  const [mode, setMode] = useState<Mode>('split')
  const [saved, setSaved] = useState<'saved' | 'saving' | 'dirty'>('saved')
  const [menu, setMenu] = useState(false)
  const [confirmDel, setConfirmDel] = useState(false)
  const [sugg, setSugg] = useState<{ kind: AiKind; text: string; streaming: boolean; start: number; end: number; error?: string } | null>(null)
  const taRef = useRef<HTMLTextAreaElement>(null)
  const saveTimer = useRef<number | undefined>(undefined)
  const aiAbort = useRef<AbortController | null>(null)

  useEffect(() => {
    api.docs().then(setDocs).catch(() => {})
    api.notes().then(setNotes).catch(() => {})
  }, [])

  // --- saving: debounced while typing, immediate on Ctrl+S ---
  const saveNow = useCallback(async (d: Doc) => {
    window.clearTimeout(saveTimer.current)
    setSaved('saving')
    try {
      const r = await api.saveDoc({ id: d.id, title: d.title, content: d.content, kind: d.kind, meta: d.meta })
      setSaved('saved')
      setDocs((ds) => [metaOf(r), ...ds.filter((x) => x.id !== r.id)])
    } catch {
      setSaved('dirty')
      toast('Couldn’t save. It will retry on your next change.')
    }
  }, [])
  const edit = (patch: Partial<Doc>) => {
    if (!doc) return
    const next = { ...doc, ...patch }
    setDoc(next)
    setSaved('dirty')
    window.clearTimeout(saveTimer.current)
    saveTimer.current = window.setTimeout(() => saveNow(next), 700)
  }

  // --- opening things ---
  const closeListOnPhone = () => { if (narrow) setListOpen(false) }
  const openDoc = useCallback(async (id: string) => {
    try {
      const d = await api.doc(id)
      setDoc(d); setNote(null); setSaved('saved'); setSugg(null)
      setMode(d.kind === 'research' ? 'read' : 'split')
      closeListOnPhone()
    } catch (e) { toast((e as Error).message) }
  }, [narrow]) // eslint-disable-line react-hooks/exhaustive-deps
  const openNote = useCallback(async (file: string, viaLink = false) => {
    try {
      const n = await api.note(file)
      setHistory((h) => (viaLink && note ? [...h, note.file] : viaLink ? h : []))
      setNote(n); setDoc(null); setSugg(null)
      closeListOnPhone()
    } catch { toast(`Note not found: ${file}`) }
  }, [narrow, note]) // eslint-disable-line react-hooks/exhaustive-deps
  const back = async () => {
    const prev = history[history.length - 1]
    if (!prev) return
    try { setNote(await api.note(prev)); setHistory((h) => h.slice(0, -1)) } catch { setHistory([]) }
  }
  const newDoc = useCallback(async (title = 'Untitled', content = '') => {
    try {
      const d = await api.saveDoc({ title, content, kind: 'doc' })
      setDocs((ds) => [metaOf(d), ...ds])
      setTab('docs')
      setDoc(d); setNote(null); setSaved('saved'); setSugg(null)
      setMode(content ? 'split' : 'edit')
      closeListOnPhone()
      setTimeout(() => taRef.current?.focus(), 60)
    } catch (e) { toast((e as Error).message) }
  }, [narrow]) // eslint-disable-line react-hooks/exhaustive-deps

  // import: text, Markdown, HTML, CSV or PDF files become new documents (several at once is fine)
  const importFiles = async (files: FileList | null) => {
    for (const f of Array.from(files ?? [])) {
      try {
        const { title, content } = await fileToMarkdown(f)
        await newDoc(title, content)
        toast(`Imported ${f.name}`)
      } catch (e) { toast((e as Error).message) }
    }
  }

  useEffect(() => {
    if (!target) return
    if (target.kind === 'doc') { setTab('docs'); openDoc(target.id) }
    else if (target.kind === 'note') { setTab('notes'); openNote(target.file) }
    else newDoc(target.title, target.content)
    onTargetHandled()
  }, [target]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's' && doc) { e.preventDefault(); saveNow(doc) }
      if (e.key === 'Escape' && sugg) { aiAbort.current?.abort(); setSugg(null) }
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [doc, sugg, saveNow])

  // --- AI edits: work on the selection (or the whole doc), show a suggestion to accept or discard ---
  const runAi = async (kind: AiKind, range?: { start: number; end: number }) => {
    if (!doc) return
    const spec = AI.find((a) => a.k === kind)!
    const ta = taRef.current
    let start = range?.start ?? ta?.selectionStart ?? 0
    let end = range?.end ?? ta?.selectionEnd ?? 0
    if (kind === 'continue') start = end = doc.content.length
    else if (start === end) {
      if (doc.content.length > 4000) { toast('Select the part you want Rion to work on.'); return }
      start = 0; end = doc.content.length
    }
    const text = kind === 'continue' ? doc.content.slice(-2000) : doc.content.slice(start, end)
    if (!text.trim()) { toast('Write or select some text first.'); return }
    if (mode === 'read') setMode('split')
    aiAbort.current?.abort()
    const ctl = new AbortController()
    aiAbort.current = ctl
    setSugg({ kind, text: '', streaming: true, start, end })
    try {
      await streamSSE<ChatEvent>('/api/gen', {
        q: spec.q, text, retrieve: !!spec.retrieve, max_new: kind === 'shorten' ? 120 : 240, temp: kind === 'grammar' ? 0.1 : 0.5,
      }, (e) => {
        if (e.type === 'token') setSugg((s) => s && { ...s, text: s.text + e.t })
        else if (e.type === 'error') setSugg((s) => s && { ...s, error: e.message })
      }, ctl.signal)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setSugg((s) => s && { ...s, error: (e as Error).message })
    } finally {
      setSugg((s) => s && { ...s, text: s.text.trim(), streaming: false })
    }
  }
  const accept = () => {
    if (!doc || !sugg) return
    const c = doc.content
    const ins = sugg.kind === 'continue' && c && !/\s$/.test(c) ? ' ' + sugg.text : sugg.text
    edit({ content: c.slice(0, sugg.start) + ins + c.slice(sugg.end) })
    setSugg(null)
  }

  // --- document actions ---
  const exportMd = () => {
    if (!doc) return
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([doc.content], { type: 'text/markdown' }))
    a.download = `${doc.title.replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '-') || 'document'}.md`
    a.click()
    URL.revokeObjectURL(a.href)
  }
  const addToNotes = async () => {
    if (!doc) return
    setMenu(false)
    try {
      await saveNow(doc)
      const r = await api.docToNotes(doc.id)
      toast(`Added as ${r.file}. Re-indexing so Rion can find it…`, { busy: true })
      let tries = 0                                 // give up after ~20 min (the job's own timeout is 30)
      const poll = setInterval(async () => {
        const s = await api.reindex().catch(() => null)
        if (++tries > 480) clearInterval(poll)
        if (s && s.state !== 'running') {
          clearInterval(poll)
          toast(s.message)
          api.notes().then(setNotes).catch(() => {})
        }
      }, 2500)
    } catch (e) { toast((e as Error).message) }
  }
  // memory cards (rion_memory/Remembered/): Forget is a soft delete -- the card stays, marked forgotten
  const forget = async () => {
    if (!note) return
    try {
      await api.forget(note.file)
      setNote(await api.note(note.file))
      toast('Forgotten. Rion won’t use it any more.')
    } catch (e) { toast((e as Error).message) }
  }
  const del = async () => {
    if (!doc) return
    await api.deleteDoc(doc.id).catch(() => {})
    setDocs((ds) => ds.filter((d) => d.id !== doc.id))
    setDoc(null); setConfirmDel(false); setMenu(false)
  }

  // --- notes: [[wikilinks]] become note links ---
  const byName = useMemo(() => {
    const m = new Map<string, string>()
    for (const n of notes) {
      m.set(n.file.split('/').pop()!.replace(/\.md$/, '').toLowerCase(), n.file)
      m.set(n.title.toLowerCase(), n.file)
    }
    return m
  }, [notes])
  const linkify = useCallback((t: string) => t.replace(/\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]/g, (_m, name: string, alias?: string) => {
    const f = byName.get(name.trim().toLowerCase())
    const label = (alias ?? name).trim()
    return f ? `[${label}](note:${encodeURI(f)})` : label
  }), [byName])

  const modeBtn = (m: Mode, icon: React.ReactNode, label: string) => (
    <button key={m} onClick={() => setMode(m)} title={label}
      className={`relative rounded-lg px-2.5 py-1.5 ${mode === m ? 'text-[var(--fg)]' : 'text-[var(--muted)] hover:text-[var(--fg)]'}`}>
      {mode === m && <motion.span layoutId="doc-mode" className="absolute inset-0 rounded-lg bg-[var(--bg)] shadow-sm" />}
      <span className="relative flex items-center gap-1.5 text-[12.5px] font-medium">{icon}<span className="max-md:hidden">{label}</span></span>
    </button>
  )
  const iconBtn = 'rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]'
  const menuItem = 'flex w-full items-center gap-2 rounded-xl px-3 py-2 hover:bg-[var(--line)]'
  const showEditor = mode === 'edit' || (mode === 'split' && !narrow)
  const showPreview = mode === 'read' || (mode === 'split' && !narrow)

  return (
    <div className="relative flex min-h-0 flex-1">
      <AnimatePresence initial={false}>
        {listOpen && (
          <motion.div initial={{ width: 0, opacity: 0 }} animate={{ width: 260, opacity: 1 }} exit={{ width: 0, opacity: 0 }}
            transition={{ duration: 0.2 }} className={`h-full overflow-hidden ${narrow ? 'absolute inset-y-0 left-0 z-20 shadow-2xl' : ''}`}>
            <DocsList tab={tab} onTab={setTab} docs={docs} notes={notes} activeDoc={doc?.id} activeNote={note?.file}
              onOpenDoc={openDoc} onOpenNote={(f) => openNote(f)} onNewDoc={() => newDoc()} onImport={importFiles} />
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex min-w-0 flex-1 flex-col">
        {/* toolbar */}
        <div className="flex items-center gap-2 border-b border-[var(--line)] px-3 py-2">
          <button onClick={() => setListOpen((o) => !o)} title="Documents and notes" className={iconBtn}><PanelLeft size={16} /></button>
          {doc ? (
            <>
              <input value={doc.title} onChange={(e) => edit({ title: e.target.value })} placeholder="Untitled"
                className="min-w-0 flex-1 bg-transparent text-[15px] font-semibold outline-none" />
              <span className="shrink-0 text-[11.5px] text-[var(--muted)] max-sm:hidden">
                {saved === 'saving' ? 'Saving…' : saved === 'dirty' ? 'Edited' : <span className="inline-flex items-center gap-1"><Check size={12} />Saved</span>}
              </span>
              <div className="flex shrink-0 gap-0.5 rounded-xl bg-[var(--line)] p-0.5">
                {modeBtn('edit', <PenLine size={13} />, 'Write')}
                {!narrow && modeBtn('split', <Columns2 size={13} />, 'Split')}
                {modeBtn('read', <Eye size={13} />, 'Read')}
              </div>
              <div className="relative shrink-0">
                <button onClick={() => setMenu((m) => !m)} title="More" className={iconBtn}><MoreHorizontal size={17} /></button>
                <AnimatePresence>
                  {menu && (
                    <motion.div initial={{ opacity: 0, y: -4, scale: 0.97 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -4, scale: 0.97 }}
                      className="absolute right-0 top-9 z-30 w-56 overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--bg)] p-1 text-[13px] shadow-2xl"
                      onMouseLeave={() => { setMenu(false); setConfirmDel(false) }}>
                      <button onClick={() => { exportMd(); setMenu(false) }} className={menuItem}><Download size={14} /> Export as Markdown</button>
                      <button onClick={() => { navigator.clipboard?.writeText(doc.content); toast('Copied'); setMenu(false) }} className={menuItem}><Copy size={14} /> Copy all</button>
                      <button onClick={addToNotes} className={menuItem}><BookOpen size={14} /> Add to my notes</button>
                      <button onClick={() => (confirmDel ? del() : setConfirmDel(true))} className={`${menuItem} text-rose-400 hover:!bg-rose-500/10`}>
                        <Trash2 size={14} /> {confirmDel ? 'Click again to delete' : 'Delete document'}
                      </button>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </>
          ) : note ? (
            <>
              {history.length > 0 && <button onClick={back} title="Back" className={iconBtn}><ArrowLeft size={16} /></button>}
              <div className="min-w-0 flex-1">
                <div className="truncate text-[11px] text-[var(--muted)]">{note.file.split('/').slice(0, -1).join(' / ') || 'notes'}</div>
                <div className={`truncate text-[15px] font-semibold ${isCard(note) ? '' : 'capitalize'}`}>{note.title}</div>
              </div>
              {isCard(note) ? (
                cardStatus(note) === 'active' && (
                  <button onClick={forget} title="Rion stops using this memory. The card stays here, marked forgotten."
                    className="flex shrink-0 items-center gap-1.5 rounded-xl border border-[var(--line)] px-2.5 py-1.5 text-[12.5px] hover:border-rose-500/50 hover:text-rose-400">
                    <EyeOff size={13} /> Forget
                  </button>
                )
              ) : (
                <button onClick={() => onResearch(note.title)}
                  className="flex shrink-0 items-center gap-1.5 rounded-xl border border-[var(--line)] px-2.5 py-1.5 text-[12.5px] hover:border-cyan-400/50">
                  <Telescope size={13} /> Research
                </button>
              )}
              <button onClick={() => newDoc(note.title, stripFront(note.content))}
                className="flex shrink-0 items-center gap-1.5 rounded-xl border border-[var(--line)] px-2.5 py-1.5 text-[12.5px] hover:border-violet-500/50">
                <Copy size={13} /> <span className="max-sm:hidden">Copy to new doc</span>
              </button>
            </>
          ) : <span className="text-[13px] text-[var(--muted)]">Documents</span>}
        </div>

        {/* AI bar */}
        {doc && mode !== 'read' && (
          <div className="flex items-center gap-1 overflow-x-auto border-b border-[var(--line)] px-3 py-1.5">
            <span className="mr-1 flex shrink-0 items-center gap-1 text-[11.5px] font-medium text-[var(--muted)]"><Sparkles size={13} className="text-violet-400" /> Rion</span>
            {AI.map((a) => (
              <button key={a.k} onClick={() => runAi(a.k)} disabled={!!sugg?.streaming} title={a.hint}
                className="shrink-0 rounded-lg px-2.5 py-1 text-[12.5px] text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)] disabled:opacity-40">
                {a.label}
              </button>
            ))}
            <span className="ml-auto shrink-0 pl-2 text-[11px] text-[var(--muted)] max-md:hidden">Select text first, or it uses the whole document</span>
          </div>
        )}

        {/* body */}
        <div className="relative min-h-0 flex-1">
          {doc ? (
            <div className={`grid h-full ${showEditor && showPreview ? 'grid-cols-2' : 'grid-cols-1'}`}>
              {showEditor && (
                <textarea ref={taRef} value={doc.content} onChange={(e) => edit({ content: e.target.value })} spellCheck
                  placeholder="Start writing… Markdown works: # headings, **bold**, - lists, | tables |"
                  className={`h-full resize-none bg-transparent px-6 py-5 font-mono text-[13.5px] leading-[1.75] outline-none placeholder:text-[var(--muted)] ${showPreview ? 'border-r border-[var(--line)]' : ''}`} />
              )}
              {showPreview && (
                <div className="h-full overflow-y-auto px-6 py-5">
                  <div className={mode === 'read' ? 'mx-auto max-w-3xl' : ''}>
                    {doc.kind === 'research' && mode === 'read' && doc.meta?.secs !== undefined && (
                      <div className="mb-4 flex flex-wrap gap-1.5 text-[11.5px]">
                        <span className="rounded-full bg-cyan-400/10 px-2.5 py-1 text-cyan-400">Research report</span>
                        <span className="rounded-full bg-[var(--line)] px-2.5 py-1 text-[var(--muted)]">{doc.meta.sections} parts</span>
                        <span className="rounded-full bg-[var(--line)] px-2.5 py-1 text-[var(--muted)]">{doc.meta.sources?.length ?? 0} sources</span>
                        <span className="rounded-full bg-[var(--line)] px-2.5 py-1 text-[var(--muted)]">{doc.meta.secs}s</span>
                      </div>
                    )}
                    <MarkdownView text={doc.content || '_Nothing here yet._'} onOpenNote={(f) => openNote(f)} className="text-[15px]" />
                  </div>
                </div>
              )}
            </div>
          ) : note ? (
            <div className="h-full overflow-y-auto px-6 py-5">
              <div className="mx-auto max-w-3xl">
                {frontProps(note.content).length > 0 && (
                  <div className="mb-4 flex flex-wrap gap-1.5">
                    {frontProps(note.content).map(([k, v]) => (
                      <span key={k} className="rounded-full bg-[var(--line)] px-2.5 py-1 text-[11.5px] text-[var(--muted)]"><span className="opacity-70">{k}</span> · {v}</span>
                    ))}
                  </div>
                )}
                <MarkdownView text={linkify(stripFront(note.content))} onOpenNote={(f) => openNote(f, true)} className="text-[15px]" />
              </div>
            </div>
          ) : (
            <div className="grid h-full place-items-center p-6 text-center">
              <div>
                <div className="orb mx-auto mb-4 size-12 rounded-full" />
                <div className="text-[17px] font-semibold">Your documents</div>
                <p className="mx-auto mt-1.5 max-w-sm text-[13.5px] text-[var(--muted)]">Write with Rion’s help, open any of your notes, or read past research reports.</p>
                <div className="mt-4 flex justify-center gap-2">
                  <button onClick={() => newDoc()}
                    className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-500 to-indigo-500 px-4 py-2 text-[13.5px] font-medium text-white shadow-lg shadow-violet-500/20">
                    <FilePlus2 size={15} /> New document
                  </button>
                  <button onClick={() => { setTab('notes'); setListOpen(true) }} className="flex items-center gap-2 rounded-xl border border-[var(--line)] px-4 py-2 text-[13.5px]">
                    <BookOpen size={15} /> Browse notes
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* AI suggestion */}
          <AnimatePresence>
            {sugg && (
              <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 16 }}
                className="absolute inset-x-3 bottom-3 z-20 mx-auto max-w-2xl overflow-hidden rounded-2xl border border-violet-500/30 bg-[var(--bg)] shadow-2xl shadow-violet-500/10">
                <div className="flex items-center gap-2 border-b border-[var(--line)] px-3.5 py-2 text-[12.5px]">
                  <Wand2 size={14} className="text-violet-400" />
                  <span className={sugg.streaming ? 'shimmer font-medium' : 'font-medium'}>{AI.find((a) => a.k === sugg.kind)!.label}{sugg.streaming ? '…' : ''}</span>
                  <button onClick={() => { aiAbort.current?.abort(); setSugg(null) }} className="ml-auto rounded-md p-1 text-[var(--muted)] hover:text-[var(--fg)]"><X size={14} /></button>
                </div>
                <div className="max-h-56 overflow-y-auto whitespace-pre-wrap px-3.5 py-3 text-[14px] leading-relaxed">
                  {sugg.error ? <span className="text-rose-400">{sugg.error}</span> : sugg.text || <span className="text-[var(--muted)]">…</span>}
                </div>
                {!sugg.streaming && !sugg.error && (
                  <div className="flex gap-2 border-t border-[var(--line)] px-3.5 py-2">
                    <button onClick={accept} disabled={!sugg.text}
                      className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-violet-500 to-indigo-500 px-3 py-1.5 text-[12.5px] font-medium text-white disabled:opacity-40">
                      <Check size={13} /> {sugg.kind === 'continue' ? 'Insert' : 'Replace'}
                    </button>
                    <button onClick={() => runAi(sugg.kind, { start: sugg.start, end: sugg.end })}
                      className="rounded-lg px-3 py-1.5 text-[12.5px] text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">Try again</button>
                    <button onClick={() => setSugg(null)}
                      className="rounded-lg px-3 py-1.5 text-[12.5px] text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">Discard</button>
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {doc && (
          <div className="flex gap-3 border-t border-[var(--line)] px-4 py-1.5 text-[11px] tabular-nums text-[var(--muted)]">
            <span>{words(doc.content).toLocaleString()} words</span>
            <span>{Math.max(1, Math.round(words(doc.content) / 230))} min read</span>
            <SpeakButton id={`doc-${doc.id}`} text={doc.content} className="ml-auto" />
            <span className="max-sm:hidden">Ctrl S saves now</span>
          </div>
        )}
      </div>

    </div>
  )
}
