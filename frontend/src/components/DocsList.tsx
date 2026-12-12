// The Documents view's left pane: your documents and your vault notes, with search, New document,
// and Import (button or drop files on the pane).
import { motion } from 'motion/react'
import { FilePlus2, FileText, Folder, Search, Telescope, Upload } from 'lucide-react'
import { useRef, useState } from 'react'
import type { DocMeta, NoteInfo } from '../lib/api'

export type DocsTab = 'docs' | 'notes'

const ago = (iso?: string) => {
  if (!iso) return ''
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  return s < 60 ? 'just now' : s < 3600 ? `${Math.floor(s / 60)}m ago` : s < 86400 ? `${Math.floor(s / 3600)}h ago` : new Date(iso).toLocaleDateString()
}

export function DocsList({ tab, onTab, docs, notes, activeDoc, activeNote, onOpenDoc, onOpenNote, onNewDoc, onImport }: {
  tab: DocsTab; onTab: (t: DocsTab) => void; docs: DocMeta[]; notes: NoteInfo[]
  activeDoc?: string; activeNote?: string
  onOpenDoc: (id: string) => void; onOpenNote: (file: string) => void; onNewDoc: () => void; onImport: (files: FileList | null) => void
}) {
  const [query, setQuery] = useState('')
  const [dropping, setDropping] = useState(false)
  const importRef = useRef<HTMLInputElement>(null)

  const ql = query.trim().toLowerCase()
  const shownDocs = docs.filter((d) => !ql || d.title.toLowerCase().includes(ql))
  const noteGroups = new Map<string, NoteInfo[]>()            // folder -> notes, at most 300 shown
  for (const n of notes.filter((n) => !ql || n.title.toLowerCase().includes(ql) || n.file.toLowerCase().includes(ql)).slice(0, 300)) {
    const k = n.folder || 'notes'
    noteGroups.set(k, [...(noteGroups.get(k) ?? []), n])
  }

  const dashed = 'items-center gap-2 rounded-xl border border-dashed border-[var(--line)] py-2 text-[13px] text-[var(--muted)] hover:border-violet-500/50 hover:text-[var(--fg)]'

  return (
    <div onDragOver={(e) => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setDropping(true) } }}
      onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node)) setDropping(false) }}
      onDrop={(e) => { e.preventDefault(); setDropping(false); onTab('docs'); onImport(e.dataTransfer.files) }}
      className={`relative flex h-full w-[260px] shrink-0 flex-col border-r bg-[var(--panel)] ${dropping ? 'border-cyan-400/70' : 'border-[var(--line)]'}`}>
      {dropping && (
        <div className="pointer-events-none absolute inset-0 z-10 grid place-items-center bg-cyan-400/10 px-6 text-center text-[13px] font-medium text-cyan-300">
          Drop to import as documents
        </div>
      )}
      <div className="flex gap-1 p-2.5">
        {(['docs', 'notes'] as const).map((t) => (
          <button key={t} onClick={() => onTab(t)}
            className={`relative flex-1 rounded-lg px-2 py-1.5 text-[12.5px] font-medium ${tab === t ? 'text-[var(--fg)]' : 'text-[var(--muted)] hover:text-[var(--fg)]'}`}>
            {tab === t && <motion.span layoutId="docs-tab" className="absolute inset-0 rounded-lg bg-[var(--line)]" />}
            <span className="relative">{t === 'docs' ? `Documents · ${docs.length}` : `Notes · ${notes.length}`}</span>
          </button>
        ))}
      </div>
      <div className="px-2.5">
        <div className="flex items-center gap-2 rounded-xl border border-[var(--line)] px-2.5 py-1.5">
          <Search size={13} className="text-[var(--muted)]" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder={tab === 'docs' ? 'Search documents' : 'Search notes'}
            className="w-full bg-transparent text-[13px] outline-none placeholder:text-[var(--muted)]" />
        </div>
        {tab === 'docs' && (
          <div className="mt-2 flex gap-1.5">
            <button onClick={onNewDoc} className={`flex flex-1 px-3 ${dashed}`}><FilePlus2 size={14} /> New document</button>
            <button onClick={() => importRef.current?.click()} title="Import text, Markdown, HTML, CSV or PDF (or drop files here)"
              className={`flex px-2.5 ${dashed}`}><Upload size={14} /> Import</button>
            <input ref={importRef} type="file" multiple hidden accept=".md,.markdown,.txt,.html,.htm,.csv,.tsv,.json,.yaml,.yml,.log,.pdf"
              onChange={(e) => { onImport(e.target.files); e.target.value = '' }} />
          </div>
        )}
      </div>
      <div className="mt-2 flex-1 overflow-y-auto px-1.5 pb-3">
        {tab === 'docs' ? (
          shownDocs.length ? shownDocs.map((d) => (
            <button key={d.id} onClick={() => onOpenDoc(d.id)}
              className={`flex w-full items-start gap-2 rounded-xl px-2.5 py-2 text-left ${activeDoc === d.id ? 'bg-[var(--line)]' : 'hover:bg-[var(--line)]/60'}`}>
              {d.kind === 'research'
                ? <Telescope size={14} className="mt-0.5 shrink-0 text-cyan-400" />
                : <FileText size={14} className="mt-0.5 shrink-0 text-violet-400" />}
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[13px]">{d.title}</span>
                <span className="block text-[11px] text-[var(--muted)]">{ago(d.updated)} · {d.words} words</span>
              </span>
            </button>
          )) : <p className="px-3 py-6 text-center text-[12.5px] text-[var(--muted)]">{ql ? 'No matches' : 'No documents yet'}</p>
        ) : [...noteGroups].map(([folder, ns]) => (
          <div key={folder} className="mb-2">
            <div className="flex items-center gap-1.5 px-2.5 pb-0.5 pt-1.5 text-[10.5px] font-medium uppercase tracking-wider text-[var(--muted)]">
              <Folder size={11} />{folder}
            </div>
            {ns.map((n) => (
              <button key={n.file} onClick={() => onOpenNote(n.file)}
                className={`block w-full truncate rounded-lg px-2.5 py-1 text-left text-[12.5px] capitalize ${activeNote === n.file ? 'bg-[var(--line)] text-[var(--fg)]' : 'text-[var(--muted)] hover:bg-[var(--line)]/60 hover:text-[var(--fg)]'}`}>
                {n.title}
              </button>
            ))}
          </div>
        ))}
      </div>
    </div>
  )
}
