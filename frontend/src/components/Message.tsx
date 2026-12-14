import { AnimatePresence, motion } from 'motion/react'
import { AlertTriangle, Brain, Check, ChevronRight, Cloud, Copy, Database, FilePlus2, FileText, Globe, Pencil, Plug, RotateCcw, Workflow } from 'lucide-react'
import { useMemo, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Msg, Source } from '../lib/chats'
import { RateButtons, RememberButton, SpeakButton } from './AnswerActions'
import { ToolCard } from './ToolCard'

/** Split a "<thinking>…</thinking> answer" stream into its parts (thought may still be open). */
function splitThinking(text: string): { thought: string | null; answer: string; thinkingOpen: boolean } {
  const s = text.indexOf('<thinking>')
  if (s < 0) return { thought: null, answer: text, thinkingOpen: false }
  const e = text.indexOf('</thinking>', s)
  if (e < 0) return { thought: text.slice(s + 10), answer: text.slice(0, s), thinkingOpen: true }
  return { thought: text.slice(s + 10, e).trim(), answer: (text.slice(0, s) + text.slice(e + 11)).trim(), thinkingOpen: false }
}

function hostOf(url: string): string {
  try { return new URL(url).hostname.replace(/^www\./, '') } catch { return url }
}

function dedupe(sources: Source[]): Source[] {
  const best = new Map<string, number>()
  for (const s of sources) best.set(s.file, Math.max(best.get(s.file) ?? 0, s.score))
  return [...best.entries()].map(([file, score]) => ({ file, score })).sort((a, b) => b.score - a.score)
}

/** Fenced code: language label + copy button. Inline code stays plain. */
export function CodeBlock({ children }: { children?: React.ReactNode }) {
  const [copied, setCopied] = useState(false)
  const child = (Array.isArray(children) ? children[0] : children) as React.ReactElement<{ className?: string; children?: React.ReactNode }> | undefined
  const lang = /language-([\w+-]+)/.exec(child?.props?.className ?? '')?.[1]
  const text = String(child?.props?.children ?? '').replace(/\n$/, '')
  return (
    <div className="group/code relative my-3 overflow-hidden rounded-xl border border-[var(--line)] bg-black/30">
      <div className="flex items-center justify-between border-b border-[var(--line)] px-3 py-1.5 text-[11.5px] text-[var(--muted)]">
        <span className="font-mono">{lang ?? 'text'}</span>
        <button onClick={() => { navigator.clipboard?.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1200) }}
          className="inline-flex items-center gap-1 hover:text-[var(--fg)]">
          {copied ? <Check size={12} /> : <Copy size={12} />} {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="!m-0 overflow-x-auto !rounded-none !border-0 !bg-transparent p-3 font-mono text-[12.5px] leading-relaxed">{children}</pre>
    </div>
  )
}
const mdComponents = { pre: CodeBlock }

const noteName = (f: string) => f.split('/').pop()!.replace(/\.md$/, '').replace(/[-_]/g, ' ')

function Collapsible({ icon, label, children, live, defaultOpen = false }: {
  icon: React.ReactNode; label: React.ReactNode; children: React.ReactNode; live?: boolean; defaultOpen?: boolean
}) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className="mb-3 overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--panel)]">
      <button onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-3.5 py-2.5 text-left text-[13px] text-[var(--muted)] hover:text-[var(--fg)]">
        {icon}
        <span className={live ? 'shimmer font-medium' : 'font-medium'}>{label}</span>
        <motion.span animate={{ rotate: open ? 90 : 0 }} className="ml-auto"><ChevronRight size={14} /></motion.span>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.22, ease: 'easeOut' }}>
            <div className="border-t border-[var(--line)] px-3.5 py-3 text-[13px] leading-relaxed text-[var(--muted)]">
              {children}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export function UserMessage({ m, onEdit }: { m: Msg; onEdit?: (text: string) => void }) {
  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
      className="group flex flex-col items-end gap-1.5">
      {m.attached && (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-1 text-[12px] text-violet-300">
          <Plug size={12} /> {m.attached.server} › <span className="font-mono">{m.attached.tool}</span>
        </span>
      )}
      {m.file && (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/30 bg-cyan-400/10 px-2.5 py-1 text-[12px] text-cyan-300">
          <FileText size={12} /> {m.file.name} <span className="opacity-60">· {(m.file.chars / 1000).toFixed(1)}k chars</span>
        </span>
      )}
      {m.text && (
        <div className="max-w-[80%] whitespace-pre-wrap rounded-3xl rounded-br-lg bg-gradient-to-br from-violet-500/90 to-indigo-500/90 px-4.5 py-2.5 text-[15px] leading-relaxed text-white shadow-lg shadow-violet-500/10">
          {m.text}
        </div>
      )}
      {onEdit && m.text && (
        <button onClick={() => onEdit(m.text)} title="Edit and resend"
          className="inline-flex items-center gap-1 text-[12px] text-[var(--muted)] opacity-0 transition-opacity hover:text-[var(--fg)] group-hover:opacity-100">
          <Pencil size={12} /> Edit
        </button>
      )}
    </motion.div>
  )
}

export function AssistantMessage({ m, onRegenerate, onOpenNote, onSaveDoc, onAskCloud, question, chatId }: {
  m: Msg; onRegenerate?: () => void; onOpenNote?: (file: string) => void; onSaveDoc?: (text: string) => void
  onAskCloud?: () => void; question?: string; chatId?: string
}) {
  const { thought, answer, thinkingOpen } = useMemo(() => splitThinking(m.text), [m.text])
  const sources = useMemo(() => dedupe(m.sources ?? []), [m.sources])
  const web = m.web ?? []
  const [copied, setCopied] = useState(false)
  const waiting = m.streaming && !m.text
  const tools = m.tools ?? []
  const toolRunning = tools.some((t) => t.status === 'running')
  const toolOnly = !m.streaming && !answer && tools.length > 0 && !m.error

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
      className="group flex gap-3.5">
      <div className={`orb mt-1 size-7 shrink-0 rounded-full ${m.streaming ? 'orb-pulse' : ''}`} />
      <div className="min-w-0 flex-1">
        {/* retrieval + routing trace */}
        <AnimatePresence>
          {(sources.length > 0 || web.length > 0 || m.fact) && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mb-2.5 flex flex-wrap gap-1.5">
              {m.fact && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[12px] font-medium text-emerald-500">
                  <Database size={12} /> fact lookup · {m.fact.field}
                </span>
              )}
              {web.length > 0 && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 text-[12px] font-medium text-sky-400"
                  title="Your notes didn't cover this, so Rion searched the web (your own SearXNG)">
                  <Globe size={12} /> searched the web
                </span>
              )}
              {web.map((w, i) => (
                <motion.a key={w.url} href={w.url} target="_blank" rel="noopener noreferrer" initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1 }} transition={{ delay: i * 0.06 }} title={`${w.title}\n${w.url}`}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1 text-[12px] text-[var(--muted)] transition-colors hover:border-sky-500/40">
                  <Globe size={12} className="text-sky-400" />
                  <span className="max-w-44 truncate text-[var(--fg)]">{hostOf(w.url)}</span>
                </motion.a>
              ))}
              {sources.map((s, i) => (
                <motion.button key={s.file} initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}
                  transition={{ delay: i * 0.06 }} title={`Open ${s.file} (similarity ${s.score.toFixed(3)})`} onClick={() => onOpenNote?.(s.file)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1 text-[12px] text-[var(--muted)] transition-colors hover:border-violet-500/40">
                  <FileText size={12} className="text-violet-400" />
                  <span className="max-w-48 truncate capitalize text-[var(--fg)]">{noteName(s.file)}</span>
                  <span className="relative h-1 w-8 overflow-hidden rounded-full bg-[var(--line)]">
                    <span className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-violet-500 to-cyan-400"
                      style={{ width: `${Math.min(100, Math.max(8, s.score * 100))}%` }} />
                  </span>
                </motion.button>
              ))}
            </motion.div>
          )}
        </AnimatePresence>

        {tools.map((t, i) => <ToolCard key={i} call={t} />)}

        {thought !== null && (
          <Collapsible icon={<Brain size={14} />} live={thinkingOpen && m.streaming}
            label={thinkingOpen && m.streaming ? 'Thinking…' : 'Thought process'} defaultOpen={false}>
            <p className="whitespace-pre-wrap">{thought || '…'}</p>
          </Collapsible>
        )}

        {waiting ? (
          <div className="flex items-center gap-2 py-1.5 text-[14px]">
            <span className="shimmer font-medium">
              {toolRunning ? 'Running tool…' : tools.length ? 'Reading the result…' : web.length ? 'Reading the search results…' : sources.length ? 'Reading your notes…' : 'Thinking…'}
            </span>
          </div>
        ) : toolOnly ? null : (
          <div className={`prose-rion text-[15px] ${m.streaming ? 'caret' : ''}`}>
            <Markdown remarkPlugins={[remarkGfm]} components={mdComponents}>{answer || (m.streaming ? '' : '_No answer returned._')}</Markdown>
          </div>
        )}

        {m.error && (
          <div className="mt-3 flex items-start gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[13px] text-rose-400">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            <span className="whitespace-pre-wrap">{m.error}</span>
          </div>
        )}

        {m.cloud && (
          <div className="mt-2 inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-[11.5px] text-sky-400"
            title="This answer came from the cloud model in Settings → Answers, not from Rion">
            <Cloud size={12} /> {m.streaming ? 'Asking the cloud…' : `From ${m.cloud.model} (cloud)${m.cloud.ms ? ` · ${(m.cloud.ms / 1000).toFixed(1)}s` : ''}`}
          </div>
        )}

        {onAskCloud && (
          <button onClick={onAskCloud} title="Send only this question to the cloud model you set up"
            className="mt-2 inline-flex items-center gap-1.5 rounded-xl border border-[var(--line)] px-3 py-1.5 text-[12.5px] font-medium hover:border-sky-500/40">
            <Cloud size={13} className="text-sky-400" /> Ask the cloud
          </button>
        )}

        {!m.streaming && (m.notes?.length || m.stats || answer || onRegenerate) ? (
          <div className={`mt-2 flex items-center gap-3 text-[12px] text-[var(--muted)] transition-opacity group-hover:opacity-100 ${onRegenerate ? 'opacity-100' : 'opacity-0 [@media(hover:none)]:opacity-100'}`}>
            <button className="inline-flex items-center gap-1 hover:text-[var(--fg)]"
              onClick={() => { navigator.clipboard?.writeText(answer); setCopied(true); setTimeout(() => setCopied(false), 1200) }}>
              {copied ? <Check size={13} /> : <Copy size={13} />} {copied ? 'Copied' : 'Copy'}
            </button>
            {answer && <SpeakButton id={m.id} text={answer} />}
            {m.traceId && <RateButtons traceId={m.traceId} />}
            {answer && question && !m.memory && !m.error && <RememberButton id={m.id} question={question} answer={answer} chatId={chatId} />}
            {onSaveDoc && answer && (
              <button className="inline-flex items-center gap-1 hover:text-[var(--fg)]" onClick={() => onSaveDoc(answer)} title="Open this answer as a new document">
                <FilePlus2 size={13} /> Save to doc
              </button>
            )}
            {onRegenerate && (
              <button className="inline-flex items-center gap-1 hover:text-[var(--fg)]" onClick={onRegenerate} title="Ask again">
                <RotateCcw size={13} /> Regenerate
              </button>
            )}
            {m.stats && <span>{m.stats.tokens} tokens · {m.stats.tps.toFixed(1)} tok/s{m.stats.secs ? ` · ${m.stats.secs.toFixed(1)}s` : ''}</span>}
            {m.stopped && <span className="text-amber-500">stopped</span>}
          </div>
        ) : null}

        {!m.streaming && m.notes && m.notes.length > 0 && (
          <div className="mt-2">
            <Collapsible icon={<Workflow size={14} />} label={`Pipeline trace · ${m.notes.length}`}>
              <ul className="space-y-1 font-mono text-[12px]">
                {m.notes.map((n, i) => <li key={i}>{n}</li>)}
              </ul>
            </Collapsible>
          </div>
        )}
      </div>
    </motion.div>
  )
}
