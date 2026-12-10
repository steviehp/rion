// Settings: one place for appearance, model loading, answer style, retrieval, tools and data.
// Live settings (Answers / Notes / Tools) save as you change them and apply to the running model
// without a reload; Model settings restart the model, so they wait for an explicit "Restart".
import { AnimatePresence, motion } from 'motion/react'
import {
  BookOpen, Check, Cpu, Database, Download, Info, Loader2, Monitor, Moon, Palette, Plug, RotateCcw, Sliders,
  Sun, Telescope, Trash2, X,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, type LiveSettings, type ModelInfo, type ResearchSettings, type Settings, type Status, type SystemInfo } from '../lib/api'
import type { Chat } from '../lib/chats'

export type SettingsSection = 'appearance' | 'model' | 'answers' | 'retrieval' | 'research' | 'tools' | 'data' | 'about'
type Section = SettingsSection
const SECTIONS: { id: Section; label: string; icon: React.ReactNode }[] = [
  { id: 'appearance', label: 'Appearance', icon: <Palette size={15} /> },
  { id: 'model', label: 'Model', icon: <Cpu size={15} /> },
  { id: 'answers', label: 'Answers', icon: <Sliders size={15} /> },
  { id: 'retrieval', label: 'Notes & facts', icon: <BookOpen size={15} /> },
  { id: 'research', label: 'Research', icon: <Telescope size={15} /> },
  { id: 'tools', label: 'Tools', icon: <Plug size={15} /> },
  { id: 'data', label: 'Your data', icon: <Database size={15} /> },
  { id: 'about', label: 'About', icon: <Info size={15} /> },
]

const PRESETS: { name: string; hint: string; v: Partial<LiveSettings> }[] = [
  { name: 'Precise', hint: 'Sticks closest to your notes', v: { temp: 0.1, top_k: 20, repetition_penalty: 1.15 } },
  { name: 'Balanced', hint: 'The default', v: { temp: 0.3, top_k: 40, repetition_penalty: 1.15 } },
  { name: 'Creative', hint: 'More varied wording, more mistakes', v: { temp: 0.8, top_k: 80, repetition_penalty: 1.1 } },
]

function Toggle({ on, onChange, disabled }: { on: boolean; onChange: (v: boolean) => void; disabled?: boolean }) {
  return (
    <button role="switch" aria-checked={on} disabled={disabled} onClick={() => onChange(!on)}
      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors disabled:opacity-40 ${on ? 'bg-gradient-to-r from-violet-500 to-cyan-400' : 'bg-[var(--line)]'}`}>
      <motion.span layout transition={{ type: 'spring', stiffness: 500, damping: 32 }}
        className={`absolute top-0.5 size-4 rounded-full bg-white shadow ${on ? 'right-0.5' : 'left-0.5'}`} />
    </button>
  )
}

function Row({ title, desc, children }: { title: string; desc?: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-4 border-b border-[var(--line)] py-3.5 last:border-0 max-sm:flex-col max-sm:items-start max-sm:gap-2">
      <div className="min-w-0 flex-1">
        <div className="text-[14px] font-medium">{title}</div>
        {desc && <div className="mt-0.5 text-[12.5px] leading-snug text-[var(--muted)]">{desc}</div>}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  )
}

function Slider({ value, min, max, step, onChange, fmt = (v) => String(v) }: {
  value: number; min: number; max: number; step: number; onChange: (v: number) => void; fmt?: (v: number) => string
}) {
  const pct = ((value - min) / (max - min)) * 100
  return (
    <div className="flex w-56 items-center gap-3">
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))}
        className="rion-range h-1.5 flex-1 cursor-pointer appearance-none rounded-full"
        style={{ background: `linear-gradient(to right, rgb(139 92 246) ${pct}%, var(--line) ${pct}%)` }} />
      <span className="w-11 text-right font-mono text-[12.5px] tabular-nums">{fmt(value)}</span>
    </div>
  )
}

function Seg<T extends string>({ value, options, onChange }: {
  value: T; options: { v: T; label: React.ReactNode; disabled?: boolean; title?: string }[]; onChange: (v: T) => void
}) {
  const group = options.map((x) => x.v).join('-')
  return (
    <div className="flex gap-1 rounded-xl bg-[var(--line)] p-1">
      {options.map((o) => (
        <button key={o.v} disabled={o.disabled} title={o.title} onClick={() => onChange(o.v)}
          className={`relative rounded-lg px-3 py-1.5 text-[12.5px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-35 ${value === o.v ? 'text-[var(--fg)]' : 'text-[var(--muted)] hover:text-[var(--fg)]'}`}>
          {value === o.v && <motion.span layoutId={`seg-${group}`} className="absolute inset-0 rounded-lg bg-[var(--bg)] shadow-sm" />}
          <span className="relative flex items-center gap-1.5">{o.label}</span>
        </button>
      ))}
    </div>
  )
}

export type ThemePref = 'dark' | 'light' | 'system'

export function SettingsPanel({ initialSection = 'answers', onClose, theme, onTheme, status, chats, onDeleteAllChats, onOpenMcp, onModelChanged }: {
  initialSection?: SettingsSection; onClose: () => void; theme: ThemePref; onTheme: (t: ThemePref) => void
  status: Status | null; chats: Chat[]; onDeleteAllChats: () => void; onOpenMcp: () => void; onModelChanged: () => void
}) {
  const [section, setSection] = useState<Section>(initialSection)
  const [research, setResearch] = useState<ResearchSettings | null>(null)
  const [traceStats, setTraceStats] = useState<{ total: number; up: number } | null>(null)
  useEffect(() => { if (section === 'research') api.traces().then(setTraceStats).catch(() => {}) }, [section])
  const rTimer = useRef<number | undefined>(undefined)
  const [s, setS] = useState<Settings | null>(null)
  const [live, setLive] = useState<LiveSettings | null>(null)
  const [saveState, setSaveState] = useState<'idle' | 'saving' | 'saved' | 'queued' | 'error'>('idle')
  const [models, setModels] = useState<ModelInfo[]>([])
  const [sys, setSys] = useState<SystemInfo | null>(null)
  const [draft, setDraft] = useState<{ ckpt: string; gpu: string; think: boolean } | null>(null)
  const [restarting, setRestarting] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [confirmWipe, setConfirmWipe] = useState(false)
  const timer = useRef<number | undefined>(undefined)
  const dirty = useRef<Partial<LiveSettings>>({})

  useEffect(() => {
    api.settings().then((r) => { setS(r); setLive(r.live); setResearch(r.research); setDraft({ ckpt: r.ckpt, gpu: r.gpu, think: r.think }) })
      .catch((e) => setErr(String(e)))
    api.models().then(setModels).catch(() => {})
    api.system().then(setSys).catch(() => {})
  }, [])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  // live settings: debounce, then send only what changed
  const change = (patch: Partial<LiveSettings>) => {
    setLive((l) => (l ? { ...l, ...patch } : l))
    dirty.current = { ...dirty.current, ...patch }
    setSaveState('saving')
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(async () => {
      const send = dirty.current
      dirty.current = {}
      try {
        const r = await api.saveSettings(send)
        setSaveState(r.applied_now ? 'saved' : 'queued')
      } catch { setSaveState('error') }
    }, 450)
  }

  // research settings: saved (debounced), used by the next research run
  const changeResearch = (patch: Partial<ResearchSettings>) => {
    setResearch((r) => (r ? { ...r, ...patch } : r))
    setSaveState('saving')
    window.clearTimeout(rTimer.current)
    rTimer.current = window.setTimeout(async () => {
      try { await api.saveResearch(patch); setSaveState('saved') } catch { setSaveState('error') }
    }, 450)
  }

  const resetLive = () => {
    if (!s) return
    change(Object.fromEntries(Object.entries(s.spec).map(([k, v]) => [k, v.default])) as unknown as LiveSettings)
  }

  const modelDirty = !!(s && draft && (draft.ckpt !== s.ckpt || draft.gpu !== s.gpu || draft.think !== s.think))
  const restart = async () => {
    if (!draft) return
    setRestarting(true); setErr(null)
    try {
      await api.setModel(draft.ckpt, draft.think, draft.gpu)
      setS((x) => (x ? { ...x, ...draft } : x))
      onModelChanged()
    } catch (e) { setErr((e as Error).message) } finally { setRestarting(false) }
  }

  const exportChats = () => {
    const blob = new Blob([JSON.stringify(chats, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `rion-chats-${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const is4b = !!draft && (models.find((m) => m.id === draft.ckpt)?.size === '4b' || draft.ckpt.includes('4b'))

  const body = () => {
    if (!s || !live || !draft) {
      return <div className="grid h-40 place-items-center text-[var(--muted)]">{err ?? <Loader2 className="animate-spin" size={18} />}</div>
    }
    switch (section) {
      case 'appearance':
        return (
          <Row title="Theme" desc="System follows your computer's light/dark setting.">
            <Seg value={theme} onChange={onTheme} options={[
              { v: 'light', label: <><Sun size={13} /> Light</> },
              { v: 'dark', label: <><Moon size={13} /> Dark</> },
              { v: 'system', label: <><Monitor size={13} /> System</> },
            ]} />
          </Row>
        )
      case 'model':
        return (
          <>
            <Row title="Checkpoint" desc="Which trained Rion answers you.">
              <select value={draft.ckpt} onChange={(e) => setDraft({ ...draft, ckpt: e.target.value })}
                className="w-56 rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-[13px] outline-none focus:border-violet-500/60">
                {models.map((m) => <option key={m.id} value={m.id}>{m.name} · {m.size.toUpperCase()}</option>)}
                {!models.some((m) => m.id === draft.ckpt) && <option value={draft.ckpt}>{draft.ckpt}</option>}
              </select>
            </Row>
            <Row title="Run on" desc={s.heal_active ? 'The PRO 2000 is busy healing the 4B, so it’s locked until that finishes.' : 'The T2000 has no bf16, so it’s slower than the PRO 2000.'}>
              <Seg value={draft.gpu} onChange={(gpu) => setDraft({ ...draft, gpu })} options={[
                { v: '', label: 'CPU' },
                { v: '0', label: 'T2000' },
                { v: '1', label: 'PRO 2000', disabled: s.heal_active, title: s.heal_active ? 'Busy training (rion-heal-c92)' : undefined },
              ]} />
            </Row>
            <Row title="Think before answering" desc="Shows a thought process first. Only think-trained checkpoints do this well.">
              <Toggle on={draft.think} onChange={(think) => setDraft({ ...draft, think })} />
            </Row>
            {is4b && draft.gpu !== '1' && (
              <p className="mt-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[12.5px] text-amber-500">
                The 4B needs about 8 GB in bf16 and the PRO 2000 to run well. Elsewhere it will be very slow or fail to load.
              </p>
            )}
            <div className="mt-4 flex flex-wrap items-center justify-end gap-3">
              {err && <span className="text-[12.5px] text-rose-400">{err}</span>}
              <span className="text-[12px] text-[var(--muted)]">Now: {status?.ckpt.split('/').slice(-2, -1)[0]} on {status?.device}</span>
              <motion.button whileTap={{ scale: 0.97 }} disabled={!modelDirty || restarting} onClick={restart}
                className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-violet-500 to-cyan-500 px-3.5 py-2 text-[13px] font-medium text-white shadow-lg shadow-violet-500/20 disabled:opacity-40">
                {restarting ? <Loader2 size={14} className="animate-spin" /> : <RotateCcw size={14} />} Restart with these
              </motion.button>
            </div>
          </>
        )
      case 'answers':
        return (
          <>
            <div className="mb-2 grid grid-cols-3 gap-2">
              {PRESETS.map((p) => {
                const on = Object.entries(p.v).every(([k, v]) => live[k as keyof LiveSettings] === v)
                return (
                  <button key={p.name} onClick={() => change(p.v)}
                    className={`rounded-2xl border px-3 py-2.5 text-left transition-colors ${on ? 'border-violet-500/60 bg-violet-500/10' : 'border-[var(--line)] hover:border-violet-500/30'}`}>
                    <div className="flex items-center gap-1.5 text-[13.5px] font-medium">{p.name}{on && <Check size={13} className="text-violet-400" />}</div>
                    <div className="text-[11.5px] leading-snug text-[var(--muted)]">{p.hint}</div>
                  </button>
                )
              })}
            </div>
            <Row title="Temperature" desc="Higher = more varied wording. Rion is most accurate low.">
              <Slider value={live.temp} min={0} max={1.5} step={0.05} onChange={(temp) => change({ temp })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Max answer length" desc="In tokens (about ¾ of a word each).">
              <Slider value={live.max_new} min={32} max={1024} step={16} onChange={(max_new) => change({ max_new })} />
            </Row>
            <Row title="Top-k" desc="Only pick from the k likeliest next tokens.">
              <Slider value={live.top_k} min={1} max={200} step={1} onChange={(top_k) => change({ top_k })} />
            </Row>
            <Row title="Repetition penalty" desc="Discourages repeating the same words.">
              <Slider value={live.repetition_penalty} min={1} max={1.6} step={0.01} onChange={(repetition_penalty) => change({ repetition_penalty })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Min-p" desc="Drops tokens far less likely than the best one. 0 = off.">
              <Slider value={live.min_p} min={0} max={0.3} step={0.01} onChange={(min_p) => change({ min_p })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Loop breaker (DRY)" desc="Stops the model repeating whole phrases. 0 = off.">
              <Slider value={live.dry} min={0} max={2} step={0.05} onChange={(dry) => change({ dry })} fmt={(v) => v.toFixed(2)} />
            </Row>
          </>
        )
      case 'retrieval':
        return (
          <>
            <Row title="Notes per answer" desc="How many vault chunks Rion reads before answering.">
              <Slider value={live.k} min={1} max={10} step={1} onChange={(k) => change({ k })} />
            </Row>
            <Row title="Minimum relevance" desc="Ignore notes that match less than this. Higher = fewer, surer sources.">
              <Slider value={live.min_score} min={0} max={0.8} step={0.01} onChange={(min_score) => change({ min_score })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Fact lookup" desc="Answer simple questions (founded, CEO, HQ…) straight from the fact table.">
              <Toggle on={!live.no_facts} onChange={(v) => change({ no_facts: !v })} />
            </Row>
            <Row title="Use my memories" desc="Let answers draw on what you asked Rion to remember (Notes → Remembered).">
              <Toggle on={!live.no_memory} onChange={(v) => change({ no_memory: !v })} />
            </Row>
          </>
        )
      case 'research':
        if (!research) return null
        return (
          <>
            <p className="mb-1 text-[12.5px] leading-snug text-[var(--muted)]">
              Research splits your question into topics (the companies, people or notes it’s about), writes one part per topic and aspect, then sums up. These apply to the next run.
            </p>
            <Row title="Report style" desc="Deep: a long page per topic, from your notes, the topic’s Wikipedia article and web searches, with quotes, a timeline and every source. Short: a few lines from your notes.">
              <Seg value={research.style} onChange={(style) => changeResearch({ style })} options={[
                { v: 'deep', label: 'Deep' },
                { v: 'short', label: 'Short' },
              ]} />
            </Row>
            {research.style === 'deep' && (
              <Row title="Use the web" desc="Read each topic’s Wikipedia article and search the web for news and controversies. Off: your notes only.">
                <Toggle on={research.web} onChange={(web) => changeResearch({ web })} />
              </Row>
            )}
            <Row title="Topics" desc="At most this many companies or notes get their own section.">
              <Slider value={research.max_topics} min={1} max={6} step={1} onChange={(max_topics) => changeResearch({ max_topics })} />
            </Row>
            <Row title="Depth" desc={research.style === 'deep'
              ? 'Parts per topic: 1 → 4 parts · 2 → 7 (adds news and controversies) · 3–4 → 9 (adds competition and legacy).'
              : 'Parts per topic: 1 overview · 2 + history · 3 + known for · 4 + today.'}>
              <Slider value={research.depth} min={1} max={4} step={1} onChange={(depth) => changeResearch({ depth })} />
            </Row>
            <Row title="Notes per part" desc="How many note chunks Rion reads for each part.">
              <Slider value={research.k} min={1} max={6} step={1} onChange={(k) => changeResearch({ k })} />
            </Row>
            <Row title="Part length" desc={research.style === 'deep' ? 'Max tokens Rion writes per question (deep parts ask 1–3 questions each, up to 200 tokens).' : 'Max tokens Rion writes per part.'}>
              <Slider value={research.section_len} min={48} max={400} step={8} onChange={(section_len) => changeResearch({ section_len })} />
            </Row>
            <Row title="Creativity" desc="Temperature for research writing. Low sticks closest to your notes.">
              <Slider value={research.temp} min={0} max={1} step={0.05} onChange={(temp) => changeResearch({ temp })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Key findings" desc="Start the report with a short summary.">
              <Toggle on={research.summary} onChange={(summary) => changeResearch({ summary })} />
            </Row>
            <Row title="Save answers for training" desc={traceStats
              ? `Research, file and tool answers are kept on this machine. Only ones you rate 👍 get exported for fine-tuning (${traceStats.up} so far, of ${traceStats.total} saved).`
              : 'Research, file and tool answers are kept on this machine. Only ones you rate 👍 get exported for fine-tuning.'}>
              <Toggle on={research.save_traces} onChange={(save_traces) => changeResearch({ save_traces })} />
            </Row>
            <Row title="Citations" desc="How sources appear in the text.">
              <Seg value={research.citations} onChange={(citations) => changeResearch({ citations })} options={[
                { v: 'numbers', label: 'Numbers [1]' },
                { v: 'names', label: 'Note names' },
              ]} />
            </Row>
          </>
        )
      case 'tools':
        return (
          <>
            <Row title="Let Rion call tools" desc="Calculator, MCP tools and the like, when the model asks for them. Tools you attach yourself always run.">
              <Toggle on={!live.no_tools} onChange={(v) => change({ no_tools: !v })} />
            </Row>
            <Row title="MCP servers" desc={<span className="font-mono text-[11.5px]">{s.mcp_path}</span>}>
              <button onClick={() => { onClose(); onOpenMcp() }}
                className="rounded-xl border border-[var(--line)] px-3 py-1.5 text-[13px] font-medium hover:border-violet-500/40">Manage…</button>
            </Row>
          </>
        )
      case 'data':
        return (
          <>
            <Row title="Export chats" desc={`Download all ${chats.length} chats as JSON.`}>
              <button onClick={exportChats} disabled={!chats.length}
                className="flex items-center gap-1.5 rounded-xl border border-[var(--line)] px-3 py-1.5 text-[13px] font-medium hover:border-violet-500/40 disabled:opacity-40">
                <Download size={13} /> Export
              </button>
            </Row>
            <Row title="Reset Rion's short-term memory" desc="Forgets the current conversation on the model side. Your chats stay.">
              <button onClick={() => api.clear().catch(() => {})}
                className="rounded-xl border border-[var(--line)] px-3 py-1.5 text-[13px] font-medium hover:border-violet-500/40">Reset</button>
            </Row>
            <Row title="Delete all chats" desc="Chats are stored only in this browser. This can't be undone.">
              {confirmWipe ? (
                <span className="flex items-center gap-2">
                  <button onClick={() => { onDeleteAllChats(); setConfirmWipe(false) }} className="rounded-xl bg-rose-500/90 px-3 py-1.5 text-[13px] font-medium text-white">Delete {chats.length}</button>
                  <button onClick={() => setConfirmWipe(false)} className="px-2 text-[13px] text-[var(--muted)]">Cancel</button>
                </span>
              ) : (
                <button onClick={() => setConfirmWipe(true)} disabled={!chats.length}
                  className="flex items-center gap-1.5 rounded-xl border border-[var(--line)] px-3 py-1.5 text-[13px] font-medium text-rose-400 hover:border-rose-500/40 disabled:opacity-40">
                  <Trash2 size={13} /> Delete all
                </button>
              )}
            </Row>
          </>
        )
      case 'about':
        return (
          <div className="space-y-3 text-[13px]">
            <div className="rounded-2xl border border-[var(--line)] p-3.5">
              <div className="flex items-baseline justify-between">
                <span className="font-medium">Rion</span>
                <span className="rounded-full bg-gradient-to-r from-violet-500/15 to-cyan-400/15 px-2 py-0.5 font-mono text-[12px]">v{s.version}</span>
              </div>
              {s.changelog?.slice(0, 2).map((e) => (
                <div key={e.version} className="mt-2.5">
                  <div className="text-[12px] font-medium">v{e.version} · {e.title} <span className="font-normal text-[var(--muted)]">· {e.date}</span></div>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[12px] text-[var(--muted)]">
                    {e.notes.slice(0, 6).map((n, i) => <li key={i}>{n}</li>)}
                  </ul>
                </div>
              ))}
              <div className="mt-2 text-[11px] text-[var(--muted)]">Full history: <span className="font-mono">docs/logs/BUILD_LOG.md</span></div>
            </div>
            <div className="rounded-2xl border border-[var(--line)] p-3.5">
              <div className="mb-1 font-medium">Model</div>
              <div className="break-all text-[var(--muted)]">{status?.ckpt} · {status?.device} · {status?.state}</div>
            </div>
            {sys?.gpus.map((g) => (
              <div key={g.index} className="rounded-2xl border border-[var(--line)] p-3.5">
                <div className="mb-1.5 flex justify-between font-medium"><span>GPU {g.index} · {g.name}</span><span className="text-[var(--muted)]">{g.util}%</span></div>
                <div className="h-1.5 overflow-hidden rounded-full bg-[var(--line)]">
                  <div className="h-full rounded-full bg-gradient-to-r from-violet-500 to-cyan-400" style={{ width: `${(100 * g.mem_used) / g.mem_total}%` }} />
                </div>
                <div className="mt-1 text-[12px] text-[var(--muted)]">{(g.mem_used / 1024).toFixed(1)} / {(g.mem_total / 1024).toFixed(1)} GB</div>
              </div>
            ))}
            {sys?.heal && (
              <div className="rounded-2xl border border-[var(--line)] p-3.5">
                <div className="mb-1 font-medium">4B healing</div>
                <div className="text-[var(--muted)]">step {sys.heal.step.toLocaleString()} / {sys.heal.max_steps.toLocaleString()} · loss {sys.heal.loss.toFixed(3)} · {Math.round(sys.heal.tok_s).toLocaleString()} tok/s</div>
              </div>
            )}
            <div className="text-[12px] text-[var(--muted)]">Settings are saved to <span className="font-mono">{s.settings_path}</span></div>
          </div>
        )
    }
  }

  const savedLabel = { idle: '', saving: 'Saving…', saved: 'Saved · applied', queued: 'Saved · applies when Rion is idle', error: 'Couldn’t save' }[saveState]
  const liveSection = section === 'answers' || section === 'retrieval' || section === 'tools'
  const savingSection = liveSection || section === 'research'

  return (
    <>
      <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}
        className="fixed inset-0 z-40 bg-black/40 backdrop-blur-sm" />
      <div className="pointer-events-none fixed inset-0 z-50 grid place-items-center p-3">
        <motion.div initial={{ opacity: 0, scale: 0.96, y: 10 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.96, y: 10 }}
          transition={{ type: 'spring', stiffness: 420, damping: 34 }}
          className="pointer-events-auto flex h-[min(620px,92vh)] w-[min(820px,100%)] overflow-hidden rounded-3xl border border-[var(--line)] bg-[var(--bg)]/95 shadow-2xl backdrop-blur-2xl max-sm:flex-col">
          <nav className="flex w-52 shrink-0 flex-col gap-0.5 border-r border-[var(--line)] p-3 max-sm:w-full max-sm:flex-row max-sm:overflow-x-auto max-sm:border-b max-sm:border-r-0">
            <div className="mb-2 px-2.5 pt-1 text-[16px] font-semibold tracking-tight max-sm:hidden">Settings</div>
            {SECTIONS.map((x) => (
              <button key={x.id} onClick={() => setSection(x.id)}
                className={`relative flex shrink-0 items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[13.5px] transition-colors ${section === x.id ? 'text-[var(--fg)]' : 'text-[var(--muted)] hover:text-[var(--fg)]'}`}>
                {section === x.id && <motion.span layoutId="set-nav" className="absolute inset-0 rounded-xl bg-[var(--line)]" />}
                <span className="relative">{x.icon}</span><span className="relative">{x.label}</span>
              </button>
            ))}
          </nav>
          <div className="flex min-h-0 min-w-0 flex-1 flex-col">
            <div className="flex items-center gap-3 px-6 pb-2 pt-5">
              <h2 className="flex-1 text-[17px] font-semibold tracking-tight">{SECTIONS.find((x) => x.id === section)?.label}</h2>
              <AnimatePresence mode="wait">
                {savingSection && savedLabel && (
                  <motion.span key={saveState} initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                    className={`text-[12px] ${saveState === 'error' ? 'text-rose-400' : 'text-[var(--muted)]'}`}>{savedLabel}</motion.span>
                )}
              </AnimatePresence>
              {liveSection && (
                <button onClick={resetLive} title="Reset answers, notes and tools settings to defaults"
                  className="rounded-lg px-2 py-1 text-[12px] text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]">Defaults</button>
              )}
              <button onClick={onClose} className="rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--line)] hover:text-[var(--fg)]"><X size={18} /></button>
            </div>
            <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-6">
              <AnimatePresence mode="wait">
                <motion.div key={section} initial={{ opacity: 0, x: 8 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -8 }} transition={{ duration: 0.15 }}>
                  {body()}
                </motion.div>
              </AnimatePresence>
            </div>
          </div>
        </motion.div>
      </div>
    </>
  )
}
