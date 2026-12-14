// Settings: one place for appearance, model loading, answer style, retrieval, tools and data.
// Live settings (Answers / Notes / Tools) save as you change them and apply to the running model
// without a reload; Model settings restart the model, so they wait for an explicit "Restart".
import { AnimatePresence, motion } from 'motion/react'
import {
  BookOpen, Check, Cpu, Database, Download, Info, Loader2, Monitor, Moon, Palette, Plug, RotateCcw, Sliders,
  Sun, Telescope, Trash2, X,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { api, type CloudSettings, type Lessons, type LiveSettings, type ModelInfo, type ResearchSettings, type Settings, type Status, type SystemInfo } from '../lib/api'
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

// Hover help: what a setting does and, for sliders and switches, what each end does.
type Help = { what: string; low?: string; high?: string; tip?: string }
const HELP: Record<string, Help> = {
  theme: { what: 'Light or dark colours for the whole app.', tip: 'System switches by itself when your computer does.' },
  ckpt: { what: 'Which trained copy of Rion answers you. Each checkpoint is a snapshot from a different training run.', tip: 'Bigger ones (4B) know more but need the PRO 2000 to run at a usable speed.' },
  gpu: { what: 'Which chip runs the model.', low: 'CPU: always available, but slowest.', high: 'PRO 2000: fastest, but locked while it is busy training.', tip: 'The T2000 sits in between: no bf16, so it runs a little slower.' },
  think: { what: 'Rion writes a short thought process before the answer.', low: 'Off: answers straight away.', high: 'On: slower, but can reason through harder questions. Only think-trained checkpoints do this well.' },
  temp: { what: 'How much randomness goes into picking each word.', low: 'Lower: sticks to the likeliest words. Steadier and more accurate, but can sound repetitive.', high: 'Higher: more varied wording, but more likely to make things up.', tip: 'Rion is most accurate around 0.1–0.3.' },
  max_new: { what: 'The longest an answer is allowed to get, in tokens (a token is about ¾ of a word).', low: 'Lower: short answers that come back faster, but may be cut off.', high: 'Higher: room for long answers. Rion still stops when it is done.' },
  top_k: { what: 'At each step Rion only chooses among the k likeliest next tokens.', low: 'Lower: safer, more predictable wording. 1 always takes the single best word.', high: 'Higher: more word choices, so more variety and more risk of odd picks.' },
  rep: { what: 'Makes words Rion already used less likely to be picked again.', low: 'Lower (1.00 = off): no push-back, so it can get stuck saying the same thing.', high: 'Higher: avoids repeats harder, but too high and it dodges words it really needs, like the topic name.' },
  min_p: { what: 'Throws away words that are far less likely than the best choice.', low: '0 = off: every word in the top-k can be picked.', high: 'Higher: keeps only words close to the best one. Cleaner text, less variety.' },
  dry: { what: 'Catches Rion repeating whole phrases and stops the loop.', low: '0 = off.', high: 'Higher: breaks phrase loops sooner and harder. Too high can stop it reusing names and terms it should.' },
  k: { what: 'How many chunks of your notes Rion reads before it answers.', low: 'Lower: reads less, so it is faster and more focused, but may miss the right note.', high: 'Higher: reads more, so it is more likely to find the answer, but it can be distracted by notes that only half match.' },
  min_score: { what: 'How closely a note has to match your question before Rion uses it.', low: 'Lower: lets in loosely related notes. More to go on, more noise.', high: 'Higher: only notes that clearly match. Fewer, surer sources; sometimes none.' },
  facts: { what: 'Simple questions (when a company was founded, its CEO, its HQ…) are answered straight from Rion’s fact table instead of by the model.', low: 'Off: the model answers everything itself.', high: 'On: exact answers for those questions, instantly.' },
  memory: { what: 'Things you asked Rion to remember (Notes → Remembered) can be used in answers.', low: 'Off: answers ignore your memories.', high: 'On: Rion can use them, for example about you or your projects.' },
  r_style: { what: 'What kind of report the Research tab writes.', low: 'Short: a few lines per part, from your notes only. Quick.', high: 'Deep: a long page per topic from your notes, Wikipedia and web searches, with quotes, a timeline and every source. Takes a minute or two.' },
  r_web: { what: 'Deep reports can read each topic’s Wikipedia article and search the web.', low: 'Off: your notes only. Private, but thinner reports.', high: 'On: fuller reports with news and controversies. Sends the topic names to Wikipedia and the search engine.' },
  r_topics: { what: 'The most companies, people or notes that get their own section in one report.', low: 'Lower: fewer topics, faster.', high: 'Higher: covers more of what you asked about, but each extra topic adds about a minute in Deep mode.' },
  r_depth: { what: 'How many parts each topic gets.', low: 'Lower: just the essentials (overview, history…). Faster.', high: 'Higher: adds parts like news, controversies, competition and legacy. Longer and slower.' },
  r_k: { what: 'How many chunks of your notes Rion reads for each part.', low: 'Lower: faster and more focused.', high: 'Higher: more material per part, with more risk of drifting off topic.' },
  r_len: { what: 'The most tokens Rion may write for each question in a part.', low: 'Lower: tight, short paragraphs.', high: 'Higher: room for longer paragraphs. Anything Rion can’t back up from the sources is still cut.' },
  r_temp: { what: 'Randomness for research writing, like Temperature in Answers.', low: 'Lower: sticks closest to the sources. Best for facts.', high: 'Higher: livelier wording, but more lines get thrown out for not matching the sources.' },
  r_summary: { what: 'Starts the report with a short Key findings box.', low: 'Off: goes straight into the parts.', high: 'On: a summary at the top, so you get the gist first.' },
  r_traces: { what: 'Keeps research, file and tool answers on this machine so good ones can train Rion later.', low: 'Off: nothing is kept.', high: 'On: answers are saved locally. Only ones you rate 👍 ever go into training.' },
  r_cite: { what: 'How sources are marked in the report text.', low: 'Numbers: short [1] marks that link to the Sources list.', high: 'Note names: the note’s name in the text. Easier to read off, but longer.' },
  tools: { what: 'Rion can call tools (calculator, MCP servers…) when it decides it needs one.', low: 'Off: Rion only uses tools you attach yourself.', high: 'On: Rion can call them on its own.' },
  mcp: { what: 'MCP servers give Rion extra tools, such as searching files or calling other apps. This is the config file they are listed in.' },
  export: { what: 'Downloads every chat as a JSON file, as a backup or to move them to another browser.' },
  reset: { what: 'Clears what the model is holding of the current conversation, so the next question starts fresh. Your saved chats are not touched.' },
  wipe: { what: 'Deletes every chat in this browser. There is no undo, so export first if you might want them.' },
  cloud: { what: 'When Rion can’t answer, a button under its reply asks a cloud model instead. Nothing goes out unless you click it, and only the question is sent: never your notes or the rest of the chat.', low: 'Off: everything stays on this machine.', high: 'On: the button appears under answers Rion couldn’t give.' },
  usage: { what: 'Notes how each chat turn went (where the answer came from, how long it took) so Lessons can spot gaps. Stored on this machine only, in data/usage/.', low: 'Off: nothing is noted and Lessons stays empty.', high: 'On: Lessons learns from your chats.' },
}

function HelpBubble({ help, anchor }: { help: Help; anchor: DOMRect }) {
  const w = 320
  const left = Math.max(12, Math.min(anchor.left, window.innerWidth - w - 12))
  const below = anchor.bottom + 8 + 180 < window.innerHeight
  return createPortal(
    <motion.div role="tooltip" initial={{ opacity: 0, y: below ? -4 : 4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
      transition={{ duration: 0.18, ease: 'easeOut' }}
      style={{ position: 'fixed', left, width: w, ...(below ? { top: anchor.bottom + 6 } : { bottom: window.innerHeight - anchor.top + 6 }) }}
      className="pointer-events-none z-[100] rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3.5 py-3 text-[12.5px] leading-snug text-[var(--fg)] shadow-xl shadow-black/25">
      <div>{help.what}</div>
      {(help.low || help.high) && (
        <div className="mt-2 space-y-1.5 border-t border-[var(--line)] pt-2">
          {help.low && <div className="flex gap-2"><span className="shrink-0 text-[10px] leading-[17px] text-violet-400">◀</span><span className="text-[var(--muted)]">{help.low}</span></div>}
          {help.high && <div className="flex gap-2"><span className="shrink-0 text-[10px] leading-[17px] text-cyan-400">▶</span><span className="text-[var(--muted)]">{help.high}</span></div>}
        </div>
      )}
      {help.tip && <div className="mt-2 text-[11.5px] italic text-[var(--muted)]">{help.tip}</div>}
    </motion.div>,
    document.body,
  )
}

function Row({ title, desc, help, children }: { title: string; desc?: React.ReactNode; help?: Help; children: React.ReactNode }) {
  const [anchor, setAnchor] = useState<DOMRect | null>(null)
  const ref = useRef<HTMLDivElement>(null)
  const wait = useRef<number | undefined>(undefined)
  const show = () => {
    if (!help) return
    window.clearTimeout(wait.current)
    wait.current = window.setTimeout(() => { if (ref.current) setAnchor(ref.current.getBoundingClientRect()) }, 400)
  }
  const hide = () => { window.clearTimeout(wait.current); setAnchor(null) }
  useEffect(() => () => window.clearTimeout(wait.current), [])
  return (
    <div ref={ref} onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide} onWheel={hide}
      className="flex items-center gap-4 border-b border-[var(--line)] py-3.5 last:border-0 max-sm:flex-col max-sm:items-start max-sm:gap-2">
      <div className="min-w-0 flex-1">
        <div className="text-[14px] font-medium">{title}</div>
        {desc && <div className="mt-0.5 text-[12.5px] leading-snug text-[var(--muted)]">{desc}</div>}
      </div>
      <div className="shrink-0">{children}</div>
      <AnimatePresence>{help && anchor && <HelpBubble help={help} anchor={anchor} />}</AnimatePresence>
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
  const [cloud, setCloud] = useState<CloudSettings | null>(null)
  const [lessons, setLessons] = useState<Lessons | null>(null)
  useEffect(() => { if (section === 'data') api.lessons().then(setLessons).catch(() => {}) }, [section])
  const timer = useRef<number | undefined>(undefined)
  const dirty = useRef<Partial<LiveSettings>>({})

  useEffect(() => {
    api.settings().then((r) => { setS(r); setLive(r.live); setResearch(r.research); setCloud(r.cloud); setDraft({ ckpt: r.ckpt, gpu: r.gpu, think: r.think }) })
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

  // cloud fallback: saved right away (toggle) or when a text field loses focus
  const changeCloud = async (patch: Partial<Pick<CloudSettings, 'enabled' | 'url' | 'model'>>) => {
    setErr(null)
    try {
      await api.saveCloud(patch)
      const r = await api.settings()
      setCloud(r.cloud)
      setSaveState('saved')
    } catch (e) { setErr((e as Error).message); setSaveState('error') }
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
          <Row title="Theme" help={HELP.theme} desc="System follows your computer's light/dark setting.">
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
            <Row title="Checkpoint" help={HELP.ckpt} desc="Which trained Rion answers you.">
              <select value={draft.ckpt} onChange={(e) => setDraft({ ...draft, ckpt: e.target.value })}
                className="w-56 rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-[13px] outline-none focus:border-violet-500/60">
                {models.map((m) => <option key={m.id} value={m.id}>{m.name} · {m.size.toUpperCase()}</option>)}
                {!models.some((m) => m.id === draft.ckpt) && <option value={draft.ckpt}>{draft.ckpt}</option>}
              </select>
            </Row>
            <Row title="Run on" help={HELP.gpu} desc={s.heal_active ? 'The PRO 2000 is busy healing the 4B, so it’s locked until that finishes.' : 'The T2000 has no bf16, so it’s slower than the PRO 2000.'}>
              <Seg value={draft.gpu} onChange={(gpu) => setDraft({ ...draft, gpu })} options={[
                { v: '', label: 'CPU' },
                { v: '0', label: 'T2000' },
                { v: '1', label: 'PRO 2000', disabled: s.heal_active, title: s.heal_active ? 'Busy training (rion-heal-c92)' : undefined },
              ]} />
            </Row>
            <Row title="Think before answering" help={HELP.think} desc="Shows a thought process first. Only think-trained checkpoints do this well.">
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
            <Row title="Temperature" help={HELP.temp} desc="Higher = more varied wording. Rion is most accurate low.">
              <Slider value={live.temp} min={0} max={1.5} step={0.05} onChange={(temp) => change({ temp })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Max answer length" help={HELP.max_new} desc="In tokens (about ¾ of a word each).">
              <Slider value={live.max_new} min={32} max={1024} step={16} onChange={(max_new) => change({ max_new })} />
            </Row>
            <Row title="Top-k" help={HELP.top_k} desc="Only pick from the k likeliest next tokens.">
              <Slider value={live.top_k} min={1} max={200} step={1} onChange={(top_k) => change({ top_k })} />
            </Row>
            <Row title="Repetition penalty" help={HELP.rep} desc="Discourages repeating the same words.">
              <Slider value={live.repetition_penalty} min={1} max={1.6} step={0.01} onChange={(repetition_penalty) => change({ repetition_penalty })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Min-p" help={HELP.min_p} desc="Drops tokens far less likely than the best one. 0 = off.">
              <Slider value={live.min_p} min={0} max={0.3} step={0.01} onChange={(min_p) => change({ min_p })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Loop breaker (DRY)" help={HELP.dry} desc="Stops the model repeating whole phrases. 0 = off.">
              <Slider value={live.dry} min={0} max={2} step={0.05} onChange={(dry) => change({ dry })} fmt={(v) => v.toFixed(2)} />
            </Row>
            {cloud && (
              <>
                <Row title="Ask the cloud when stuck" help={HELP.cloud}
                  desc={cloud.enabled ? (cloud.ready ? `Ready: ${cloud.model}. Only the question is sent.` : `Not ready: ${cloud.why}.`)
                    : 'Off. Any OpenAI-compatible service, or Ollama on another of your machines.'}>
                  <Toggle on={cloud.enabled} onChange={(enabled) => changeCloud({ enabled })} />
                </Row>
                {cloud.enabled && (
                  <div className="space-y-2 pb-3">
                    {([['url', 'URL', 'https://openrouter.ai/api/v1'], ['model', 'Model', 'provider/model-name']] as const).map(([k, label, ph]) => (
                      <label key={k} className="flex items-center gap-3 text-[13px]">
                        <span className="w-14 shrink-0 text-[var(--muted)]">{label}</span>
                        <input defaultValue={cloud[k]} placeholder={ph} spellCheck={false}
                          onBlur={(e) => { if (e.target.value.trim() !== cloud[k]) changeCloud({ [k]: e.target.value.trim() }) }}
                          className="min-w-0 flex-1 rounded-xl border border-[var(--line)] bg-transparent px-3 py-1.5 font-mono text-[12.5px] outline-none focus:border-violet-500/50" />
                      </label>
                    ))}
                    <div className="text-[11.5px] text-[var(--muted)]">
                      API key: {cloud.has_key ? 'found' : 'none yet'}. It is read from <span className="font-mono">{cloud.key_path}</span> (one line); it never goes through this page.
                    </div>
                  </div>
                )}
              </>
            )}
          </>
        )
      case 'retrieval':
        return (
          <>
            <Row title="Notes per answer" help={HELP.k} desc="How many vault chunks Rion reads before answering.">
              <Slider value={live.k} min={1} max={10} step={1} onChange={(k) => change({ k })} />
            </Row>
            <Row title="Minimum relevance" help={HELP.min_score} desc="Ignore notes that match less than this. Higher = fewer, surer sources.">
              <Slider value={live.min_score} min={0} max={0.8} step={0.01} onChange={(min_score) => change({ min_score })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Fact lookup" help={HELP.facts} desc="Answer simple questions (founded, CEO, HQ…) straight from the fact table.">
              <Toggle on={!live.no_facts} onChange={(v) => change({ no_facts: !v })} />
            </Row>
            <Row title="Use my memories" help={HELP.memory} desc="Let answers draw on what you asked Rion to remember (Notes → Remembered).">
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
            <Row title="Report style" help={HELP.r_style} desc="Deep: a long page per topic, from your notes, the topic’s Wikipedia article and web searches, with quotes, a timeline and every source. Short: a few lines from your notes.">
              <Seg value={research.style} onChange={(style) => changeResearch({ style })} options={[
                { v: 'deep', label: 'Deep' },
                { v: 'short', label: 'Short' },
              ]} />
            </Row>
            {research.style === 'deep' && (
              <Row title="Use the web" help={HELP.r_web} desc="Read each topic’s Wikipedia article and search the web for news and controversies. Off: your notes only.">
                <Toggle on={research.web} onChange={(web) => changeResearch({ web })} />
              </Row>
            )}
            <Row title="Topics" help={HELP.r_topics} desc="At most this many companies or notes get their own section.">
              <Slider value={research.max_topics} min={1} max={6} step={1} onChange={(max_topics) => changeResearch({ max_topics })} />
            </Row>
            <Row title="Depth" help={HELP.r_depth} desc={research.style === 'deep'
              ? 'Parts per topic: 1 → 4 parts · 2 → 7 (adds news and controversies) · 3–4 → 9 (adds competition and legacy).'
              : 'Parts per topic: 1 overview · 2 + history · 3 + known for · 4 + today.'}>
              <Slider value={research.depth} min={1} max={4} step={1} onChange={(depth) => changeResearch({ depth })} />
            </Row>
            <Row title="Notes per part" help={HELP.r_k} desc="How many note chunks Rion reads for each part.">
              <Slider value={research.k} min={1} max={6} step={1} onChange={(k) => changeResearch({ k })} />
            </Row>
            <Row title="Part length" help={HELP.r_len} desc={research.style === 'deep' ? 'Max tokens Rion writes per question (deep parts ask 1–3 questions each, up to 200 tokens).' : 'Max tokens Rion writes per part.'}>
              <Slider value={research.section_len} min={48} max={400} step={8} onChange={(section_len) => changeResearch({ section_len })} />
            </Row>
            <Row title="Creativity" help={HELP.r_temp} desc="Temperature for research writing. Low sticks closest to your notes.">
              <Slider value={research.temp} min={0} max={1} step={0.05} onChange={(temp) => changeResearch({ temp })} fmt={(v) => v.toFixed(2)} />
            </Row>
            <Row title="Key findings" help={HELP.r_summary} desc="Start the report with a short summary.">
              <Toggle on={research.summary} onChange={(summary) => changeResearch({ summary })} />
            </Row>
            <Row title="Save answers for training" help={HELP.r_traces} desc={traceStats
              ? `Research, file and tool answers are kept on this machine. Only ones you rate 👍 get exported for fine-tuning (${traceStats.up} so far, of ${traceStats.total} saved).`
              : 'Research, file and tool answers are kept on this machine. Only ones you rate 👍 get exported for fine-tuning.'}>
              <Toggle on={research.save_traces} onChange={(save_traces) => changeResearch({ save_traces })} />
            </Row>
            <Row title="Citations" help={HELP.r_cite} desc="How sources appear in the text.">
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
            <Row title="Let Rion call tools" help={HELP.tools} desc="Calculator, MCP tools and the like, when the model asks for them. Tools you attach yourself always run.">
              <Toggle on={!live.no_tools} onChange={(v) => change({ no_tools: !v })} />
            </Row>
            <Row title="MCP servers" help={HELP.mcp} desc={<span className="font-mono text-[11.5px]">{s.mcp_path}</span>}>
              <button onClick={() => { onClose(); onOpenMcp() }}
                className="rounded-xl border border-[var(--line)] px-3 py-1.5 text-[13px] font-medium hover:border-violet-500/40">Manage…</button>
            </Row>
          </>
        )
      case 'data':
        return (
          <>
            <Row title="Export chats" help={HELP.export} desc={`Download all ${chats.length} chats as JSON.`}>
              <button onClick={exportChats} disabled={!chats.length}
                className="flex items-center gap-1.5 rounded-xl border border-[var(--line)] px-3 py-1.5 text-[13px] font-medium hover:border-violet-500/40 disabled:opacity-40">
                <Download size={13} /> Export
              </button>
            </Row>
            {research && (
              <Row title="Keep a usage log" help={HELP.usage} desc="Where each answer came from and how long it took, kept on this machine so Lessons can learn from it.">
                <Toggle on={research.usage_log} onChange={(usage_log) => changeResearch({ usage_log })} />
              </Row>
            )}
            {lessons && (
              <div className="my-3 rounded-2xl border border-[var(--line)] p-3.5 text-[13px]">
                <div className="mb-1.5 flex items-baseline justify-between">
                  <span className="font-medium">Lessons from past chats</span>
                  <span className="text-[11.5px] text-[var(--muted)]">{lessons.turns} turns · last {lessons.days} days</span>
                </div>
                {lessons.tips.length ? (
                  <ul className="list-disc space-y-1 pl-4 text-[12.5px] text-[var(--muted)]">
                    {lessons.tips.map((t, i) => <li key={i}>{t}</li>)}
                  </ul>
                ) : <div className="text-[12.5px] text-[var(--muted)]">Nothing to suggest yet.</div>}
                {lessons.gaps.length > 0 && (
                  <div className="mt-2 text-[12px] text-[var(--muted)]">
                    Topics your notes keep missing: {lessons.gaps.map((g) => `${g.topic} (${g.count})`).join(', ')}
                  </div>
                )}
                {lessons.prompt && lessons.prompt.turns > 0 && (
                  <div className="mt-2 text-[12px] text-[var(--muted)]">
                    Prompts: typically {lessons.prompt.median_tokens} tokens, read in {lessons.prompt.median_prefill_ms} ms
                    {' '}· fullest context {Math.round((lessons.prompt.max_fill ?? 0) * 100)}%
                    {' '}· {lessons.prompt.trimmed} of {lessons.prompt.turns} answers dropped older turns to fit
                  </div>
                )}
              </div>
            )}
            <Row title="Reset Rion's short-term memory" help={HELP.reset} desc="Forgets the current conversation on the model side. Your chats stay.">
              <button onClick={() => api.clear().catch(() => {})}
                className="rounded-xl border border-[var(--line)] px-3 py-1.5 text-[13px] font-medium hover:border-violet-500/40">Reset</button>
            </Row>
            <Row title="Delete all chats" help={HELP.wipe} desc="Chats are stored only in this browser. This can't be undone.">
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
