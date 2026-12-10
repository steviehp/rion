// Small buttons shared by chat answers, research reports and documents: read aloud, and
// thumbs up/down (a rated answer becomes a training example; see src/traces.py).
import { Bookmark, Square, ThumbsDown, ThumbsUp, Volume2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { toast } from '../lib/toast'

// ---- read aloud (the browser's own offline voices; no download) ------------------------------
const plain = (md: string) => md
  .replace(/```[\s\S]*?```/g, ' ')                 // code blocks aren't worth hearing
  .replace(/\[(\d+)\]\(note:[^)]*\)/g, '')         // citation chips
  .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')         // links -> their text
  .replace(/[#>*_`|~-]+/g, ' ')
  .replace(/\s+/g, ' ')
  .trim()

let speakingId: string | null = null
const listeners = new Set<() => void>()
const notify = () => listeners.forEach((f) => f())

function useVoices() {
  const [ok, setOk] = useState(() => typeof speechSynthesis !== 'undefined' && speechSynthesis.getVoices().length > 0)
  useEffect(() => {
    if (typeof speechSynthesis === 'undefined') return
    const on = () => setOk(speechSynthesis.getVoices().length > 0)
    speechSynthesis.addEventListener('voiceschanged', on)
    return () => speechSynthesis.removeEventListener('voiceschanged', on)
  }, [])
  return ok
}

/** Speaker button; hidden when the system has no voices (common on Linux without speech-dispatcher). */
export function SpeakButton({ id, text, label = true, className = '' }: { id: string; text: string; label?: boolean; className?: string }) {
  const voices = useVoices()
  const [, rerender] = useState(0)
  useEffect(() => {
    const f = () => rerender((n) => n + 1)
    listeners.add(f)
    return () => { listeners.delete(f) }
  }, [])
  if (!voices || !text.trim()) return null
  const on = speakingId === id
  const toggle = () => {
    speechSynthesis.cancel()
    if (on) { speakingId = null; notify(); return }
    const u = new SpeechSynthesisUtterance(plain(text))
    u.onend = u.onerror = () => { if (speakingId === id) { speakingId = null; notify() } }
    speakingId = id
    notify()
    speechSynthesis.speak(u)
  }
  return (
    <button onClick={toggle} title={on ? 'Stop reading' : 'Read aloud'} className={`inline-flex items-center gap-1 hover:text-[var(--fg)] ${className}`}>
      {on ? <Square size={12} fill="currentColor" /> : <Volume2 size={13} />}{label && (on ? ' Stop' : ' Listen')}
    </button>
  )
}

// ---- rating ------------------------------------------------------------------------------------
/** Thumbs up/down for a saved trace. The choice is remembered in this browser per trace id;
 *  the server's data/traces log is the real record. */
export function RateButtons({ traceId }: { traceId: string }) {
  const key = `rion.rating.${traceId}`
  const [v, setV] = useState(() => Number(localStorage.getItem(key) ?? 0))
  const set = async (n: number) => {
    const next = v === n ? 0 : n
    setV(next)
    localStorage.setItem(key, String(next))
    try {
      await api.rate(traceId, next)
      if (next > 0) toast('Thanks. Saved as a training example for Rion.')
    } catch { toast('Couldn’t save the rating') }
  }
  const cls = (on: boolean) => `rounded-md p-1 transition-colors ${on ? 'text-violet-400' : 'hover:text-[var(--fg)]'}`
  return (
    <span className="inline-flex items-center" title="Rate this answer (thumbs-up ones are used to train Rion)">
      <button onClick={() => set(1)} className={cls(v > 0)} aria-label="Good answer"><ThumbsUp size={13} fill={v > 0 ? 'currentColor' : 'none'} /></button>
      <button onClick={() => set(-1)} className={cls(v < 0)} aria-label="Bad answer"><ThumbsDown size={13} fill={v < 0 ? 'currentColor' : 'none'} /></button>
    </span>
  )
}

/** Save this answer as a memory card (rion_memory/Remembered/): Rion finds it later like any note.
 *  Remembered per message in this browser so the button shows its state; Notes -> Remembered has the cards. */
export function RememberButton({ id, question, answer, chatId }: { id: string; question: string; answer: string; chatId?: string }) {
  const key = `rion.remembered.${id}`
  const [done, setDone] = useState(() => localStorage.getItem(key) === '1')
  const save = async () => {
    try {
      const r = await api.remember(answer, question, chatId)
      setDone(true)
      localStorage.setItem(key, '1')
      toast(r.action === 'same' ? 'Already remembered' : 'Remembered. Rion will use it in later answers.')
    } catch (e) { toast((e as Error).message) }
  }
  return (
    <button onClick={save} disabled={done} title={done ? 'Saved in Notes → Remembered' : 'Remember this answer for later chats'}
      className={`inline-flex items-center gap-1 ${done ? 'text-violet-400' : 'hover:text-[var(--fg)]'}`}>
      <Bookmark size={13} fill={done ? 'currentColor' : 'none'} /> {done ? 'Remembered' : 'Remember'}
    </button>
  )
}
