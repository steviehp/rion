// A small form generated from an MCP tool's JSON Schema: strings, numbers, booleans and enums get
// real inputs; anything else (objects, arrays, unions) falls back to a JSON box. "Raw JSON" mode
// is always one click away for tools with odd schemas.
import { Braces } from 'lucide-react'
import { useState } from 'react'
import type { JsonSchema } from '../lib/api'

type Args = Record<string, unknown>

const typeOf = (s: JsonSchema) => (Array.isArray(s.type) ? s.type.find((t) => t !== 'null') : s.type) ?? 'string'

export function defaultsFor(schema: JsonSchema): Args {
  const out: Args = {}
  for (const [k, p] of Object.entries(schema.properties ?? {})) if (p.default !== undefined) out[k] = p.default
  return out
}

/** Returns an error string, or null when the args satisfy `required`. */
export function missingRequired(schema: JsonSchema, args: Args): string | null {
  const miss = (schema.required ?? []).filter((k) => args[k] === undefined || args[k] === '')
  return miss.length ? `Required: ${miss.join(', ')}` : null
}

const inputCls =
  'w-full rounded-xl border border-[var(--line)] bg-[var(--bg)]/60 px-3 py-2 text-[13.5px] outline-none transition-colors focus:border-violet-500/60'

export function SchemaForm({ schema, value, onChange }: { schema: JsonSchema; value: Args; onChange: (v: Args) => void }) {
  const props = Object.entries(schema.properties ?? {})
  const [raw, setRaw] = useState(false)
  const [rawText, setRawText] = useState('')
  const [rawErr, setRawErr] = useState<string | null>(null)
  const [jsonFields, setJsonFields] = useState<Record<string, string>>({})

  const set = (k: string, v: unknown) => {
    const next = { ...value }
    if (v === '' || v === undefined) delete next[k]
    else next[k] = v
    onChange(next)
  }

  const toggleRaw = () => {
    if (!raw) setRawText(JSON.stringify(value, null, 2))
    setRaw((r) => !r)
  }

  if (props.length === 0 && !raw) {
    return <p className="text-[12.5px] text-[var(--muted)]">This tool takes no arguments.</p>
  }

  return (
    <div className="space-y-2.5">
      {raw ? (
        <div>
          <textarea value={rawText} rows={6} spellCheck={false}
            onChange={(e) => {
              setRawText(e.target.value)
              try {
                const v = JSON.parse(e.target.value || '{}')
                if (typeof v !== 'object' || Array.isArray(v) || v === null) throw new Error('must be an object')
                setRawErr(null)
                onChange(v as Args)
              } catch (err) { setRawErr((err as Error).message) }
            }}
            className={`${inputCls} font-mono text-[12.5px]`} />
          {rawErr && <p className="mt-1 text-[12px] text-rose-400">{rawErr}</p>}
        </div>
      ) : (
        props.map(([k, p]) => {
          const t = typeOf(p)
          const req = schema.required?.includes(k)
          const label = (
            <div className="mb-1 flex items-baseline gap-1.5 text-[12.5px]">
              <span className="font-medium text-[var(--fg)]">{p.title ?? k}</span>
              {req && <span className="text-violet-400">*</span>}
              <span className="text-[11px] text-[var(--muted)]">{t}</span>
            </div>
          )
          const help = p.description ? <p className="mt-1 text-[11.5px] leading-snug text-[var(--muted)]">{p.description}</p> : null
          if (p.enum) {
            return (
              <label key={k} className="block">{label}
                <select value={String(value[k] ?? '')} onChange={(e) => set(k, e.target.value)} className={inputCls}>
                  <option value="">—</option>
                  {p.enum.map((o) => <option key={String(o)} value={String(o)}>{String(o)}</option>)}
                </select>{help}
              </label>
            )
          }
          if (t === 'boolean') {
            return (
              <label key={k} className="flex cursor-pointer items-start gap-2.5">
                <input type="checkbox" checked={Boolean(value[k])} onChange={(e) => set(k, e.target.checked)}
                  className="mt-0.5 size-4 accent-violet-500" />
                <div>{label}{help}</div>
              </label>
            )
          }
          if (t === 'number' || t === 'integer') {
            return (
              <label key={k} className="block">{label}
                <input type="number" step={t === 'integer' ? 1 : 'any'} value={value[k] === undefined ? '' : String(value[k])}
                  onChange={(e) => set(k, e.target.value === '' ? undefined : Number(e.target.value))} className={inputCls} />{help}
              </label>
            )
          }
          if (t === 'string') {
            const long = /content|text|body|query|code|prompt/i.test(k)
            return (
              <label key={k} className="block">{label}
                {long ? (
                  <textarea rows={3} value={String(value[k] ?? '')} onChange={(e) => set(k, e.target.value)} className={inputCls} />
                ) : (
                  <input value={String(value[k] ?? '')} onChange={(e) => set(k, e.target.value)} className={inputCls} />
                )}{help}
              </label>
            )
          }
          // object / array / union -> JSON box per field
          const txt = jsonFields[k] ?? (value[k] === undefined ? '' : JSON.stringify(value[k]))
          let bad = false
          try { if (txt) JSON.parse(txt) } catch { bad = true }
          return (
            <label key={k} className="block">{label}
              <textarea rows={2} spellCheck={false} value={txt}
                onChange={(e) => {
                  setJsonFields((f) => ({ ...f, [k]: e.target.value }))
                  try { set(k, e.target.value ? JSON.parse(e.target.value) : undefined) } catch { /* keep typing */ }
                }}
                className={`${inputCls} font-mono text-[12.5px] ${bad ? 'border-rose-500/60' : ''}`} />
              {help}
            </label>
          )
        })
      )}
      <button type="button" onClick={toggleRaw}
        className="inline-flex items-center gap-1 text-[11.5px] text-[var(--muted)] hover:text-[var(--fg)]">
        <Braces size={12} /> {raw ? 'Use the form' : 'Edit as raw JSON'}
      </button>
    </div>
  )
}
