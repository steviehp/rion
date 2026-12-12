// Markdown for Documents and Research reports. Links to `note:<vault path>` open the note viewer;
// a numbered one ("[2](note:…)") renders as a citation chip.
import { FileText } from 'lucide-react'
import { useEffect, useMemo, useRef } from 'react'
import Markdown, { defaultUrlTransform } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { CodeBlock } from './Message'

const keepNote = (url: string) => (url.startsWith('note:') ? url : defaultUrlTransform(url))

function textOf(n: React.ReactNode): string {
  if (typeof n === 'string' || typeof n === 'number') return String(n)
  if (Array.isArray(n)) return n.map(textOf).join('')
  return ''
}

export function MarkdownView({ text, onOpenNote, className = '' }: {
  text: string; onOpenNote?: (file: string) => void; className?: string
}) {
  // stable component identities: new ones each render would remount every link on every parent render
  const open = useRef(onOpenNote)
  useEffect(() => { open.current = onOpenNote })
  const components = useMemo(() => ({
    pre: CodeBlock,
    a: ({ href = '', children }: { href?: string; children?: React.ReactNode }) => {
      if (href.startsWith('note:')) {
        const file = decodeURIComponent(href.slice(5))
        const label = textOf(children)
        if (/^\d+$/.test(label)) {
          return (
            <button onClick={() => open.current?.(file)} title={file}
              className="mx-0.5 inline-grid h-[18px] min-w-[18px] -translate-y-0.5 place-items-center rounded-md bg-violet-500/15 px-1 align-middle font-mono text-[10.5px] font-semibold text-violet-400 transition-colors hover:bg-violet-500/30">
              {label}
            </button>
          )
        }
        return (
          <button onClick={() => open.current?.(file)} title={file}
            className="inline-flex items-center gap-1 text-violet-400 underline decoration-violet-400/30 underline-offset-2 hover:decoration-violet-400">
            <FileText size={12} className="shrink-0" />{children}
          </button>
        )
      }
      return <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>
    },
  }), [])
  return (
    <div className={`prose-rion ${className}`}>
      <Markdown remarkPlugins={[remarkGfm]} urlTransform={keepNote} components={components}>{text}</Markdown>
    </div>
  )
}
