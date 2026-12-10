// Turn a dropped or picked file into a Markdown document. Text and Markdown go in as they are,
// HTML becomes Markdown and CSV/TSV a table, all in the browser. PDFs go to the server (pypdf).
import { api } from './api'

const MAX_BYTES = 2 * 1024 * 1024
const MAX_PDF = 20 * 1024 * 1024

/** ArrayBuffer -> base64, in chunks (String.fromCharCode on a big array overflows the stack). */
export function toBase64(buf: ArrayBuffer): string {
  const b = new Uint8Array(buf)
  let s = ''
  for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000))
  return btoa(s)
}

export async function fileToMarkdown(f: File): Promise<{ title: string; content: string }> {
  const ext = f.name.split('.').pop()?.toLowerCase() ?? ''
  const title = f.name.replace(/\.[^.]+$/, '').replace(/[-_]+/g, ' ').trim() || 'Imported'
  if (ext === 'pdf') {
    if (f.size > MAX_PDF) throw new Error(`${f.name} is too big to import (max 20 MB)`)
    const r = await api.importPdf(toBase64(await f.arrayBuffer()))
    return { title: r.title || title, content: r.content }
  }
  if (f.size > MAX_BYTES) throw new Error(`${f.name} is too big to import (max 2 MB)`)
  const text = await f.text()
  if (ext === 'html' || ext === 'htm') return { title: htmlTitle(text) || title, content: htmlToMarkdown(text) }
  if (ext === 'csv' || ext === 'tsv') return { title, content: tableToMarkdown(text, ext === 'tsv' ? '\t' : ',') }
  if (['md', 'markdown', 'txt', 'text', 'log', 'json', 'yaml', 'yml'].includes(ext) || f.type.startsWith('text/')) {
    return { title, content: ext === 'json' || ext === 'yaml' || ext === 'yml' ? '```' + ext + '\n' + text + '\n```\n' : text }
  }
  throw new Error(`Rion can’t import .${ext} files yet. Text, Markdown, HTML, CSV and PDF work.`)
}

const htmlTitle = (html: string) => new DOMParser().parseFromString(html, 'text/html').title.trim()

/** Headings, paragraphs, lists, links, emphasis, code, quotes and tables. Scripts, styles and
 *  page chrome (nav, footer, aside) are dropped. */
export function htmlToMarkdown(html: string): string {
  const doc = new DOMParser().parseFromString(html, 'text/html')
  doc.querySelectorAll('script, style, noscript, nav, footer, aside, iframe, svg').forEach((n) => n.remove())
  const root = doc.querySelector('main, article') ?? doc.body

  const inline = (n: Node): string => {
    if (n.nodeType === Node.TEXT_NODE) return (n.textContent ?? '').replace(/\s+/g, ' ')
    if (!(n instanceof HTMLElement)) return ''
    const kids = Array.from(n.childNodes).map(inline).join('')
    switch (n.tagName) {
      case 'STRONG': case 'B': return kids.trim() ? `**${kids.trim()}**` : ''
      case 'EM': case 'I': return kids.trim() ? `*${kids.trim()}*` : ''
      case 'CODE': return `\`${n.textContent ?? ''}\``
      case 'A': { const h = n.getAttribute('href'); return h && /^https?:/.test(h) ? `[${kids.trim()}](${h})` : kids }
      case 'BR': return '\n'
      case 'IMG': return ''
      default: return kids
    }
  }
  const children = (n: Element, depth: number) => Array.from(n.childNodes).map((c) => block(c, depth)).join('')
  const block = (n: Node, depth = 0): string => {
    if (n.nodeType === Node.TEXT_NODE) {
      const s = (n.textContent ?? '').replace(/\s+/g, ' ').trim()
      return s ? s + '\n\n' : ''
    }
    if (!(n instanceof HTMLElement)) return ''
    const t = n.tagName
    if (/^H[1-6]$/.test(t)) return `${'#'.repeat(Number(t[1]))} ${inline(n).trim()}\n\n`
    if (t === 'P') { const s = inline(n).trim(); return s ? s + '\n\n' : '' }
    if (t === 'PRE') return '```\n' + (n.textContent ?? '').replace(/\n$/, '') + '\n```\n\n'
    if (t === 'BLOCKQUOTE') return children(n, depth).trim().split('\n').map((l) => `> ${l}`).join('\n') + '\n\n'
    if (t === 'HR') return '---\n\n'
    if (t === 'UL' || t === 'OL') {
      const items = Array.from(n.children).filter((c) => c.tagName === 'LI')
      return items.map((li, i) => {
        const nested = Array.from(li.children).filter((c) => c.tagName === 'UL' || c.tagName === 'OL')
        nested.forEach((c) => c.remove())
        const own = `${'  '.repeat(depth)}${t === 'OL' ? `${i + 1}.` : '-'} ${inline(li).trim()}\n`
        return own + nested.map((c) => block(c, depth + 1)).join('').replace(/\n\n$/, '\n')
      }).join('') + (depth ? '' : '\n')
    }
    if (t === 'TABLE') {
      const rows = Array.from(n.querySelectorAll('tr')).map((r) => Array.from(r.children).map((c) => inline(c).trim()))
      return rows.length ? rowsToTable(rows) + '\n' : ''
    }
    return children(n, depth)
  }
  return children(root, 0).replace(/\n{3,}/g, '\n\n').trim() + '\n'
}

/** CSV/TSV with quoted fields -> a Markdown table (the first row is the header). */
export function tableToMarkdown(text: string, sep: string): string {
  const rows: string[][] = []
  let row: string[] = [], cell = '', quoted = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++ }
      else if (c === '"') quoted = false
      else cell += c
    } else if (c === '"') quoted = true
    else if (c === sep) { row.push(cell); cell = '' }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++
      row.push(cell); cell = ''
      if (row.some((x) => x.trim())) rows.push(row)
      row = []
    } else cell += c
  }
  row.push(cell)
  if (row.some((x) => x.trim())) rows.push(row)
  return rows.length ? rowsToTable(rows.slice(0, 1000)) : ''
}

function rowsToTable(rows: string[][]): string {
  const w = Math.max(...rows.map((r) => r.length))
  const fmt = (r: string[]) => '| ' + Array.from({ length: w }, (_, i) => (r[i] ?? '').replace(/\|/g, '\\|').replace(/\n/g, ' ').trim()).join(' | ') + ' |'
  return [fmt(rows[0]), '| ' + Array(w).fill('---').join(' | ') + ' |', ...rows.slice(1).map(fmt)].join('\n') + '\n'
}
