import { AnimatePresence, motion } from 'motion/react'
import { ArrowDown, FilePlus2, FileText, Keyboard, MessageSquare, Moon, PanelLeft, Plug, Plus, Settings, Sun, Telescope, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CommandPalette, type PaletteItem } from './components/CommandPalette'
import { SettingsPanel, type SettingsSection, type ThemePref } from './components/SettingsPanel'
import { DocsView, type DocsTarget } from './components/DocsView'
import { ResearchView } from './components/ResearchView'
import { Composer } from './components/Composer'
import { EmptyState } from './components/EmptyState'
import { Header } from './components/Header'
import { McpPanel } from './components/McpPanel'
import { AssistantMessage, UserMessage } from './components/Message'
import { Sidebar } from './components/Sidebar'
import { api, streamChat, waitReady, type AttachedFile, type AttachedTool, type ChatEvent, type McpServer, type Settings as AppSettings, type Status } from './lib/api'
import { ShortcutsSheet, Toaster, WhatsNew } from './components/Overlays'
import { uid, useChats, type Msg } from './lib/chats'

export type View = 'chat' | 'docs' | 'research'

// Rion couldn't answer: same wording src/usage_log.py treats as a refusal
const STUCK = /\b(i (do not|don't|couldn't|could not) (know|find)|nothing i found answers|the context does not contain)\b/i
const looksStuck = (m: Msg) => !m.error && !m.stopped && !(m.tools?.length) && (!m.text.trim() || STUCK.test(m.text))

export default function App() {
  const { chats, create, update, remove, removeAll } = useChats()
  const [activeId, setActiveId] = useState<string | null>(() => localStorage.getItem('rion.active'))
  const [status, setStatus] = useState<Status | null>(null)
  const [busy, setBusy] = useState(false)
  const [sidebar, setSidebar] = useState(() => window.innerWidth > 900)
  const [narrow, setNarrow] = useState(() => window.innerWidth <= 900)
  const [palette, setPalette] = useState(false)
  const [seed, setSeed] = useState<{ text: string; n: number }>()
  const [atBottom, setAtBottom] = useState(true)
  const [themePref, setThemePref] = useState<ThemePref>(() => (localStorage.getItem('rion.theme') as ThemePref) || 'dark')
  const [sysDark, setSysDark] = useState(() => !matchMedia('(prefers-color-scheme: light)').matches)
  const dark = themePref === 'system' ? sysDark : themePref === 'dark'
  const setDark = (f: (d: boolean) => boolean) => setThemePref(f(dark) ? 'dark' : 'light')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [settingsSection, setSettingsSection] = useState<SettingsSection>('answers')
  const [view, setViewState] = useState<View>(() => (localStorage.getItem('rion.view') as View) || 'chat')
  const [docsTarget, setDocsTarget] = useState<DocsTarget | null>(null)
  const [researchSeed, setResearchSeed] = useState<string | null>(null)
  const [shortcuts, setShortcuts] = useState(false)
  const [about, setAbout] = useState<Pick<AppSettings, 'version' | 'changelog'> | null>(null)
  const [cloudOn, setCloudOn] = useState(false)
  useEffect(() => { api.settings().then((s) => setAbout({ version: s.version, changelog: s.changelog })).catch(() => {}) }, [])
  // re-read when Settings closes, so turning the cloud fallback on shows its button straight away
  useEffect(() => { if (!settingsOpen) api.settings().then((s) => setCloudOn(s.cloud.enabled && s.cloud.ready)).catch(() => {}) }, [settingsOpen])
  const abortRef = useRef<AbortController | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const stickRef = useRef(true)

  const active = chats.find((c) => c.id === activeId) ?? null

  // --- MCP servers (polled; fast while the panel is open or something is connecting) ---
  const [mcp, setMcp] = useState<{ servers: McpServer[]; config_path: string }>({ servers: [], config_path: '' })
  const [mcpOpen, setMcpOpen] = useState(false)
  const pollMcp = useCallback(() => api.mcp().then(setMcp).catch(() => {}), [])
  const mcpBusy = mcp.servers.some((s) => s.status === 'connecting')
  useEffect(() => {
    pollMcp()
    const t = setInterval(pollMcp, mcpOpen || mcpBusy ? 1500 : 10000)
    return () => clearInterval(t)
  }, [pollMcp, mcpOpen, mcpBusy])

  // --- model status polling (fast while loading) ---
  const poll = useCallback(() => api.status().then(setStatus).catch(() => setStatus(null)), [])
  const pollMs = !status || status.state === 'loading' || status.state === 'error' ? 1500 : 5000
  useEffect(() => {
    poll()
    const t = setInterval(poll, pollMs)
    return () => clearInterval(t)
  }, [poll, pollMs])

  useEffect(() => { if (activeId) localStorage.setItem('rion.active', activeId) }, [activeId])

  // --- views: chat, documents, research ---
  const setView = (v: View) => {
    setViewState(v)
    localStorage.setItem('rion.view', v)
    if (narrow) setSidebar(false)
  }
  const openNote = (file: string) => { setDocsTarget({ kind: 'note', file }); setView('docs') }
  const openDoc = (id: string) => { setDocsTarget({ kind: 'doc', id }); setView('docs') }
  const newDoc = (title?: string, content?: string) => { setDocsTarget({ kind: 'new', title, content }); setView('docs') }
  const research = (question: string) => { setResearchSeed(question); setView('research') }
  const openSettings = (section: SettingsSection = 'answers') => { setSettingsSection(section); setSettingsOpen(true) }

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('rion.theme', themePref)
  }, [dark, themePref])
  useEffect(() => {
    const mq = matchMedia('(prefers-color-scheme: light)')
    const on = () => setSysDark(!mq.matches)
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [])

  // --- keep the view pinned to the bottom while streaming, unless the user scrolled up ---
  const onScroll = () => {
    const el = scrollRef.current
    if (!el) return
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 120
    setAtBottom(stickRef.current)
  }
  const jumpToBottom = () => {
    const el = scrollRef.current
    stickRef.current = true
    setAtBottom(true)
    el?.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }

  // --- layout: on narrow screens the sidebar floats over the chat ---
  useEffect(() => {
    const onResize = () => setNarrow(window.innerWidth <= 900)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])
  useEffect(() => {
    const el = scrollRef.current
    if (el && stickRef.current) el.scrollTo({ top: el.scrollHeight, behavior: busy ? 'auto' : 'smooth' })
  }, [active?.messages, busy])

  const selectChat = (id: string | null) => {
    if (narrow) setSidebar(false)
    setViewState('chat')
    localStorage.setItem('rion.view', 'chat')
    if (busy || id === activeId) return
    setActiveId(id)
    stickRef.current = true
    setAtBottom(true)
    // the model's short-term memory belongs to one conversation
    if (status?.state === 'ready') api.clear().catch(() => {})
  }

  const newChat = () => selectChat(null)

  const send = async (text: string, tool?: AttachedTool, file?: AttachedFile, regenerate = false) => {
    let chatId = active?.id
    if (!chatId) {
      const c = create()
      chatId = c.id
      setActiveId(c.id)
    }
    const aid = uid()
    const user: Msg = {
      id: uid(), role: 'user', text,
      attached: tool ? { server: tool.server, tool: tool.tool } : undefined,
      file: file ? { name: file.name, chars: file.text.length } : undefined,
    }
    const bot: Msg = { id: aid, role: 'assistant', text: '', streaming: true, sources: [], notes: [], tools: [] }
    const titleSrc = text || (tool ? `${tool.server} › ${tool.tool}` : file ? file.name : '')
    update(chatId, (c) => ({
      ...c,
      title: c.messages.length ? c.title : titleSrc.length > 44 ? titleSrc.slice(0, 42) + '…' : titleSrc,
      // regenerate: drop the old answer and reuse the user's last message instead of adding a new one
      messages: regenerate ? [...c.messages.slice(0, -1), bot] : [...c.messages, user, bot],
    }))
    const cid = chatId
    const patch = (f: (m: Msg) => Msg) =>
      update(cid, (c) => ({ ...c, messages: c.messages.map((m) => (m.id === aid ? f(m) : m)) }))

    setBusy(true)
    stickRef.current = true
    const ctl = new AbortController()
    abortRef.current = ctl
    try {
      if (status?.state !== 'ready') await waitReady()
      await streamChat(text, (e: ChatEvent) => {
        switch (e.type) {
          case 'token': patch((m) => ({ ...m, text: m.text + e.t })); break
          case 'source': patch((m) => ({ ...m, sources: [...(m.sources ?? []), { file: e.file, score: e.score }] })); break
          case 'websource': patch((m) => ({ ...m, web: [...(m.web ?? []), { url: e.url, title: e.title }] })); break
          case 'reset': patch((m) => ({ ...m, text: '', sources: [], stats: undefined })); break
          case 'fact': patch((m) => ({ ...m, fact: { field: e.field, entities: e.entities } })); break
          case 'note': patch((m) => ({ ...m, notes: [...(m.notes ?? []), e.text] })); break
          case 'stats': patch((m) => ({ ...m, stats: { tokens: e.tokens, tps: e.tps } })); break
          case 'done': patch((m) => ({ ...m, traceId: e.trace_id, memory: e.memory, stats: m.stats ? { ...m.stats, secs: e.secs } : m.stats })); break
          case 'error': patch((m) => ({ ...m, error: e.message })); break
          case 'tool':
            if (e.phase === 'start') {
              patch((m) => ({ ...m, tools: [...(m.tools ?? []), { server: e.server, tool: e.tool, args: e.args, status: 'running', by: e.by }] }))
            } else {
              patch((m) => {
                const tools = [...(m.tools ?? [])]
                const i = tools.findLastIndex((t) => t.status === 'running' && t.server === e.server && t.tool === e.tool)
                if (i >= 0) tools[i] = { ...tools[i], status: e.ok ? 'ok' : 'error', text: e.text, ms: e.ms }
                return { ...m, tools }
              })
            }
            break
        }
      }, ctl.signal, tool, regenerate, file)
    } catch (err) {
      if ((err as Error).name === 'AbortError') patch((m) => ({ ...m, stopped: true }))
      else patch((m) => ({ ...m, error: (err as Error).message }))
    } finally {
      patch((m) => ({ ...m, text: m.text.trimEnd(), streaming: false }))
      abortRef.current = null
      setBusy(false)
      poll()
    }
  }

  const stop = () => abortRef.current?.abort()

  // gem #33: put the question to the cloud model; its answer goes right under Rion's, marked as cloud
  const askCloud = async (index: number) => {
    const c = active
    const prev = c?.messages[index - 1]
    // only a plain question goes out: never Rion's own text, never a file's question without the file
    const q = prev?.role === 'user' && !prev.attached && !prev.file ? prev.text : ''
    if (!c || !q.trim()) return
    const cid = c.id
    const aid = uid()
    const bot: Msg = { id: aid, role: 'assistant', text: '', streaming: true, cloud: { model: 'cloud' } }
    update(cid, (x) => ({ ...x, messages: [...x.messages.slice(0, index + 1), bot, ...x.messages.slice(index + 1)] }))
    const patch = (f: (m: Msg) => Msg) => update(cid, (x) => ({ ...x, messages: x.messages.map((m) => (m.id === aid ? f(m) : m)) }))
    try {
      const r = await api.askCloud(q)
      patch((m) => ({ ...m, text: r.text, streaming: false, cloud: { model: r.model, ms: r.ms } }))
    } catch (e) {
      patch((m) => ({ ...m, streaming: false, error: (e as Error).message }))
    }
  }

  const msgs = active?.messages ?? []
  const lastUser = [...msgs].reverse().find((m) => m.role === 'user')
  const last = msgs[msgs.length - 1]
  // a tool turn can't be replayed (its arguments aren't stored), so only plain questions regenerate
  const canRegen = !busy && last?.role === 'assistant' && !last.cloud && !!lastUser?.text && !lastUser.attached
  const regenerate = () => { if (canRegen && lastUser) send(lastUser.text, undefined, undefined, true) }
  const edit = (text: string) => setSeed({ text, n: Date.now() })

  // --- keyboard shortcuts ---
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey
      if (mod && e.key.toLowerCase() === 'k') { e.preventDefault(); setPalette((p) => !p) }
      else if (mod && e.shiftKey && e.key.toLowerCase() === 'o') { e.preventDefault(); selectChat(null); setSeed({ text: '', n: Date.now() }) }
      else if (mod && e.key === '\\') { e.preventDefault(); setSidebar((s) => !s) }
      else if (mod && e.key === ',') { e.preventDefault(); openSettings() }
      else if (e.altKey && ['1', '2', '3'].includes(e.key)) { e.preventDefault(); setView((['chat', 'docs', 'research'] as View[])[Number(e.key) - 1]) }
      else if (e.key === 'Escape' && shortcuts) setShortcuts(false)
      else if (e.key === 'Escape' && busy && !palette && !mcpOpen && !settingsOpen) stop()
      else if (e.key === '?' && !mod && !(e.target instanceof HTMLElement && e.target.closest('input, textarea, [contenteditable]'))) {
        e.preventDefault(); setShortcuts((s) => !s)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const actions: PaletteItem[] = useMemo(() => [
    { id: 'new', label: 'New chat', hint: 'Ctrl Shift O', icon: <Plus size={15} />, group: 'Actions', run: () => { selectChat(null); setSeed({ text: '', n: Date.now() }) } },
    { id: 'chat', label: 'Go to chat', hint: 'Alt 1', icon: <MessageSquare size={15} />, group: 'Actions', run: () => setView('chat') },
    { id: 'docs', label: 'Open documents', hint: 'Alt 2', icon: <FileText size={15} />, group: 'Actions', run: () => setView('docs') },
    { id: 'research', label: 'Start research', hint: 'Alt 3', icon: <Telescope size={15} />, group: 'Actions', run: () => setView('research') },
    { id: 'newdoc', label: 'New document', icon: <FilePlus2 size={15} />, group: 'Actions', run: () => newDoc() },
    { id: 'keys', label: 'Keyboard shortcuts', hint: '?', icon: <Keyboard size={15} />, group: 'Actions', run: () => setShortcuts(true) },
    { id: 'settings', label: 'Settings', hint: 'Ctrl ,', icon: <Settings size={15} />, group: 'Actions', run: () => openSettings() },
    { id: 'mcp', label: 'Manage MCP servers', icon: <Plug size={15} />, group: 'Actions', run: () => setMcpOpen(true) },
    { id: 'theme', label: dark ? 'Switch to light mode' : 'Switch to dark mode', icon: dark ? <Sun size={15} /> : <Moon size={15} />, group: 'Actions', run: () => setDark((d) => !d) },
    { id: 'side', label: sidebar ? 'Hide sidebar' : 'Show sidebar', hint: 'Ctrl \\', icon: <PanelLeft size={15} />, group: 'Actions', run: () => setSidebar((s) => !s) },
    ...(active ? [{ id: 'del', label: 'Delete this chat', icon: <Trash2 size={15} />, group: 'Actions', run: () => { remove(active.id); setActiveId(null) } }] : []),
  ], [dark, sidebar, active, narrow]) // eslint-disable-line react-hooks/exhaustive-deps

  const state = status?.state ?? 'down'
  const placeholder =
    state === 'loading' ? 'Rion is loading — your message will send when it’s ready…'
      : state === 'error' || state === 'down' ? 'Rion is offline — check that rion_web.py is running'
        : 'Ask Rion anything…'

  return (
    <div className="ambient relative flex h-full overflow-hidden">
      <AnimatePresence initial={false}>
        {sidebar && narrow && (
          <motion.div key="scrim" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            onClick={() => setSidebar(false)} className="fixed inset-0 z-20 bg-black/40 backdrop-blur-[2px]" />
        )}
        {sidebar && (
          <motion.div key="side" initial={{ width: 0, opacity: 0 }} animate={{ width: 272, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }} transition={{ duration: 0.25, ease: 'easeOut' }}
            className={`h-full overflow-hidden ${narrow ? 'fixed inset-y-0 left-0 z-30 shadow-2xl' : 'relative z-10'}`}>
            <Sidebar chats={chats} activeId={active?.id ?? null} onSelect={selectChat} onNew={newChat}
              onDelete={(id) => { remove(id); if (id === activeId) setActiveId(null) }}
              onRename={(id, title) => { if (title.trim()) update(id, (c) => ({ ...c, title: title.trim().slice(0, 80) })) }}
              onPin={(id) => update(id, (c) => ({ ...c, pinned: !c.pinned }))}
              onCollapse={() => setSidebar(false)} dark={dark} onTheme={() => setDark((d) => !d)}
              mcpServers={mcp.servers} onOpenMcp={() => { if (narrow) setSidebar(false); setMcpOpen(true) }}
              onSearch={() => setPalette(true)} onSettings={() => { if (narrow) setSidebar(false); openSettings() }}
              view={view} onView={setView} />
          </motion.div>
        )}
      </AnimatePresence>

      <main className="relative z-10 flex min-w-0 flex-1 flex-col">
        <Header status={status && busy ? { ...status, state: 'busy' } : status} sidebarHidden={!sidebar} onShowSidebar={() => setSidebar(true)} onModelChanged={poll} />

        {status?.state === 'error' && (
          <div className="mx-auto mb-2 w-full max-w-3xl px-4">
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-[13px] text-rose-400">
              <b>The model process stopped.</b> It restarts automatically; if this stays, check the log below.
              <pre className="mt-1.5 max-h-28 overflow-auto whitespace-pre-wrap font-mono text-[11.5px] opacity-80">{status.error}</pre>
            </div>
          </div>
        )}

        {view === 'docs' ? (
          <DocsView target={docsTarget} onTargetHandled={() => setDocsTarget(null)} onResearch={(title) => research(`Tell me about ${title}`)} narrow={narrow} />
        ) : view === 'research' ? (
          <ResearchView seed={researchSeed} onSeedUsed={() => setResearchSeed(null)} onOpenDoc={openDoc} onOpenNote={openNote}
            onOpenSettings={() => openSettings('research')} ready={state === 'ready'} />
        ) : active && active.messages.length > 0 ? (
          <div className="relative min-h-0 flex-1">
            <div ref={scrollRef} onScroll={onScroll} className="h-full overflow-y-auto">
              <div className="mx-auto flex w-full max-w-3xl flex-col gap-7 px-4 pb-10 pt-4">
                {active.messages.map((m, i) => m.role === 'user'
                  ? <UserMessage key={m.id} m={m} onEdit={busy ? undefined : edit} />
                  : <AssistantMessage key={m.id} m={m} onRegenerate={i === active.messages.length - 1 && canRegen ? regenerate : undefined}
                    onAskCloud={cloudOn && !m.streaming && !m.cloud && !active.messages[i + 1]?.cloud && active.messages[i - 1]?.role === 'user' && !active.messages[i - 1]?.attached && !active.messages[i - 1]?.file && looksStuck(m) ? () => askCloud(i) : undefined}
                    onOpenNote={openNote} onSaveDoc={(text) => newDoc(active.messages[i - 1]?.text?.slice(0, 80) || active.title, text)}
                    question={active.messages[i - 1]?.text} chatId={active.id} />)}
              </div>
            </div>
            <AnimatePresence>
              {!atBottom && (
                <motion.button initial={{ opacity: 0, y: 8, scale: 0.9 }} animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: 8, scale: 0.9 }} onClick={jumpToBottom} title="Jump to latest"
                  className="absolute bottom-3 left-1/2 grid size-9 -translate-x-1/2 place-items-center rounded-full border border-[var(--line)] bg-[var(--bg)]/90 text-[var(--muted)] shadow-lg backdrop-blur hover:text-[var(--fg)]">
                  <ArrowDown size={16} />
                </motion.button>
              )}
            </AnimatePresence>
          </div>
        ) : (
          <EmptyState onPick={(t) => send(t)} ready={state === 'ready'} />
        )}

        {view === 'chat' && <Composer onSend={send} onAction={(a, input) => (a === 'research' ? research(input) : newDoc(input || undefined))} onStop={stop} busy={busy} disabled={state === 'down'} placeholder={placeholder}
          servers={mcp.servers} onManageMcp={() => setMcpOpen(true)} seed={seed} />}
      </main>

      <Toaster />
      <ShortcutsSheet open={shortcuts} onClose={() => setShortcuts(false)} />
      <WhatsNew info={about} />

      <CommandPalette open={palette} onClose={() => setPalette(false)} actions={actions}
        chats={chats.map((c) => ({ id: c.id, title: c.title, onOpen: () => selectChat(c.id) }))} />

      <AnimatePresence>
        {settingsOpen && (
          <SettingsPanel initialSection={settingsSection} onClose={() => setSettingsOpen(false)} theme={themePref} onTheme={setThemePref} status={status}
            chats={chats} onDeleteAllChats={() => { removeAll(); setActiveId(null) }}
            onOpenMcp={() => setMcpOpen(true)} onModelChanged={poll} />
        )}
      </AnimatePresence>

      <AnimatePresence>
        {mcpOpen && (
          <McpPanel servers={mcp.servers} configPath={mcp.config_path}
            onChange={(servers) => setMcp((m) => ({ ...m, servers }))} onClose={() => setMcpOpen(false)} />
        )}
      </AnimatePresence>
    </div>
  )
}
