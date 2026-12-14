// Conversations live in localStorage (key `rion.chats`). The model's own short-term memory lives in
// the run_rag process; it's reset when you switch chats (see App.tsx).
import { useCallback, useEffect, useState } from 'react'

export interface Source { file: string; score: number }

export interface ToolCall {
  server: string
  tool: string
  args: Record<string, unknown>
  status: 'running' | 'ok' | 'error'
  text?: string
  ms?: number
  by: 'user' | 'model'
}

export interface Msg {
  id: string
  role: 'user' | 'assistant'
  text: string
  tools?: ToolCall[]
  attached?: { server: string; tool: string }
  file?: { name: string; chars: number }
  sources?: Source[]
  web?: { url: string; title: string }[]
  fact?: { field: string; entities: string }
  notes?: string[]
  stats?: { tokens: number; tps: number; secs?: number }
  traceId?: string        // saved as a rateable training example (file/tool answers)
  memory?: string         // this reply saved a memory card (rion_memory/Remembered/...)
  cloud?: { model: string; ms?: number }   // answered by the cloud model you set up (gem #33)
  error?: string
  streaming?: boolean
  stopped?: boolean
}

export interface Chat { id: string; title: string; created: string; messages: Msg[]; pinned?: boolean }

const KEY = 'rion.chats'
export const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36)

function load(): Chat[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? '[]') as Chat[]
    // never restore a half-streamed message as still streaming
    return v.map((c) => ({ ...c, messages: c.messages.map((m) => ({ ...m, streaming: false })) }))
  } catch {
    return []
  }
}

export function useChats() {
  const [chats, setChats] = useState<Chat[]>(load)

  useEffect(() => {
    const t = setTimeout(() => localStorage.setItem(KEY, JSON.stringify(chats)), 250)
    return () => clearTimeout(t)
  }, [chats])

  const create = useCallback((): Chat => {
    const c: Chat = { id: uid(), title: 'New chat', created: new Date().toISOString(), messages: [] }
    setChats((cs) => [c, ...cs])
    return c
  }, [])

  const update = useCallback((id: string, fn: (c: Chat) => Chat) => {
    setChats((cs) => cs.map((c) => (c.id === id ? fn(c) : c)))
  }, [])

  const remove = useCallback((id: string) => setChats((cs) => cs.filter((c) => c.id !== id)), [])

  const removeAll = useCallback(() => setChats([]), [])
  return { chats, create, update, remove, removeAll }
}
