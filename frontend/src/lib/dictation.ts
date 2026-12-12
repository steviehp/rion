// Records the microphone and returns 16 kHz mono 16-bit PCM (base64) for /api/transcribe.
// The audio never leaves this machine: rion_web.py runs sherpa-onnx (Moonshine tiny) on the CPU.
// Browsers only allow the mic on a secure page: http://127.0.0.1 / localhost or https.
import { api } from './api'
import { toBase64 } from './importers'

export const TARGET_RATE = 16000
export const MAX_SECONDS = 120

const WORKLET = `class Tap extends AudioWorkletProcessor {
  process(inputs) { const ch = inputs[0] && inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true }
}
registerProcessor('rion-tap', Tap)`

/** Box-filter then linearly resample to `to` Hz (good enough for speech; avoids aliasing at 48k -> 16k). */
export function resample(x: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return x
  const ratio = from / to
  const w = Math.max(1, Math.round(ratio))
  let src = x
  if (w > 1) {
    src = new Float32Array(x.length)
    let acc = 0
    for (let i = 0; i < x.length; i++) {
      acc += x[i]
      if (i >= w) acc -= x[i - w]
      src[i] = acc / Math.min(i + 1, w)
    }
  }
  const n = Math.floor(src.length / ratio)
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const p = i * ratio, j = Math.floor(p), f = p - j
    out[i] = src[j] * (1 - f) + (src[j + 1] ?? src[j]) * f
  }
  return out
}

export function toPcm16(x: Float32Array): ArrayBuffer {
  const out = new DataView(new ArrayBuffer(x.length * 2))
  for (let i = 0; i < x.length; i++) {
    const v = Math.max(-1, Math.min(1, x[i]))
    out.setInt16(i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true)
  }
  return out.buffer
}

export interface Recording { stop: () => Promise<string>; cancel: () => void; level: () => number }

/** Starts recording; `stop()` resolves to the transcript. Calls onLimit when MAX_SECONDS is reached. */
export async function startDictation(onLimit: () => void): Promise<Recording> {
  if (!navigator.mediaDevices?.getUserMedia)
    throw new Error('The microphone needs a secure page: open Rion at http://127.0.0.1:8770 or over https.')
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  })
  const ctx = new AudioContext()
  const close = () => {
    stream.getTracks().forEach((t) => t.stop())
    ctx.close().catch(() => {})
  }
  const chunks: Float32Array[] = []
  let n = 0, last = 0, limited = false
  try {
    const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }))
    try { await ctx.audioWorklet.addModule(url) } finally { URL.revokeObjectURL(url) }
    const src = ctx.createMediaStreamSource(stream)
    const tap = new AudioWorkletNode(ctx, 'rion-tap')
    tap.port.onmessage = (e: MessageEvent<Float32Array>) => {
      chunks.push(e.data)
      n += e.data.length
      let peak = 0
      for (const v of e.data) peak = Math.max(peak, Math.abs(v))
      last = peak
      if (!limited && n > MAX_SECONDS * ctx.sampleRate - 4096) { limited = true; onLimit() }
    }
    src.connect(tap)
  } catch (e) { close(); throw e }
  return {
    level: () => last,
    cancel: close,
    stop: async () => {
      const rate = ctx.sampleRate
      close()
      const all = new Float32Array(n)
      let o = 0
      for (const c of chunks) { all.set(c, o); o += c.length }
      const pcm = resample(all, rate, TARGET_RATE).subarray(0, MAX_SECONDS * TARGET_RATE)
      if (pcm.length < TARGET_RATE / 5) return ''
      return api.transcribe(toBase64(toPcm16(pcm).slice(0)), TARGET_RATE)
    },
  }
}
