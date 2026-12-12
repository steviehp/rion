// One toast at a time, shown by <Toaster/> (components/Overlays.tsx); callable from anywhere.
export type Toast = { text: string; busy?: boolean; n: number }

let push: ((t: Toast | null) => void) | null = null
let counter = 0

/** Show a short message at the bottom of the screen. `busy` keeps it up (with a spinner) until replaced. */
export const toast = (text: string, opts: { busy?: boolean } = {}) => push?.({ text, busy: opts.busy, n: ++counter })

/** Used by <Toaster/> to receive toasts; pass null to unregister. */
export const setToastSink = (f: ((t: Toast | null) => void) | null) => { push = f }
