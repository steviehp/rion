import { motion } from 'motion/react'

const SUGGESTIONS = [
  'When was Porsche founded?',
  'Who founded the maker of the iPhone?',
  'Which was founded first, Ford or BMW?',
  'Tell me about the Toyota Supra',
]

export function EmptyState({ onPick, ready }: { onPick: (q: string) => void; ready: boolean }) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center px-6 pb-10">
      <motion.div initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
        transition={{ type: 'spring', stiffness: 160, damping: 16 }}
        className="relative mb-7">
        <div className="orb orb-spin size-20 rounded-full" />
        <div className="absolute inset-0 -z-10 rounded-full bg-violet-500/30 blur-2xl" />
      </motion.div>
      <motion.h1 initial={{ y: 10, opacity: 0 }} animate={{ y: 0, opacity: 1 }} transition={{ delay: 0.1 }}
        className="text-center text-3xl font-semibold tracking-tight">
        What do you want to <span className="text-gradient">know</span>?
      </motion.h1>
      <motion.p initial={{ y: 10, opacity: 0 }} animate={{ y: 0, opacity: 1 }} transition={{ delay: 0.18 }}
        className="mt-2 text-center text-[15px] text-[var(--muted)]">
        {ready ? 'Ask about anything in your vault.' : 'Rion is waking up — you can type while it loads.'}
      </motion.p>
      <div className="mt-8 grid w-full max-w-2xl grid-cols-1 gap-2.5 sm:grid-cols-2">
        {SUGGESTIONS.map((s, i) => (
          <motion.button key={s} initial={{ y: 12, opacity: 0 }} animate={{ y: 0, opacity: 1 }}
            transition={{ delay: 0.25 + i * 0.06 }} whileHover={{ y: -2 }} whileTap={{ scale: 0.98 }}
            onClick={() => onPick(s)}
            className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] px-4 py-3.5 text-left text-[14px] text-[var(--muted)] backdrop-blur transition-colors hover:border-violet-500/40 hover:text-[var(--fg)]">
            {s}
          </motion.button>
        ))}
      </div>
    </div>
  )
}
