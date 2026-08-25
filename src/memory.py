"""
memory.py -- Hot/Warm conversation memory for the tiny core (the CEO/memory tier).

Replaces the crude `history = []` topic-shift clear with **compress-not-clear**:

  Hot  = recent verbatim (q, a) turns (what the model reads in full).
  Warm = a compact list of previously-discussed topics, kept as ONE line.

On a topic shift we DEMOTE the old topic into Warm instead of deleting it: the model keeps the
*recall* ("earlier we discussed Ford") without the *detail* (Ford's specs) that contaminates the new
answer. This is the tiny-model-appropriate version of "switch gears but remember" -- reliability comes
from feeding the model clean, compressed context, not from a 475M self-managing its own memory.

Self-contained and unit-testable (no torch). Wire into run_rag:
    mem = ConversationMemory()
    ... on topic shift:  mem.demote(old_topic_names)
    ... build prompt:    warm = mem.warm_note();  history = mem.hot
    ... after a turn:    mem.add_turn(question, answer, route)
    ... on /clear:       mem.clear()
"""


class ConversationMemory:
    def __init__(self, hot_max=6):
        self.hot = []          # list of (question, answer) verbatim turns
        self.warm = []         # list of topic strings (order-preserving, deduped)
        self.hot_max = hot_max

    def add_turn(self, question, answer, route="rag"):
        """Append a factual turn to Hot. Skips greetings/chat and empties (filler-turn pruning that
        stops the greeting-echo loop). Overflow past hot_max drops the oldest turn."""
        if route == "smalltalk" or not (answer or "").strip():
            return
        self.hot.append((question, answer))
        while len(self.hot) > self.hot_max:
            self.hot.pop(0)

    def demote(self, topics):
        """Topic shift: move the outgoing topic(s) to Warm (compressed) and clear Hot."""
        for t in topics:
            t = (t or "").strip()
            if t and t not in self.warm:
                self.warm.append(t)
        self.hot = []

    def warm_note(self):
        """One-line Warm summary to prepend to the prompt context, or None."""
        if not self.warm:
            return None
        return "Earlier in this conversation the user asked about: " + ", ".join(self.warm) + "."

    def clear(self):
        self.hot = []
        self.warm = []
