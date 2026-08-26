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


# ---------------------------------------------------------------------------
# Reference resolution guard (Cycle 82)
# ---------------------------------------------------------------------------

import re as _re

# Words that actually point BACK at something already said. A question is a
# follow-up because it is anaphoric or elliptical -- not merely because the
# entity matcher failed to recognise anything in it.
_ANAPHOR_RE = _re.compile(
    r"\b(it|its|it's|they|them|their|theirs|he|him|his|she|her|hers|"
    r"that|this|those|these|the same|the latter|the former|there)\b", _re.I)

# Bare elliptical shifts: "what about ...?", "how about ...?", "and ...?"
_ELLIPSIS_RE = _re.compile(r"^\s*(what|how)\s+about\b|^\s*and\s+(you|that|those|they)\b", _re.I)


def is_followup(question: str) -> bool:
    """Does this question actually refer back to the conversation?

    Cycle 82: run_rag used to prepend the Hot topic to the retrieval query
    whenever the entity matcher found NO entity in the question. That conflates
    two very different cases:

        "When was it founded?"                -> genuine follow-up  (resolve)
        "Who founded the maker of the iPhone?" -> self-contained, but the
                                                  matcher does not know
                                                  "iPhone"          (DO NOT resolve)

    Treating the second as a follow-up prepended the previous topic to
    retrieval, so a conversation about Ferrari answered the iPhone question
    with "Ferrari was founded by Enzo Ferrari." Same failure for "What is
    Rion?" and "Tell me about the Breathe Cycle." -- both self-contained, both
    hijacked. Requiring an explicit anaphor or elliptical form fixes it without
    weakening the Cycle-78 win, which was always about genuine pronoun turns.
    """
    q = (question or "").strip()
    if not q:
        return False
    return bool(_ANAPHOR_RE.search(q) or _ELLIPSIS_RE.search(q))
