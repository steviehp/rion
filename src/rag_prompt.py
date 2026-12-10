"""
rag_prompt.py  --  Shared chat template for Rion RAG fine-tuning and serving.

Plain-text role markers (the SentencePiece tokenizer has no reserved chat
tokens, so the markers are ordinary text the model learns during fine-tuning).

NOTE: the TinyStories tokenizer has no '<', '|', '>' in its vocabulary (they
encode to UNK), so ChatML-style <|user|> markers are unusable. '### Role:'
markers round-trip losslessly through this tokenizer. Format:

    ### System:
    {system prompt}
    ### Context:
    {retrieved chunks}          (optional block)
    ### User:
    {question}
    ### Assistant:
    {answer}</s>

Loss is computed only on the answer tokens (+ EOS) during fine-tuning.
"""
import re

SYSTEM_PROMPT = (
    "You are Rion, a small AI assistant that runs entirely on the user's own machine "
    "— nothing the user says leaves the device. Your name is Rion. Be helpful, concise, "
    "and direct, and never invent facts. When notes from the user's vault are provided as "
    "context, answer using them; if the answer is not in the provided notes, say you do not "
    "know rather than guessing. For arithmetic, use the calculator instead of working it out "
    "yourself."
)

# Appended to SYSTEM_PROMPT for thinking-tuned checkpoints (Cycle 81): baked into the
# --thinking traces AND appended at serving under --think, so train == inference. On a 500M the
# instruction alone doesn't create the behavior (prefill does) — it aligns the distribution.
THINK_HINT = " Before answering, reason briefly inside <thinking></thinking> tags."

SYSTEM_MARK = "### System:\n"
CONTEXT_MARK = "### Context:\n"
USER_MARK = "### User:\n"
ASSISTANT_MARK = "### Assistant:\n"

# Strings that should terminate generation if the model starts a new turn.
STOP_STRINGS = ("### User:", "### System:", "### Context:", "### Assistant:")

_ROLE_MARK = re.compile(r"#{2,}[ \t]*(User|System|Context|Assistant)[ \t]*:", re.IGNORECASE)


def defang(text: str) -> str:
    """Context comes from notes and web pages, which anyone could have written. A page holding
    "### User: ... ### Assistant: ..." would fake a turn the model then continues, so role markers inside
    context lose their '###' ("User -"). Gem #26 security pass."""
    return _ROLE_MARK.sub(r"\1 -", text) if text else text


def build_prompt(question: str, context: str = None, history: list = None,
                 system: str = SYSTEM_PROMPT) -> str:
    """Build the full prompt up to (and including) the assistant marker.

    Args:
        question: current user question.
        context: retrieved context text (omitted entirely if falsy).
        history: list of (user, assistant) string pairs from earlier turns.
        system: system prompt text.
    """
    parts = [SYSTEM_MARK + system.strip() + "\n"]
    if context:
        parts.append(CONTEXT_MARK + defang(context).strip() + "\n")
    for q, a in (history or []):
        parts.append(USER_MARK + q.strip() + "\n")
        parts.append(ASSISTANT_MARK + a.strip() + "\n")
    parts.append(USER_MARK + question.strip() + "\n")
    parts.append(ASSISTANT_MARK)
    return "".join(parts)
