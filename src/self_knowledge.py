"""Rion knowing about itself ("what are you?", "can you search the web?", "what version are you?").

Questions about Rion skip the vault-then-web gate: the web knows nothing about this Rion, and "what are
you?" names nothing the gate could look for. They are answered from a short "About Rion" block built
at answer time from live facts (the VERSION file, the loaded checkpoint and its size, whether
dictation and web search are switched on), so the version is never stale and nothing needs re-indexing.
The block is note-shaped (a heading, then short plain sentences), the shape the 500M was trained to
answer from. rion_memory/00-Core/About-Rion.md holds the same stable facts for the Obsidian vault.

Training the facts in (the 4B fine-tune) is the other half: `qa_pairs()` gives question/answer pairs
for that.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Second-person questions about Rion itself. Kept narrow on purpose: "can you tell me about Lego" is a
# request about Lego, not about Rion, so "can you <verb>" only counts for capability verbs with nothing
# after them but an optional object ("can you search the web?" yes; "can you search the web for lego" no).
_ABOUT_ME = re.compile(
    r"^(?:"
    r"(?:who|what) (?:exactly )?(?:are|r) (?:you|u)"
    r"(?: (?:exactly|really|anyway|called|made of|trained on|running on|built (?:on|with)|based on))?"
    r"|what(?:'s| is) your (?:name|version|model|purpose|job|deal)\b.*"
    r"|what (?:version|model|size|kind of (?:ai|model|assistant|thing)) (?:are|r) (?:you|u)\b.*"
    r"|which (?:version|model) (?:are|r) (?:you|u)\b.*"
    r"|how (?:big|large|smart|old) (?:are|r) (?:you|u)\b.*"
    r"|how many (?:parameters|params|weights) do you have\b.*"
    r"|(?:who|what) (?:made|built|created|trained|designed|programmed) (?:you|u)\b.*"
    r"|(?:tell me|talk) about (?:yourself|urself|you)\b.*"
    r"|describe yourself\b.*|introduce yourself\b.*"
    # no ".*" after these: "what do you know about Ferrari" and "how do you work out interest" are not about Rion
    r"|where do you (?:run|live|come from)\b.*|how do you work(?: exactly)?"
    r"|what do you (?:know|do)(?: exactly| for me| about (?:yourself|you))?"
    r"|what can(?:'t| ?not)? (?:you|u) do(?: exactly| for me| to help)?|what are your (?:limits|limitations|capabilities|features)\b.*"
    r"|are you (?:an? )?(?:ai|bot|robot|human|person|chatgpt|gpt|claude|gemini|llama|real|online|offline|local|sentient|conscious)\b.*"
    r"|(?:can|could|do|are) you (?:able to )?(?:search|browse|look (?:things|stuff) up|read|hear|listen|see|remember|learn|"
    r"run offline|work offline|use the internet|access the internet|speak|talk|write code|code|do math|transcribe)"
    r"(?: (?:the )?(?:web|internet|online|pdfs?|files?|documents?|my voice|voice|images?|pictures?|offline|code|math|"
    r"things|stuff|my notes|notes))?"
    r"|(?:what|who) is rion\b.*|tell me about rion\b.*|what does rion do\b.*"
    r")$")


def is_about_me(question: str) -> bool:
    q = re.sub(r"[\s?!.,]+$", "", " ".join((question or "").lower().split()))
    q = re.sub(r"^(?:(?:hey|hi|hello|yo|ok|okay|so|and|rion)[\s,!.]+)+", "", q)
    return bool(_ABOUT_ME.match(q))


def version() -> str:
    try:
        return (ROOT / "VERSION").read_text().strip()
    except OSError:
        return "unknown"


def _size(n_params: int | None) -> str:
    if not n_params:
        return ""
    return f"{n_params / 1e9:.1f} billion" if n_params >= 1e9 else f"{round(n_params / 1e6)} million"


def context(ckpt: str | None = None, n_params: int | None = None, web: bool = True, speech: bool | None = None) -> str:
    """The "About Rion" block a self-question is answered from. Short sentences the model can copy."""
    name = Path(ckpt).parent.name if ckpt else ""
    size = _size(n_params)
    lines = [
        "# About Rion",
        "I am Rion, a local AI assistant built from scratch by Steve.",
        f"I am version {version()}.",
        (f"I run on a {size} parameter language model ({name}) that Steve trained himself." if size
         else "I run on a small language model that Steve trained himself."),
        "I run on Steve's own computer, not in the cloud.",
        "I answer from Steve's notes (the vault) first.",
        ("When the notes don't have the answer, I search the web and check that several sources agree."
         if web else "Web search is turned off right now, so I only answer from the notes."),
        "If the sources don't agree, I say I don't know instead of guessing.",
        "I can also do arithmetic, import PDFs into the notes"
        + (", and turn speech into text." if speech else "."),
        "I am not ChatGPT, Claude or any other company's model.",
        "I am small, so I can get things wrong.",
    ]
    return "\n".join(lines)


def direct(question: str, ckpt: str | None = None, n_params: int | None = None, web: bool = True,
           speech: bool | None = None) -> str | None:
    """Exact self-facts answered straight, like the fact tool (Cycle 85): the 500M copies the wrong line
    of the About block for these (2026-12-10: "what version are you?" -> the who-made-you line; "how big
    are you?" -> "4 billion", from the line about the coming 4B). None = open-ended ("what are you?",
    "tell me about yourself"): the model answers from `context()`."""
    q = " ".join((question or "").lower().split())
    name = Path(ckpt).parent.name if ckpt else ""
    size = _size(n_params)
    if re.search(r"\bversion\b", q):
        return f"I'm Rion, version {version()}."
    if re.search(r"\b(how big|how large|size|parameters|params|weights|what model|which model)\b", q):
        return (f"I run on a {size} parameter language model" + (f" ({name})" if name else "")
                + " that Steve trained himself." if size else "I run on a small language model Steve trained himself.")
    if re.search(r"\b(made|built|created|trained|designed|programmed)\b", q):
        return "Steve built and trained me from scratch."
    if re.search(r"\b(chatgpt|gpt|claude|gemini|llama)\b", q):
        return "No. I'm Rion, a local assistant Steve built and trained himself, not any company's model."
    if re.search(r"\b(search|browse|internet|look (?:things|stuff) up)\b", q) or re.search(r"\bweb\b", q):
        return ("Yes. When your notes don't have the answer, I search the web and check that several sources "
                "agree. If they don't, I say I don't know." if web else
                "Not right now: web search is turned off, so I only answer from your notes.")
    if re.search(r"\b(where do you (?:run|live)|offline|cloud|online|local)\b", q):
        return "I run on Steve's own computer, not in the cloud."
    if re.search(r"\b(pdfs?|documents?|files?)\b", q):
        return "Yes. You can import PDFs into your notes, and I answer from them."
    if re.search(r"\b(hear|listen|voice|speech|transcribe|talk)\b", q):
        return ("Yes. Use the mic button and I turn your speech into text, offline." if speech else
                "Not right now: the speech model isn't installed.")
    if re.search(r"\b(what can(?:'t| ?not)? you do|capabilities|features)\b", q):
        return ("I answer from your notes first, search the web when they don't have the answer (and check that "
                "sources agree), do arithmetic, import PDFs" + (", and turn speech into text." if speech else "."))
    return None


def qa_pairs(ckpt: str | None = None, n_params: int | None = None) -> list[tuple[str, str]]:
    """Question/answer pairs for training the facts in (the 4B fine-tune)."""
    size = _size(n_params) or "small"
    return [
        ("What are you?", "I am Rion, a local AI assistant built from scratch by Steve."),
        ("Who made you?", "Steve built and trained me."),
        ("What version are you?", f"I am version {version()}."),
        ("How big are you?", f"I run on a {size} parameter language model."),
        ("Are you ChatGPT?", "No. I am Rion, a local assistant Steve trained himself."),
        ("Can you search the web?", "Yes. When your notes don't have the answer, I search the web and check "
                                    "that several sources agree."),
        ("Where do you run?", "On Steve's own computer, not in the cloud."),
        ("What can you do?", "I answer from your notes, search the web when they don't have the answer, do "
                             "arithmetic, import PDFs and turn speech into text."),
    ]
