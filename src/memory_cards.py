"""
memory_cards.py -- long-term memory as dated notes you choose (rion_memory/Remembered/*.md).

Ideas from ReMe (memory is plain Markdown searched like any note), recall (each fact has the date it became
true and its source; a changed fact closes the old one instead of contradicting it) and the "night shift"
merge of duplicates -- done here at write time, deterministically. No code was taken from those projects.

Rion never writes memories on its own: a 500M distilling conversations would invent facts. Cards come from
"remember that ..." in chat, or the Remember button on an answer.

A card:

    ---
    type: remembered
    status: active            # active | superseded | forgotten  (retrieval skips the last two)
    key: my sister's birthday is
    since: 2026-12-10
    until:
    source: chat 1a2b3c
    ---
    # My sister's birthday is March 3
    My sister's birthday is March 3.

`key` decides what a new card replaces: "my sister's birthday is March 4" has the same key, so it closes the
March 3 card (status superseded, until today) and becomes the active one. Pure Python; run_rag's
VaultRetriever.sync_cards() puts the cards into the search index.
"""
from __future__ import annotations

import re
import secrets
from datetime import date
from pathlib import Path

FOLDER = "Remembered"
TYPE = "remembered"
HIDDEN = ("superseded", "forgotten")           # statuses retrieval skips
_VERBS = ("is", "are", "was", "were", "am", "has", "have", "had", "lives", "live", "likes", "like", "loves",
          "love", "hates", "hate", "works", "work", "uses", "use", "prefers", "prefer", "wants", "want",
          "goes", "go", "drives", "drive", "owns", "own", "needs", "need", "takes", "take", "studies", "study")
_LEAD = re.compile(r"^\s*(?:please\s+)?(?:remember|note|keep in mind)(?:\s+that)?(?:[\s:,]+|$)", re.I)
_WORD = re.compile(r"[a-z0-9']+")


def strip_lead(text: str) -> str:
    """ "Remember that my sister's birthday is March 3" -> "my sister's birthday is March 3" """
    return _LEAD.sub("", " ".join(str(text).split())).strip()


_NOT_A_FACT = re.compile(r"^(?:when|what|who|whom|where|why|how|which|if|whether|me|us)\b", re.I)


def is_remember(message: str) -> bool:
    """ "remember that X" / "please remember: X" -- but not a question ("remember when we ...?")."""
    rest = strip_lead(message or "")
    return (bool(_LEAD.match(message or "")) and len(rest) >= 3 and not rest.rstrip().endswith("?")
            and not _NOT_A_FACT.match(rest))


# Verbs you can have many of at once: "I like pizza" and "I like jazz" are both true, so the key also takes
# the thing liked. "I live in ..." / "I work at ..." stay one-at-a-time: a new one replaces the old.
_MANY = {"likes", "like", "loves", "love", "hates", "hate", "has", "have", "had", "owns", "own", "uses", "use",
         "wants", "want", "needs", "need", "takes", "take", "studies", "study", "goes", "go"}
_COPULA = {"is", "are", "was", "were", "am"}
_PRONOUN = {"i", "we", "he", "she", "they", "it"}
_FILLER = {"a", "an", "the", "some", "really", "very", "also", "still", "now", "one", "two", "three", "four",
           "five", "six", "seven", "eight", "nine", "ten", "few", "several", "many"}


def _thing(words: list[str]) -> str:
    """The first word that names something, skipping articles and counts ("a dog", "two kids", "30 years")."""
    for w in words:
        if w not in _FILLER and not w.isdigit():
            return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
    return ""


def key_of(text: str) -> str:
    """What a fact is ABOUT: the words up to and including its first verb ("my sister's birthday is",
    "i live"); without a verb, its first five words. For a verb you can have many of ("i like ...",
    "i have ...") or a bare "i am ...", the key also takes the thing: "i like pizza", "i am vegetarian",
    so a second like doesn't replace the first."""
    words = _WORD.findall(text.lower())
    for i, w in enumerate(words[:12]):
        if w in _VERBS and i > 0:
            if w in _MANY or (w in _COPULA and i == 1 and words[0] in _PRONOUN):
                thing = _thing(words[i + 1:])
                if thing:
                    return " ".join(words[: i + 1] + [thing])
            return " ".join(words[: i + 1])
    return " ".join(words[:5])


def shingles(text: str) -> set:
    w = _WORD.findall(text.lower())
    return {tuple(w[i:i + 3]) for i in range(max(len(w) - 2, 1))} if w else set()


def similar(a: str, b: str) -> float:
    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def parse(text: str) -> dict:
    text = text.replace("\r\n", "\n")          # a card saved on Windows must keep its status
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        return {"body": text.strip()}
    card = dict(re.findall(r"^(\w+):[ \t]*(.*?)[ \t]*$", m.group(1), re.M))
    card["body"] = m.group(2).strip()
    return card


def render(card: dict) -> str:
    fm = "\n".join(f"{k}: {card.get(k, '')}" for k in ("type", "status", "key", "since", "until", "source", "question"))
    return f"---\n{fm}\n---\n{card['body'].strip()}\n"


def fact_of(card: dict) -> str:
    """The card's text without its title line."""
    return re.sub(r"^#[^\n]*\n", "", card.get("body", "")).strip()


def folder(vault) -> Path:
    return Path(vault) / FOLDER


def list_cards(vault) -> list[dict]:
    out = []
    for f in sorted(folder(vault).glob("*.md")):
        try:
            card = parse(f.read_text(encoding="utf-8"))
        except OSError:
            continue
        card["file"] = f"{FOLDER}/{f.name}"
        out.append(card)
    return out


def _write(vault, card: dict) -> None:
    path = Path(vault) / card["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(render({k: v for k, v in card.items() if k != "file"}), encoding="utf-8")
    tmp.replace(path)


def remember(vault, text: str, question: str = "", source: str = "", today: str | None = None) -> tuple[dict, str]:
    """Save a fact. Returns (card, action): "new", "same" (an active card already says this: nothing written),
    or "replaced" (an active card with the same key was closed). A question makes it an answer card: keyed by
    the question, titled with it."""
    today = today or date.today().isoformat()
    fact = " ".join(str(text).split())[:600]
    if question:
        question = " ".join(str(question).split())[:200]
    else:
        fact = strip_lead(fact)
        fact = fact[:1].upper() + fact[1:]
        if fact and fact[-1] not in ".!?":
            fact += "."
    if len(fact) < 3:
        raise ValueError("nothing to remember")
    # an answer card is about its whole question ("where is toyota headquartered"), not its first verb --
    # else every "Where is ...?" answer would replace the last one
    key = " ".join(_WORD.findall(question.lower())) if question else key_of(fact)
    cards = [c for c in list_cards(vault) if c.get("status", "active") == "active"]
    for c in cards:
        if similar(fact_of(c), fact) > 0.8 and c.get("question", "") == question:
            return c, "same"                       # write-time "night shift": no duplicates
    action = "new"
    for c in cards:
        if c.get("key") == key:
            c.update(status="superseded", until=today)
            _write(vault, c)
            action = "replaced"
    title = question or fact.rstrip(".")
    slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")[:48] or "memory"
    card = {"type": TYPE, "status": "active", "key": key, "since": today, "until": "", "source": source,
            "question": question, "body": f"# {title[:80]}\n{fact}", "file": f"{FOLDER}/{slug}-{secrets.token_hex(3)}.md"}
    _write(vault, card)
    return card, action


def forget(vault, file: str, today: str | None = None) -> dict:
    """Soft delete: the card stays on disk (you can see it in Notes) but retrieval skips it."""
    if not re.fullmatch(rf"{FOLDER}/[\w.-]+\.md", file or ""):
        raise ValueError("not a memory card")
    path = Path(vault) / file
    if not path.is_file():
        raise ValueError("no such memory")
    card = parse(path.read_text(encoding="utf-8"))
    card.update(file=file, status="forgotten", until=today or date.today().isoformat())
    _write(vault, card)
    return card


_PAST = re.compile(r"\b(used to|use to|previously|formerly|former|my old|our old|before|back then|originally|"
                   r"at first|anymore|any more|no longer)\b", re.I)
_YEAR = re.compile(r"\b(19\d\d|20\d\d)\b")


def asks_past(question: str, today: str | None = None) -> bool:
    """Does the question ask what USED to be true ("where did I use to live", "my old address", "in 2024")?
    Then replaced (superseded) cards are fair game again -- labelled as past by past_label(). Gem #27.
    A card's `since` is the day you told Rion, not the day the fact became true, so a year in the
    question only switches past mode on; it does not pick a card by date."""
    q = question or ""
    if _PAST.search(q):
        return True
    this_year = int((today or date.today().isoformat())[:4])
    return any(int(y) < this_year for y in _YEAR.findall(q))


def past_label(meta: dict) -> str:
    """Prefix for a replaced card's text when it is shown, so the model and the reader see it is history."""
    since, until = meta.get("since", ""), meta.get("until", "")
    span = ", ".join(x for x in (f"remembered {since}" if since else "", f"replaced {until}" if until else "") if x)
    return f"[No longer true{': ' + span if span else ''}] "


def card_dates(vault) -> dict:
    """{file: (since, until, key)} for every card on disk."""
    return {c["file"]: (c.get("since", ""), c.get("until", ""), c.get("key", "")) for c in list_cards(vault)}


def sync_plan(vault, metadata: list[dict]) -> tuple[list[dict], dict, set]:
    """Compare the cards on disk with a search index's chunk metadata.
    Returns (to_add: [{file, text, type, status}], status_changes: {file: status}, to_remove: {file})."""
    on_disk = {c["file"]: c for c in list_cards(vault)}
    indexed, texts = {}, {}
    for m in metadata:
        f = m["file"].replace("\\", "/")
        if f.startswith(FOLDER + "/"):
            indexed[f] = m.get("status", "")
            if "text" in m:
                texts[f] = m["text"]
    # a card you edited by hand (in Obsidian or Notes) is dropped and embedded again with its new text
    edited = {f for f, c in on_disk.items() if f in texts and texts[f] != c["body"]}
    add = [{"file": f, "text": c["body"], "type": TYPE, "status": c.get("status", "active"),
            "since": c.get("since", ""), "until": c.get("until", ""), "key": c.get("key", "")}
           for f, c in on_disk.items() if f not in indexed or f in edited]
    changes = {f: c.get("status", "active") for f, c in on_disk.items()
               if f in indexed and f not in edited and indexed[f] != c.get("status", "active")}
    return add, changes, (set(indexed) - set(on_disk)) | edited
