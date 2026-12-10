"""Vault first, then the web: decides BEFORE the model speaks whether the vault can answer.

The 500M can't tell when it doesn't know, so the decision is plain code (Cycle 101):
  * time-sensitive questions ("today", "right now", "latest" ...) -> web: the vault is never current;
  * otherwise, do the retrieved notes actually MENTION what was asked about? If any of the question's
    key words is missing from every retrieved chunk -> web. (The retrieval score can't do this:
    a note about the wrong company still scores 0.38-0.53, above the 0.30 min-score.)
After answering from the vault, `is_refusal` is the safety net: "I don't know" -> search anyway.
"""
from __future__ import annotations

import re

TIME_RE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|right now|currently|at the moment|this (?:week|month|year|morning|evening)|"
    r"latest|newest|most recent|current|recent|breaking|news|weather|forecast|stock price|share price|"
    r"exchange rate|price of)\b", re.I)

REFUSAL_RE = re.compile(
    r"\b(i (?:do not|don'?t) (?:know|have (?:any )?(?:information|that))|not (?:sure|aware)|no information|(?:does not|doesn'?t|do not|don'?t) (?:contain|say|mention)|"
    r"(?:can'?t|cannot|couldn'?t|could not) (?:find|tell|say|answer)|unable to (?:find|answer)|"
    r"not (?:in|mentioned in) (?:the|my|your) (?:notes|context|vault))\b", re.I)

# Words that carry no "what is this about" information: question words, verbs and relations that
# every note shares ("who founded X" matches every founder note), and common filler.
STOP = set("""
a an the and or but of in on at to for from by with about as into than then so if is are was were be been
being am do does did doing done have has had having can could will would shall should may might must
what when where which who whom whose why how whats wheres whos hows that this these those there here it its
i me my mine you your yours we our us he she him her they them their his hers
tell show give explain describe define find say know list name please thanks thank hi hello hey
founded found founder founders founding start started create created establish established
headquartered headquarters based located location hq ceo president leader owner owns own run runs
year years date day time born die died make makes made build built invent invented wrote written write
painted paint called call mean means meaning stand stands kind type sort lot much many more most less
best worst big biggest tall tallest small smallest long longest old oldest new newest first last one two
company companies corporation corp inc ltd group firm brand business maker manufacturer model models
fall fell happen happened capital country city place number phone address
develop develops developed developer design designs designed release releases released publish published
produce produces produced manufacture manufactures manufactured sell sells sold use uses used work works worked
lead leads led direct directs directed discover discovered acquire acquired buy bought known famous popular
""".split())


def _names(question: str) -> list[str]:
    """Capitalised words after the first word ("Who developed BERT?" -> ["bert"]): when the question
    has names, they are what it is about, and its other words can be anything."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", question)[1:]
    return [w.lower() for w in words if w[0].isupper() or (w.isupper() and len(w) > 1)]


def key_terms(question: str) -> list[str]:
    """The words that say what the question is ABOUT ("Who founded IKEA?" -> ["ikea"])."""
    named = [t for t in _terms(" ".join(_names(question)))]
    return named or _terms(question)


def _terms(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9][a-z0-9\-']*", text.lower()):
        w = w.strip("'-")
        if w.endswith("'s"):
            w = w[:-2]
        if len(w) < 2 or w in STOP or w.isdigit() or w in out:
            continue
        out.append(w)
    return out


def is_time_sensitive(question: str) -> bool:
    return bool(TIME_RE.search(question))


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL_RE.search(answer or ""))


def _present(term: str, blob: str, words: set[str]) -> bool:
    parts = [p for p in re.split(r"[\-']", term) if p]
    return all(p in words or (len(p) > 4 and p in blob) for p in parts)


def missing_terms(question: str, chunks: list[str]) -> list[str]:
    """Key terms that appear in none of the retrieved chunks (text or file name)."""
    blob = " ".join(c.lower() for c in chunks)
    words = set(re.findall(r"[a-z0-9]+", blob))
    return [t for t in key_terms(question) if not _present(t, blob, words)]


# words that only shape the question ("look up", "latest news about"): never what is asked
_ASK_FILLER = set("""hey hi hello yo ok okay so please pls tell me about explain describe give show teach what whats
what's who whos who's when where which why how is was are were did does do the a an can could would you your my
know want need like to of us info information on in and or for with look up search web find latest current newest
recent today now right news""".split())


def unanswered(question: str, texts: list[str]) -> list[str]:
    """The words saying WHAT is asked ("capital", "founded", "president") that no web result contains.
    `missing_terms` only checks the names: "What is the capital of Mars?" -> Wikipedia's Mars, moons and
    novel articles all say "Mars" and back each other up on "Earth", but none says "capital" -- so the web
    didn't answer it (scorecard u01). Stems match ("founded" ~ "founder"). Real questions on the
    scorecard: none flagged; the made-up ones: all flagged."""
    blob = " ".join(t.lower() for t in texts)
    keys = set(key_terms(question))
    asked = [w for w in re.findall(r"[a-z]+", question.lower())
             if len(w) > 2 and w not in _ASK_FILLER and w not in keys]
    return [w for w in dict.fromkeys(asked) if not re.search(r"\b" + re.escape(w[:max(4, len(w) - 3)]), blob)]


def decide(question: str, chunks: list[str]) -> tuple[str, str]:
    """-> ("vault" | "web", reason)."""
    if is_time_sensitive(question):
        return "web", "time-sensitive"
    if not chunks:
        return "web", "nothing in the vault"
    miss = missing_terms(question, chunks)
    if miss:
        return "web", "the vault doesn't mention " + ", ".join(miss[:3])
    return "vault", "covered"
