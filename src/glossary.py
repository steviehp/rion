"""glossary.py -- other names for vault notes, so a question that uses a different word still finds the note
(gem #30, the concept-map half; idea from NVIDIA's auto-ontology post, no code).

The vault already says which words mean which note: 730 notes link each other as [[Concept-Supervised-Fine-Tuning|SFT]],
[[Ford-Motor-Company|Ford]], [[Concept-Retrieval-Augmented-Generation|RAG]]. The shown text IS an alias. Sources, in
order of trust:

  1. a hand-written glossary note, if there is one (rion_memory/00-Core/Glossary.md):
         - **Canonical note title**: alias, another alias
  2. `aliases:` in a note's frontmatter (the Obsidian convention)
  3. a bracketed heading: "# Alphabet (Google)", "# X (formerly Twitter)"
  4. the shown text of every [[Target|shown]] link in the vault
  5. initials of a 3+ word title (Retrieval Augmented Generation -> RAG), matched only when the question writes
     them in capitals, so "rag" the word never pulls in the RAG note

An alias that two notes claim from sources 2-5 is dropped (the hand-written note always wins). An alias that only
repeats the title's own words adds nothing and is skipped.

expand(question) appends the real names of the notes the question refers to by another name:
    "What is SFT?" -> "What is SFT? (Supervised Fine Tuning)"
so both the keyword and the vector search see the note's name. define(name) gives the note's first sentence.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

from src.context_pack import terms
from src.fact_lookup import _norm, _strip_frontmatter

SKIP_DIRS = ("_thinking", "Templates", "_fixtures", ".obsidian", ".trash")
_PREFIX = re.compile(r"^(concept|person|project|tool|company|lesson|decision)\s*[:\-–]?\s+", re.I)  # "Concept: X" -> "X"
_LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?\|([^\]]+)\]\]")
_TYPE_WORDS = {"concept", "person", "project", "tool", "company", "lesson", "decision"}
_HAND = re.compile(r"^\s*[-*]\s+\*\*(.+?)\*\*\s*[:\-–]\s*(.+)$")


def _bare(title: str) -> str:
    """The note's name without a type prefix or a trailing bracket: "Concept: Supervised Fine-Tuning (SFT)"
    -> "Supervised Fine-Tuning". The bracket part is an alias (claimed separately), not the name."""
    t = _PREFIX.sub("", title.strip())
    return re.sub(r"\s*\([^)]*\)\s*$", "", t).strip() or t


def _unlink(s: str) -> str:
    s = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", s)
    return re.sub(r"\[\[([^\]]+)\]\]", lambda m: m.group(1).replace("-", " "), s)


def _first_sentence(body: str) -> str:
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "|", ">", "---", "```", "![")) or re.match(r"^([-*+]|\d+[.)])\s", s):
            continue
        s = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", s)
        s = re.sub(r"\[\[([^\]]+)\]\]", lambda m: m.group(1).replace("-", " "), s)
        s = re.sub(r"[*_`]", "", s)
        m = re.match(r"(.+?[.!?])(\s|$)", s)
        return (m.group(1) if m else s)[:300]
    return ""


class Glossary:
    def __init__(self, vault: str = "rion_memory", hand_note: str = "00-Core/Glossary.md"):
        self.vault = vault
        self.title = {}                       # file -> display title ("Supervised Fine Tuning")
        self.definition = {}                  # file -> first sentence
        self.aliases = defaultdict(set)       # file -> {alias as written}
        self.alias = {}                       # normed alias -> file (case-insensitive match)
        self.caps = {}                        # initials ("RAG") -> file (matched case-sensitively)
        self.dropped = []                     # (alias, files) claimed by more than one note
        self._build(hand_note)

    # ---- build ----
    def _build(self, hand_note):
        stem2file, notes = {}, []
        for root, dirs, files in os.walk(self.vault):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fn in files:
                if not fn.endswith(".md"):
                    continue
                path = os.path.join(root, fn).replace("\\", "/")
                text = open(path, encoding="utf-8", errors="ignore").read()
                fm, body = _strip_frontmatter(text)
                h1 = re.search(r"^#\s+(.+)$", body, re.M)
                title = _bare(_unlink(h1.group(1).strip()) if h1 else fn[:-3].replace("-", " "))
                self.title[path] = title
                self.definition[path] = (fm.get("description", "").strip()
                                         or _first_sentence(body[h1.end():] if h1 else body))
                stem2file[fn[:-3].lower()] = path
                notes.append((path, fm, body, text))

        hand, claims = {}, defaultdict(set)   # normed alias -> {file}
        uses = defaultdict(int)               # (normed alias, file) -> times seen as a link's shown text
        caps = defaultdict(set)               # all-capitals aliases ("RAG") -> {file}: matched case-sensitively

        def claim(alias, path, link=False):
            a = alias.strip().strip("\"'")
            n = _norm(a)
            if len(n) < 3 or not terms(a):
                return
            own = set(terms(self.title[path])) | _TYPE_WORDS
            at = set(terms(a))
            if at <= own or {t.rstrip("s") for t in at} <= {t.rstrip("s") for t in own}:
                return                        # "Aston Martin" for Aston-Martin.md, "cars" for Car: nothing new
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9]{1,7}", a) and sum(c.isupper() for c in a) >= 2:
                # SFT, RAG, LoRA, RoPE, CoT, MoE: matched as written (or in capitals) -- "rag doll", "jump rope"
                # and "a cot" are not the concepts
                caps[a[:-1] if a.endswith("s") and a[:-1].isupper() else a].add(path)
                self.aliases[path].add(a)
                return                        # "rag doll" must not mean RAG
            if link:
                if len(n.split()) > 3 or re.match(r"(the|a|an|what|how|why|this|our|my)\b", n) or n.endswith(" md"):
                    return                    # "what works today", "the rion core loop": a phrase, not a name
                uses[(n, path)] += 1
                if uses[(n, path)] < 2:
                    return                    # a one-off loose link ("phase 1") is not a name yet
            claims[n].add(path)
            self.aliases[path].add(a)

        hp = os.path.join(self.vault, hand_note)
        if os.path.exists(hp):
            by_title = {_norm(t): p for p, t in self.title.items()}
            for line in open(hp, encoding="utf-8", errors="ignore"):
                m = _HAND.match(line)
                if not m:
                    continue
                target = (by_title.get(_norm(_bare(m.group(1))))
                          or stem2file.get(m.group(1).strip().replace(" ", "-").lower()))
                if target:
                    for a in re.split(r"\s*[,;]\s*", m.group(2)):
                        if len(_norm(a)) >= 3:
                            hand[_norm(a)] = target
                            self.aliases[target].add(a.strip())

        initials = {}                         # made-up initials: kept only if the vault itself writes them
        for path, fm, body, text in notes:
            for a in re.split(r"\s*,\s*", fm.get("aliases", "").strip("[]")):
                if a:
                    claim(a, path)
            m = re.search(r"^#\s+(.+?)\s*\(((?:formerly|also|aka)\s+)?([^)]+)\)\s*$", body, re.M)
            if m:
                # "(SFT)", "(formerly Twitter)", "Alphabet (Google)" are other names; "(Phase 1)", "(Hardened Spec)",
                # "(what works today)" are subtitles
                parts = re.split(r"\s*/\s*|\s*,\s*", m.group(3))
                if m.group(2) or "/companies/" in path:
                    for part in (_bare(_unlink(m.group(1))), *parts):
                        claim(part, path)
                else:
                    for part in parts:
                        if re.fullmatch(r"[A-Z][A-Za-z0-9-]*[A-Z][A-Za-z0-9-]*s?", part):   # SFT, LoRA, kNN-LM
                            claim(part, path)
            for target, shown in _LINK.findall(text):
                tp = stem2file.get(target.strip().lower())
                if tp:
                    claim(shown, tp, link=True)
            words = re.findall(r"[A-Za-z][A-Za-z0-9]*", self.title[path])
            if 3 <= len(words) <= 5 and all(w[0].isupper() for w in words):
                initials.setdefault("".join(w[0] for w in words).upper(), set()).add(path)

        for n, paths in claims.items():
            if n in hand:
                continue
            if len(paths) == 1:
                self.alias[n] = next(iter(paths))
            else:
                self.dropped.append((n, sorted(paths)))
        self.alias.update(hand)
        if initials:
            alltext = "\n".join(t for *_, t in notes)
            for k, v in initials.items():
                if k not in caps and len(re.findall(rf"(?<![A-Za-z0-9]){k}s?(?![A-Za-z0-9])", alltext)) >= 2:
                    caps[k] = v
        for k, v in caps.items():
            if len(v) == 1 and _norm(k) not in self.alias:
                self.caps[k] = next(iter(v))
            elif len(v) > 1:
                self.dropped.append((k, sorted(v)))

    # ---- use ----
    def refers_to(self, question: str) -> list[str]:
        """Files the question names by another name, in the order they appear; longest alias wins on overlap."""
        q = f" {_norm(question)} "
        found = []
        for a, f in self.alias.items():
            pos = q.find(f" {a} ")
            if pos >= 0:
                found.append((pos, pos + len(a), f))
        for a, f in self.caps.items():
            if re.search(rf"(?<![A-Za-z0-9])(?:{re.escape(a)}|{re.escape(a.upper())})s?(?![A-Za-z0-9])", question):
                found.append((10**9 + len(found), 10**9 + len(found) + 1, f))  # never overlaps a normed span
        found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        out, end = [], -1
        for s, e, f in found:
            if s < end:
                continue                      # inside a longer alias already taken
            end = e
            if f not in out:
                out.append(f)
        return out

    def expand(self, question: str) -> str:
        """Append the real names of notes the question calls something else. Unchanged when there are none,
        or when the question already uses the real name."""
        qt = set(terms(question))
        names = [self.title[f] for f in self.refers_to(question)
                 if not set(terms(self.title[f])) <= qt]
        return f"{question} ({'; '.join(names)})" if names else question

    def define(self, name: str) -> str | None:
        f = self.alias.get(_norm(name)) or self.caps.get(name.strip()) or next(
            (p for p, t in self.title.items() if _norm(t) == _norm(name)), None)
        return self.definition.get(f) if f else None

    def stats(self) -> str:
        notes = len(set(self.alias.values()) | set(self.caps.values()))
        return (f"glossary: {len(self.alias)} aliases + {len(self.caps)} initials over {notes} notes, "
                f"{len(self.dropped)} ambiguous dropped")
