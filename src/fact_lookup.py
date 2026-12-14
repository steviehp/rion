"""
fact_lookup.py -- deterministic field lookup over the vault's structured frontmatter.

WHY. cycle79 on rion-4b shows the remaining errors are not retrieval failures --
they are SLOT failures. The model finds the right note and then emits the wrong
field:

    "When was BMW founded?"                    -> "BMW was founded in Munich, Germany."
    "Which company was founded first, ...?"    -> "Adidas was founded by Adi Dassler."
    "Who founded the maker of Claude?"         -> "Claude was founded by Anthropic."

Per-kind accuracy: founder 100%, hq 100%, founded 92%, indirect 91%,
compare 67%. Comparison is worst because it needs two lookups AND an ordering --
three chances to pick the wrong slot.

This is exactly the shape the project already solved for arithmetic: the model
should not compute, it should route. src/tool_dispatch.py owns calc; this owns
facts. It became possible only after the vault backfill -- all 95 company notes
now carry machine-readable `founded` / `founders` / `headquarters` frontmatter,
where before only 10 did.

ABSTENTION IS THE ENTIRE SAFETY STORY. run_rag.py short-circuits on a hit and
never reaches the model, so a confident wrong answer here has NO recovery path --
for that entity the tool is strictly worse than not existing. The first version
of this module abstained 0 times in 285 questions and was confidently wrong in
15 of them (see cycles/cycle90_fact_audit.py). Everything below that reads as
paranoid -- the three alias tiers, the ambiguity guard, the where-was-X-founded
abstain -- is there because that 5.3% cost more than the coverage it bought.

No torch, no model, unit-testable.
"""
import os
import re
import glob

FIELDS = ("founded", "founders", "headquarters", "industry", "known_for", "ceo", "parent")

# Facts that are true once and stay true. Every other field can change, so a
# question about the past ("Where was Ford headquartered in 1910?") must not be
# answered from today's value -- see _when() and answer().
IMMUTABLE = {"founded", "founders"}

# ---------------------------------------------------------------------------
# Facts that change over time (gem #27, idea from getzep/graphiti's validity
# windows; no code taken). A frontmatter value can carry its history as dated
# segments, in any order:
#
#     ceo: Alan Mulally (2006-2014); Mark Fields (2014-2017); Jim Farley (2020-)
#     headquarters: Highland Park, Michigan (1903-1917); Dearborn, Michigan, USA (1917-present)
#
# A segment is "value (FROM-TO)", "value (FROM-)", "value (FROM-present)" or
# "value (since FROM)". The open-ended one is the current fact. A value only
# counts as a timeline when EVERY segment is dated with a range, so an ordinary
# "the iPhone (2007)" stays a plain value.
# ---------------------------------------------------------------------------
_SEG_RE = re.compile(
    r"^(?P<v>.+?)\s*\(\s*(?:since\s+(?P<s0>\d{4})|(?P<s>\d{4})\s*[-–—]\s*"
    r"(?P<e>\d{4}|present|now|today)?)\s*\)\s*$", re.I)


_GROUP_RANK = re.compile(r"\b(which|what)\b.*\b(oldest|newest|youngest|earliest|latest|most recent)\b|"
                         r"\b(oldest|newest|youngest|earliest|latest)\s+(?:\w+\s+){0,2}(companies|company|makers?|"
                         r"brands?|firms?|labs?|automakers?)\b", re.I)


def _timeline(value):
    """'A (2006-2014); B (2020-)' -> [(value, start, end_or_None), ...] sorted by
    start, or None when the value is not (entirely) a dated history."""
    segs = [s.strip() for s in str(value or "").split(";") if s.strip()]
    if not segs:
        return None
    out = []
    for s in segs:
        m = _SEG_RE.match(s)
        if not m:
            return None
        start = int(m.group("s0") or m.group("s"))
        e = m.group("e")
        end = int(e) if e and e.isdigit() else None
        if end is not None and end < start:
            return None
        out.append((m.group("v").strip(), start, end))
    return sorted(out, key=lambda t: t[1])


# When a question asks about: a year ("in 2015", "as of 2015", "before 2015"),
# the earliest value ("first CEO", "originally"), the one before the current
# ("former", "previous", "used to"), or, with none of these, now.
_BEFORE_RE = re.compile(r"\bbefore\s+(1[5-9]\d\d|20\d\d)\b", re.I)
_AFTER_RE = re.compile(r"\bafter\s+(1[5-9]\d\d|20\d\d)\b", re.I)
_FIRST_RE = re.compile(r"\b(first|original|originally|initially)\b", re.I)
_PREV_RE = re.compile(r"\b(former|previous|previously|prior|used to)\b", re.I)
_YEAR_Q_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")


def _when(question, field):
    """('year', y) | ('first', None) | ('prev', None) | ('now', None).
    Time words only count for fields that change: "Was BMW founded before
    1920?" is still a plain `founded` question."""
    q = question or ""
    if field in IMMUTABLE:
        return ("now", None)
    m = _BEFORE_RE.search(q)
    if m:
        return ("year", int(m.group(1)) - 1)
    m = _AFTER_RE.search(q)               # "after 2015": whoever held it in 2016
    if m:
        return ("year", int(m.group(1)) + 1)
    m = _YEAR_Q_RE.search(q)
    if m:
        return ("year", int(m.group(1)))
    if _FIRST_RE.search(q):
        return ("first", None)
    if _PREV_RE.search(q):
        return ("prev", None)
    return ("now", None)


def _span(start, end):
    return f"{start}–{end}" if end is not None else f"since {start}"


def pick(timeline, when):
    """The (value, start, end) segment a question asks for, or None (abstain)."""
    kind, year = when
    if not timeline:
        return None
    if kind == "year":
        hits = [t for t in timeline if t[1] <= year and (t[2] is None or year <= t[2])]
        # a handover year (one term's last, the next's first) has two answers
        return hits[0] if len(hits) == 1 else None
    if kind == "first":
        return timeline[0]
    if kind == "prev":
        closed = [t for t in timeline if t[2] is not None]
        return closed[-1] if closed else None
    current = [t for t in timeline if t[2] is None]
    return current[0] if len(current) == 1 else None

# Question shapes we deliberately REFUSE even though a later pattern would match.
# "Where was BMW founded?" asks for a founding location; the vault stores
# `headquarters`, which is a different fact (companies relocate -- BMW's two
# happen to coincide, most do not). Answering it from `headquarters` would just
# relocate the slot-substitution bug from the model into the tool.
_ABSTAIN = [
    re.compile(r"\bwhere\b.*\bfound(ed|ing)\b", re.I),
    re.compile(r"\bwhere\b.*\b(start|started|began|begin)\b", re.I),     # same: a place, not the HQ
]

# "In what year did X start?", "When was X established?" (v0.29.1; Cycle 108 found all of these declined).
# Only when the whole subject is a company's name: "When did the Ford strike start?" and "When did Ford start
# making the Model T?" are not founding questions, so the subject is checked against the aliases in answer().
_START_RE = re.compile(
    r"^\W*(?:in\s+)?(?:when|what year|which year)\s+(?:did|was|were|has|had|does)\s+(?P<subj>.+?)\s+"
    r"(?:(?:get|got)\s+)?(?:start(?:ed)?|begin|began|establish(?:ed)?|incorporated|formed)(?:\s+(?:out|up))?\W*$",
    re.I)

# question intent -> frontmatter field. Order matters: the first match wins, so
# the more specific patterns are listed first.
_INTENT = [
    ("founded",     re.compile(r"\b(when|what year|which year)\b.*\bfound", re.I)),
    ("founded",     re.compile(r"\bfounded\s+(first|earlier|before|sooner)\b", re.I)),
    ("founded",     re.compile(r"\b(older|oldest|earliest|came first|come first)\b", re.I)),
    ("ceo",         re.compile(r"\b(ceo|chief executive|who (runs|ran|leads|led|heads|headed))\b", re.I)),
    ("parent",      re.compile(r"\b(who owns|who owned|owned by|parent company|owner of)\b", re.I)),
    ("founders",    re.compile(r"\bwho\b.*\b(found|start|create|establish)", re.I)),
    ("headquarters", re.compile(r"\b(where|which city|what city|located|based|"
                                r"headquarter)", re.I)),
    ("industry",    re.compile(r"\b(what industry|what sector|what kind of company)\b", re.I)),
    ("known_for",   re.compile(r"\b(known for|famous for|best known)\b", re.I)),
]

_COMPARE_RE = re.compile(
    r"\b(which|who)\b.*\b(first|earlier|older|oldest|before|earliest)\b", re.I)

_YEAR_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")

_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+?)(?:\|([^\]]+?))?\]\]")


def _norm(s):
    """Fold text to the form aliases are matched in: lowercase, punctuation to
    spaces, whitespace collapsed.

    Both sides MUST use this. `entities_in` folds the question, so an alias
    stored with punctuation can never match: "C-Class" became "c class" in the
    question but stayed "c-class" in the table, so a model the vault knows about
    was unreachable. The same silent mismatch applied to "Johnson & Johnson",
    "Twitter (X)" and "HP (Hewlett-Packard)" -- those only ever resolved through
    their punctuation-free filename stems, by luck.
    """
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def _unlink(value):
    """Render a frontmatter value for a human.

    Three notes carry wikilinks inside `known_for`, and the raw markup was
    reaching the user verbatim: "Anthropic is known for [[Claude]] model family
    and [[Concept-Constitutional-AI|Constitutional AI]]." Piped links keep the
    display half; bare ones lose their hyphens.
    """
    return _WIKILINK_RE.sub(
        lambda m: (m.group(2) or m.group(1).replace("-", " ")).strip(), value)


def _strip_frontmatter(text):
    """Minimal YAML: `key: value`, plus block lists so a multi-line `founders:`
    is joined rather than silently dropped. All 95 notes are single-line today;
    this is here so the next hand-written note cannot lose a field quietly."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    fm, key = {}, None
    for line in text[3:end].splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- ") and key:
            item = line[2:].strip().strip('"')
            fm[key] = f"{fm[key]}, {item}" if fm[key] else item
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip().lower()
            fm[key] = v.strip().strip('"')
    return fm, text[end + 4:]


class FactStore:
    """Frontmatter fields for every company note, plus a model -> company map.

    ALIAS PRECEDENCE -- three tiers, and the ordering is load-bearing:

        tier 1  filename stem       BMW.md -> "bmw"
        tier 2  first H1            "# Ford Motor Company"
        tier 3  outbound wikilinks  Anthropic.md's [[Claude]], BMW.md's [[BMW-M2-SE-2020]]

    Tier 3 is what makes indirect questions work: "the maker of Claude" resolves
    to Anthropic because Anthropic.md links [[Claude]].

    The original build did all three in ONE pass with setdefault, which let tier 3
    of an early note beat tier 1 of a later one. Anthropic.md sorts before
    OpenAI.md and cites "[[OpenAI]]" in its history, so "openai" was bound to
    anthropic before OpenAI.md was ever opened -- and OpenAI became permanently
    unreachable. Five companies were hijacked this way (OpenAI, Nissan, Renault,
    Volkswagen, Runway) and every one of them by a note describing a REAL
    relationship: alliance, ownership, rivalry. A denser mesh produces more of
    those links, not fewer, so this fails harder as the vault grows.

    Each tier now completes across all notes before the next begins. A note can
    never lose its own name to somebody else's citation.
    """

    def __init__(self, companies_dir="rion_memory/03-Knowledge/companies",
                 products_dir="rion_memory/_fixtures/cars", use_known_for=True, short_names=True):
        self.facts = {}       # canonical lower name -> {field: value}
        self.alias = {}       # lower alias (name, stem, model) -> canonical
        self.stem = {}        # canonical -> real filename casing (BMW, xAI, OpenAI)
        self.display = {}     # canonical -> H1 display name ("Johnson & Johnson")
        self.tier = {}        # alias -> tier that claimed it
        self.conflicts = []   # (alias, kept, dropped, tier) -- reported by cycle90
        self.timelines = {}   # canonical -> {field: [(value, start, end_or_None), ...]}

        notes = []
        for path in sorted(glob.glob(os.path.join(companies_dir, "*.md"))):
            stem = os.path.basename(path)[:-3]
            text = open(path, encoding="utf-8", errors="ignore").read()
            fm, body = _strip_frontmatter(text)
            if not fm:
                continue
            canon = stem.lower()
            self.stem[canon] = stem
            self.facts[canon] = {}
            for k, v in fm.items():
                if k not in FIELDS:
                    continue
                v = _unlink(v)
                tl = None if k in IMMUTABLE else _timeline(v)
                if tl:
                    self.timelines.setdefault(canon, {})[k] = tl
                    now = pick(tl, ("now", None))
                    if now:                 # no open-ended segment -> no current fact
                        self.facts[canon][k] = now[0]
                else:
                    self.facts[canon][k] = v
            notes.append((canon, stem, text, body))

        for canon, stem, _text, _body in notes:                      # tier 1
            for a in {stem.lower(), stem.replace("-", " ").lower()}:
                self._claim(a, canon, 1)
        for canon, _stem, _text, body in notes:                      # tier 2
            m = re.search(r"^#\s+(.+)$", body, re.M)
            if m:
                self.display[canon] = m.group(1).strip()
                self._claim(m.group(1).strip().lower(), canon, 2)
        for canon, _stem, _text, body in notes:                      # tier 2b
            # gem #30: "# Alphabet (Google)" answers to "Alphabet" and to "Google", not only to
            # "Alphabet Google"; "Twitter (formerly X)" style brackets too. Claimed after every
            # full heading, so a part never takes a name another note's heading owns.
            m = re.search(r"^#\s+(.+?)\s*\((?:formerly\s+|also\s+)?([^)]+)\)\s*$", body, re.M)
            if m:
                for part in (m.group(1), *re.split(r"\s*/\s*|\s*,\s*", m.group(2))):
                    if len(_norm(part)) >= 3:
                        self._claim(part.lower(), canon, 2)
        for canon, _stem, text, _body in notes:                      # tier 3
            for link in re.findall(r"\[\[([^\]|#]+)", text):
                self._claim(link.replace("-", " ").lower(), canon, 3)
        for model, make in self._car_products(products_dir).items():  # tier 4
            if make in self.facts:
                self._claim(model, make, 4)
        if use_known_for:
            for a, canon in self._known_for_products().items():       # tier 5
                self._claim(a, canon, 5)
        if short_names:
            for a, canon in self._short_names().items():              # tier 6
                if a not in self.alias:     # never contests a name: adds no conflicts
                    self._claim(a, canon, 6)

    @staticmethod
    def _car_products(products_dir):
        """model -> canonical make, from the car fixtures' `- Make:`/`- Model:`.

        495 notes, 149 distinct models, and ZERO model is claimed by two makes --
        cars really are a tree, so this resolves without ambiguity. Any model that
        did collide is dropped rather than guessed.

        These notes are excluded from the RAG index on purpose (`_`-prefixed dirs
        are pruned by run_vault_indexer.py, and the specs are synthetic -- a DB11
        with a CVT). This uses them ONLY as a resolution table: no chunk enters
        retrieval, so 495 fake spec sheets cannot compete for top-k slots the way
        promoted entity notes did.
        """
        if not products_dir or not os.path.isdir(products_dir):
            return {}
        seen = {}
        for path in sorted(glob.glob(os.path.join(products_dir, "*.md"))):
            text = open(path, encoding="utf-8", errors="ignore").read()
            mk = re.search(r"^- Make:\s*(.+)$", text, re.M)
            md = re.search(r"^- Model:\s*(.+)$", text, re.M)
            if not mk or not md:
                continue
            link = re.match(r"\[\[([^\]|#]+)", mk.group(1).strip())
            make = (link.group(1) if link else mk.group(1)).strip().lower()
            model = md.group(1).strip().lower()
            if len(model) > 2:
                seen.setdefault(model, set()).add(make)
        return {m: next(iter(s)) for m, s in seen.items() if len(s) == 1}

    def _known_for_products(self):
        """Products a company's own note claims: `known_for: the 3 Series and M
        cars` -> {"3 series": bmw, "m cars": bmw}.

        Requires a capital or a digit in the ORIGINAL text. That is what separates
        a product from a category -- "3 Series", "Pepsi" and "911" pass; "fuels"
        and "investment banking" do not. Without the guard, a casual mention of a
        common noun resolves to a company and the tool answers confidently about
        it, which is the exact failure this module spent a session removing.

        Kept at the lowest tier: prose-derived, so it must never outrank a
        filename, an H1, a wikilink or a structured product record.
        """
        claims = {}
        for canon, fields in self.facts.items():
            for part in re.split(r",|\band\b", fields.get("known_for") or ""):
                item = re.sub(r"^\s*(the|a|an)\s+", "", part.strip(), flags=re.I)
                item = item.strip(" .\"'")
                if not (2 < len(item) < 40) or not re.search(r"[A-Z0-9]", item):
                    continue
                claims.setdefault(item.lower(), set()).add(canon)
        return {a: next(iter(s)) for a, s in claims.items() if len(s) == 1}

    # first words that name a kind of thing, not a company: "General Motors" must not own "general"
    _SHORT_STOP = {"the", "general", "american", "united", "national", "international", "first",
                   "new", "royal", "global", "standard", "advanced", "applied", "digital", "open",
                   "meta", "data", "north", "south", "east", "west", "great", "best", "home", "air",
                   # ordinary words or people's names that also start a company name in the vault
                   "character", "scale", "land", "stability", "hugging", "harvey", "johnson",
                   "saudi", "alphabet", "berkshire"}

    def _short_names(self):
        """Tier 6: the first word of a multi-word company name ("Ford Motor Company" -> "ford"),
        kept only when no other company's name contains that word and it isn't a generic word.
        Lowest tier, so it can only fill gaps; it never takes a name any note already owns."""
        words_of = {}
        for canon, stem in self.stem.items():
            names = {stem.replace("-", " "), self.display.get(canon, "")}
            words_of[canon] = (names, {w for n in names for w in re.findall(r"[a-z0-9]+", n.lower())})
        out = {}
        for canon, (names, _) in words_of.items():
            for n in names:
                ws = re.findall(r"[a-z0-9]+", n.lower())
                if len(ws) < 2 or len(ws[0]) < 3 or ws[0] in self._SHORT_STOP:
                    continue
                if any(ws[0] in w for c, (_, w) in words_of.items() if c != canon):
                    continue
                out.setdefault(ws[0], canon)
        return out

    def _claim(self, alias, canon, tier):
        """First tier to claim an alias keeps it. A collision is recorded rather
        than silently resolved -- cycle90 prints them, so a genuinely ambiguous
        name in the vault surfaces as vault work instead of as a wrong answer."""
        alias = _norm(alias)
        if not alias:
            return
        held = self.alias.get(alias)
        if held is None:
            self.alias[alias] = canon
            self.tier[alias] = tier
        elif held != canon:
            self.conflicts.append((alias, held, canon, tier))

    # -- resolution ------------------------------------------------------
    def entities_in(self, question):
        """Canonical companies named (or implied via a model) in the question,
        in the order they appear IN THE QUESTION.

        Order matters because callers take ents[0]. Iterating self.alias returned
        insertion order -- i.e. whichever note sorted first alphabetically -- so
        "Anthropic or OpenAI" and "OpenAI or Anthropic" resolved identically.
        """
        q = " " + _norm(question) + " "
        found = []                             # (start, end, canon)
        for alias, canon in self.alias.items():
            if len(alias) < 3:
                continue
            pos = q.find(f" {alias} ")
            if pos == -1:
                continue
            found.append((pos, pos + len(alias) + 1, canon))
        # The longest name wins: "Google" must not also count inside "Google DeepMind" (gem #30
        # gave Alphabet the name "Google"), or a one-company question looks like two and abstains.
        found = [f for f in found if not any(o[2] != f[2] and o[0] <= f[0] and f[1] <= o[1]
                                             and (o[1] - o[0]) > (f[1] - f[0]) for o in found)]
        hits = {}                              # canonical -> [first pos, longest alias]
        for pos, end, canon in found:
            alias_len = end - pos - 1
            prev = hits.get(canon)
            if prev is None:
                hits[canon] = [pos, alias_len]
            else:
                prev[0] = min(prev[0], pos)
                prev[1] = max(prev[1], alias_len)
        return [c for c, _ in sorted(hits.items(), key=lambda kv: kv[1][0])]

    def get(self, entity, field):
        return self.facts.get(entity, {}).get(field)

    # -- intent ----------------------------------------------------------
    @staticmethod
    def intent(question):
        q = question or ""
        for rx in _ABSTAIN:
            if rx.search(q):
                return None
        if _START_RE.search(q):
            return "founded"
        for field, rx in _INTENT:
            if rx.search(q):
                return field
        return None

    @staticmethod
    def is_comparison(question):
        return bool(_COMPARE_RE.search(question or ""))

    # -- answering -------------------------------------------------------
    def answer(self, question):
        """Deterministic answer, or None when not confident.

        Returns {"answer", "field", "entities", "kind"}.
        """
        field = self.intent(question)
        if field is None:
            return None
        ents = self.entities_in(question)
        if not ents:
            return None
        m = _START_RE.search(question or "")
        if m:                                   # the subject must be exactly one company's name
            subj = re.sub(r"^the ", "", _norm(m.group("subj")))
            if self.alias.get(subj) != ents[0] or len(ents) != 1:
                return None

        if self.is_comparison(question) and len(ents) >= 2 and field not in ("ceo", "parent"):
            dated = []
            for e in ents:
                y = self.get(e, "founded")
                m = _YEAR_RE.search(str(y or ""))
                if m:
                    dated.append((int(m.group(1)), e))
            if len(dated) >= 2:
                dated.sort()
                name = self._display(dated[0][1])
                return {"answer": f"{name} was founded first, in {dated[0][0]}.",
                        "field": "founded", "entities": [e for _y, e in dated],
                        "kind": "compare"}

        # A ranking over a group: "Which car company is the oldest?" names at most one company (here "car" is a
        # Porsche alias, from Porsche.md linking [[Car]]) but asks about all of them. Answering for that one
        # company is wrong; search has the group's dream card (gem #20, v0.24.0).
        if field == "founded" and len(ents) == 1 and _GROUP_RANK.search(question):
            return None

        # Ambiguity guard. Two or more companies are named and this is not a
        # comparison we can order, so there is no single right slot: "Who founded
        # Anthropic and OpenAI?" has two answers and the path below emits exactly
        # one of them, then returns before the model ever sees the question.
        # Handing it back costs coverage and buys correctness.
        if len(ents) > 1:
            return None

        e = ents[0]
        name = self._display(e)
        when = _when(self._strip_names(question), field)
        tl = self.timelines.get(e, {}).get(field)
        if tl:
            seg = pick(tl, when)
            if seg is None:
                return None
            return {"answer": _phrase_timed(name, field, seg, when), "field": field,
                    "entities": [e], "kind": field, "when": when[0],
                    "since": seg[1], "until": seg[2]}
        if when[0] != "now":
            # A question about the past, and all we hold is today's value of a
            # fact that can change: answering would state the present as history.
            return None
        val = self.get(e, field)
        if not val:
            return None
        phrasing = {
            "ceo": f"{name}'s CEO is {val}.",
            "parent": f"{name} is owned by {val}.",
            "founded": f"{name} was founded in {val}.",
            "founders": f"{name} was founded by {val}.",
            "headquarters": f"{name} is headquartered in {val}.",
            "industry": f"{name} operates in {val}.",
            "known_for": f"{name} is known for {val}.",
        }
        return {"answer": phrasing[field], "field": field,
                "entities": [e], "kind": field}

    def _strip_names(self, question):
        """The question with every known name blanked out, so a year inside a
        name ("Ford-Bronco-SEL-2023") is not read as "in 2023"."""
        q = " " + _norm(question) + " "
        for alias in sorted(self.alias, key=len, reverse=True):
            if len(alias) >= 3 and f" {alias} " in q:
                q = q.replace(f" {alias} ", " _ ")
        return q

    def _display(self, canon):
        """The note's H1, which is the only place the real display name exists.

        Filenames cannot carry it. `stem.replace("-", " ")` was turning
        Johnson-Johnson.md into "Johnson Johnson", Mercedes-Benz.md into
        "Mercedes Benz" and Twitter-X.md into "Twitter X" -- the lookup was
        picking the right company and then printing a name that is not that
        company's name. Invisible on the 12-note bank, which has no ampersands,
        parentheses or meaningful hyphens; five of them appear across all 95.

        H1 matches the `- Name:` line in 85/85 notes that have both, and the
        remaining 10 have an H1 and no Name line, so H1 is strictly the better
        source. Filename casing stays the fallback (BMW, xAI) because title-casing
        the canonical key produced "Bmw" and would produce "Xai".
        """
        name = self.display.get(canon)
        if name:
            return name
        stem = self.stem.get(canon)
        if stem:
            return stem.replace("-", " ")
        return canon.replace("-", " ").title()


_TIMED = {
    # field: (now, in-year, first, previous); {n}=name {v}=value {y}=year
    "ceo": ("{n}'s CEO is {v}", "In {y}, {n}'s CEO was {v}", "{n}'s first CEO was {v}",
            "{n}'s previous CEO was {v}"),
    "parent": ("{n} is owned by {v}", "In {y}, {n} was owned by {v}", "{n} was first owned by {v}",
               "{n} was previously owned by {v}"),
    "headquarters": ("{n} is headquartered in {v}", "In {y}, {n} was headquartered in {v}",
                     "{n} was first headquartered in {v}", "{n} was previously headquartered in {v}"),
    "industry": ("{n} operates in {v}", "In {y}, {n} operated in {v}", "{n} first operated in {v}",
                 "{n} previously operated in {v}"),
    "known_for": ("{n} is known for {v}", "In {y}, {n} was known for {v}", "{n} was first known for {v}",
                  "{n} was previously known for {v}"),
}


def _phrase_timed(name, field, seg, when):
    v, start, end = seg
    i = {"now": 0, "year": 1, "first": 2, "prev": 3}[when[0]]
    s = _TIMED[field][i].format(n=name, v=v, y=when[1])
    return f"{s} ({_span(start, end)})."


# ---------------------------------------------------------------------------
# Retrieval type routing (Cycle 85)
# ---------------------------------------------------------------------------

# Frontmatter `type` values that hold company facts. A question asking for a
# company's founding year, founders or headquarters should retrieve the COMPANY
# note -- the founder's own note says "Adi Dassler founded Adidas" without ever
# naming the year, so it is semantically close and factually useless here.
COMPANY_FACT_FIELDS = {"founded", "founders", "headquarters", "industry", "known_for"}

# Types created by cycles/promote_vault_entities.py. They enrich the mesh but
# compete for the same top-k slots, which cost cycle79 9.4pp when unfiltered.
#
# DORMANT since the promotion revert: the live index holds 5 `person` chunks and
# 0 `place` chunks out of 1551, so this exclusion currently removes 0.3% of the
# corpus and measures flat -- exactly as observed. Kept rather than deleted
# because it is the hook that makes retrying promotion safe.
PROMOTED_TYPES = {"person", "place"}


def route_types(question, store=None):
    """(types, exclude_types) for a question -- either may be None.

    Narrow only when we are confident: a company-fact intent WITH a company
    entity named. Everything else retrieves unfiltered, so questions about
    people or places still reach their own notes.
    """
    field = FactStore.intent(question)
    if field not in COMPANY_FACT_FIELDS:
        return None, None
    if store is not None and not store.entities_in(question):
        return None, None
    return None, sorted(PROMOTED_TYPES)


def per_entity_search(retriever, entities, field, per=2, k_cap=6,
                      types=None, exclude_types=None):
    """Retrieve with a budget PER ENTITY instead of per question.

    Cycle 89: flat top-k lets one entity monopolise every slot -- "founded first,
    Aston Martin or Amazon?" returned Aston-Martin x3 with Amazon absent, so the
    year the model needed was never on screen. No model can recover from that.

    Measured over all 95 company notes (n=312, 46 naming 2+ entities):

        flat k=3        95.2% recall    3.0 chunks
        flat k=12       97.8% recall   12.0 chunks   (~1,600 tok: exceeds 1024)
        per-entity 1    98.7% recall    1.1 chunks
        per-entity 2   100.0% recall    1.7 chunks   <-- per=2 default below

    `per` defaults to 2 because 1-each measured 98.7% at full coverage. There is
    no flat k that reaches 100% here, so raising k is not a substitute even
    ignoring the context cost.

    Returns [] when there are no entities, so callers must fall back to a normal
    flat search rather than sending an empty context.
    """
    if not entities:
        return []
    seen, out = set(), []
    for e in entities:
        q = f"{e.replace('-', ' ')} {field}".strip()
        for txt, f, s in retriever.search(q, k=per, types=types,
                                          exclude_types=exclude_types):
            key = (f, txt[:80])
            if key in seen:
                continue
            seen.add(key)
            out.append((txt, f, s))
            if len(out) >= k_cap:
                return out
    return out
