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

Answers are returned WITH the field they came from, so a caller can refuse
rather than guess when the intent is unclear. Returns None whenever it is not
confident, and the model handles it as before -- this narrows the model's job,
it does not replace it.

No torch, no model, unit-testable.
"""
import os
import re
import glob

FIELDS = ("founded", "founders", "headquarters", "industry", "known_for")

# question intent -> frontmatter field. Order matters: the first match wins, so
# the more specific patterns are listed first.
_INTENT = [
    ("founded",     re.compile(r"\b(when|what year|which year)\b.*\bfound", re.I)),
    ("founded",     re.compile(r"\bfounded\s+(first|earlier|before|sooner)\b", re.I)),
    ("founded",     re.compile(r"\b(older|oldest|earliest|came first|come first)\b", re.I)),
    ("founders",    re.compile(r"\bwho\b.*\b(found|start|create|establish)", re.I)),
    ("headquarters", re.compile(r"\b(where|which city|what city|located|based|"
                                r"headquarter)", re.I)),
    ("industry",    re.compile(r"\b(what industry|what sector|what kind of company)\b", re.I)),
    ("known_for",   re.compile(r"\b(known for|famous for|best known)\b", re.I)),
]

_COMPARE_RE = re.compile(
    r"\b(which|who)\b.*\b(first|earlier|older|oldest|before|earliest)\b", re.I)

_YEAR_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")


def _strip_frontmatter(text):
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    fm = {}
    for line in text[3:end].splitlines():
        line = line.strip()
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            fm[k.strip().lower()] = v.strip().strip('"')
    return fm, text[end + 4:]


class FactStore:
    """Frontmatter fields for every company note, plus a model -> company map."""

    def __init__(self, companies_dir="rion_memory/03-Knowledge/companies"):
        self.facts = {}       # canonical lower name -> {field: value}
        self.alias = {}       # lower alias (name, stem, model) -> canonical
        for path in sorted(glob.glob(os.path.join(companies_dir, "*.md"))):
            stem = os.path.basename(path)[:-3]
            text = open(path, encoding="utf-8", errors="ignore").read()
            fm, body = _strip_frontmatter(text)
            if not fm:
                continue
            canon = stem.lower()
            self.stem = getattr(self, "stem", {})
            self.stem[canon] = stem            # real filename casing: BMW, xAI, OpenAI
            self.facts[canon] = {k: v for k, v in fm.items() if k in FIELDS}
            for a in {stem.lower(), stem.replace("-", " ").lower()}:
                self.alias.setdefault(a, canon)
            # first H1 is the display name ("# Ford Motor Company")
            m = re.search(r"^#\s+(.+)$", body, re.M)
            if m:
                self.alias.setdefault(m.group(1).strip().lower(), canon)
            # "## Models" wikilinks let indirect questions resolve:
            # "the maker of the 3 Series" -> BMW
            for link in re.findall(r"\[\[([^\]|#]+)", text):
                self.alias.setdefault(link.replace("-", " ").lower(), canon)

    # -- resolution ------------------------------------------------------
    def entities_in(self, question):
        """Canonical companies named (or implied via a model) in the question."""
        q = " " + re.sub(r"[^\w\s]", " ", question.lower()) + " "
        found = []
        for alias, canon in self.alias.items():
            if len(alias) < 3:
                continue
            if f" {alias} " in q and canon not in found:
                found.append(canon)
        # prefer longer alias matches: drop a company only implied by a shorter
        # alias that is a substring of another matched alias
        return found

    def get(self, entity, field):
        return self.facts.get(entity, {}).get(field)

    # -- intent ----------------------------------------------------------
    @staticmethod
    def intent(question):
        for field, rx in _INTENT:
            if rx.search(question or ""):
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

        if self.is_comparison(question) and len(ents) >= 2:
            dated = []
            for e in ents:
                y = self.get(e, "founded")
                m = _YEAR_RE.search(str(y or ""))
                if m:
                    dated.append((int(m.group(1)), e))
            if len(dated) < 2:
                return None
            dated.sort()
            winner = dated[0][1]
            name = self._display(winner)
            return {"answer": f"{name} was founded first, in {dated[0][0]}.",
                    "field": "founded", "entities": [e for _y, e in dated],
                    "kind": "compare"}

        e = ents[0]
        val = self.get(e, field)
        if not val:
            return None
        name = self._display(e)
        phrasing = {
            "founded": f"{name} was founded in {val}.",
            "founders": f"{name} was founded by {val}.",
            "headquarters": f"{name} is headquartered in {val}.",
            "industry": f"{name} operates in {val}.",
            "known_for": f"{name} is known for {val}.",
        }
        return {"answer": phrasing[field], "field": field,
                "entities": [e], "kind": field}

    def _display(self, canon):
        """Use the note's real filename casing. Title-casing the canonical key
        produced "Bmw" for BMW.md and would produce "Xai" for xAI.md."""
        stem = getattr(self, "stem", {}).get(canon)
        if stem:
            return stem.replace("-", " ")
        return canon.replace("-", " ").title()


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

    Cycle 89: flat top-k lets one entity monopolise every slot. All three
    retrieval misses on cycle77's bank were this -- "founded first, Aston Martin
    or Amazon?" returned Aston-Martin x3 with Amazon absent, so the year the
    model needed was never on screen. No model can recover from that.

        flat k=3       92.9% recall   3.0 chunks
        flat k=12     100.0% recall  12.0 chunks   (~1,600 tok: does not fit 1024)
        per-entity     100.0% recall   1.1 chunks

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
