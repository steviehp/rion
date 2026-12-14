"""Long research reports ("deep" style): the outline, the evidence and the page around Rion's writing.

Ideas from Odysseus's deep research (AGPL; ideas only, no code): a planned outline, sources read in full,
a long cited page with the raw findings kept at the end. Odysseus lets a big model run the loop. The 500M
can't plan or write 8k tokens, so here code does the planning and picking, and Rion answers many small,
focused questions, each from the few sentences that bear on it:

    outline()        topic -> parts (aspects) -> 2-3 sub-questions each
    evidence()       the sentences of the topic's Wikipedia article (and web results) that answer a sub-question
    keep_supported() drop any sentence Rion wrote whose numbers aren't in what it read
    quotes(), timeline(), glance()   extractive parts: the sources' own words, never generated
    build_long_report()              the Markdown page and its source list

No model or network code here (rion_web drives those), so all of it is unit-testable.
"""
from __future__ import annotations

import re
from urllib.parse import quote

# (title, sub-question templates, Wikipedia heading words, web query words or None)
COMPANY_ASPECTS = [
    ("Overview", ["What is {e}?", "What does {e} make or sell?"], (), None),
    ("History", ["When was {e} founded, and by whom?", "How did {e} get started?",
                 "How did {e} grow over the years?"], ("history", "origin", "founding", "early", "background"), None),
    ("Products and what it's known for", ["What is {e} best known for?", "What are {e}'s main products?"],
     ("product", "model", "vehicle", "service", "brand", "technolog", "range", "lineup"), None),
    ("People and leadership", ["Who leads {e} today?", "Who are the key people in {e}'s history?"],
     ("leadership", "management", "people", "founder", "ownership", "executive", "governance"), None),
    ("Business and scale", ["Where is {e} based?", "How big is {e}?"],
     ("corporate", "operation", "finance", "business", "sales", "facilit", "subsidiar", "headquarter"), None),
    ("Recent news", ["What is {e} doing today?", "What is the latest news about {e}?"],
     ("recent", "present", "2020", "current", "future"), "news"),
    ("Challenges and controversies", ["What problems or controversies has {e} faced?"],
     ("controvers", "criticism", "legal", "lawsuit", "recall", "scandal", "issue", "dispute"), "controversy"),
    ("Competition", ["Who are {e}'s main competitors?"], ("competit", "market", "rival"), "competitors"),
    ("Legacy and influence", ["What impact has {e} had?"], ("legacy", "influence", "culture", "award", "recognition"), None),
]
GENERIC_ASPECTS = [
    ("Overview", ["What is {e}?", "Why does {e} matter?"], (), None),
    ("Origins and history", ["Where did {e} come from?", "How has {e} changed over time?"],
     ("history", "origin", "etymology", "background", "development", "early"), None),
    ("How it works", ["How does {e} work?", "What are the main parts of {e}?"],
     ("mechanism", "design", "principle", "operation", "structure", "technolog", "process", "description"), None),
    ("Key facts and figures", ["What are the key facts about {e}?"],
     ("statistic", "characteristic", "properties", "data", "size", "population", "economy"), None),
    ("Uses and impact", ["What is {e} used for?", "What impact has {e} had?"],
     ("use", "application", "impact", "reception", "legacy", "influence", "culture"), None),
    ("Debates and challenges", ["What are the problems or criticisms of {e}?"],
     ("controvers", "criticism", "risk", "issue", "debate", "problem", "safety"), "criticism"),
    ("Today and outlook", ["What is happening with {e} today?", "What is the future of {e}?"],
     ("recent", "present", "current", "future", "research", "outlook"), "latest"),
    ("Related topics", ["What is {e} related to?"], ("see also", "related", "comparison", "variant", "type"), None),
]
PARTS_BY_DEPTH = [4, 7, 9, 9]
_NEWS = ("Recent news", "Today and outlook")      # web results come before the article here          # the Detail setting (depth 1-4) -> parts per topic

_STOP = set("""a an the and or but of in on at to for from by with about into over as is are was were be been
being do does did has have had it its this that these those what which who whom whose when where why how
main key today latest over years get started make sell known best around their they there than then also
""".split())
_FILLER = set("""hey hi hello please tell me about explain describe give show teach research report write
find look up search web online info information on overview everything all you your i my know want need
like us can could would should what whats who how is are the a an of and""".split())
_REFUSAL = re.compile(r"\b(i don'?t know|i do not know|i couldn'?t find|i could not find|no information|"
                      r"not (?:mentioned|specified|stated) in|the (?:context|notes?) (?:do(?:es)? not|don'?t))\b", re.I)
_SNIPPET = re.compile(r"\.\.\.|…|\||^(?:read|keep up|click|subscribe|sign up)\b", re.I)   # copied search-result text
_LIST = re.compile(r"(?:^|[\s:])(?:1[.)]|-)\s+[A-Z]|\b(?:include|following|are|were):\s")
_PRONOUN = re.compile(r"(?:he|she|it|they|this|these|his|her|its|their)\b", re.I)
_FOUNDED = re.compile(r"\b(?:founded|established)\b[^.]{0,40}?\b(1[5-9]\d\d|20\d\d)\b", re.I)
MAX_KEEP = 3
_NUM = re.compile(r"\b\d[\d,.]*\b")
_YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9'\-]*", (text or "").lower()) if w not in _STOP and len(w) > 1]


def subject_of(question: str) -> str:
    """The thing a non-entity question is about: "Tell me about solid-state batteries" -> "solid-state batteries"."""
    kept = [w for w in re.findall(r"[\w'\-]+", question) if w.lower() not in _FILLER]
    return " ".join(kept).strip() or question.strip()


def outline(topics: list[tuple[str, str]], depth: int) -> list[dict]:
    """[(name, kind)] with kind "company" or "topic" -> one section per (topic, aspect)."""
    n = PARTS_BY_DEPTH[min(max(int(depth), 1), len(PARTS_BY_DEPTH)) - 1]
    out = []
    for name, kind in topics:
        aspects = COMPANY_ASPECTS if kind == "company" else GENERIC_ASPECTS
        for title, qs, keys, web in aspects[:n]:
            out.append({"group": name, "title": title, "qs": [q.format(e=name) for q in qs], "keys": keys,
                        "web": f"{name} {web}" if web else None, "kind": kind, "mode": "deep"})
    return out


# ---- the article ----------------------------------------------------------------------------------
_HEAD = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.M)
_SKIP_HEADS = ("see also", "references", "notes", "further reading", "external links", "bibliography",
               "sources", "citations", "footnotes")


_PRON = re.compile(r"\s*\((?:[^()]|\([^()]*\))*?(?:;|listen|pronounced|\[)(?:[^()]|\([^()]*\))*\)")


def split_article(text: str, title: str = "") -> list[tuple[str, str]]:
    """Plain-text article -> [(heading, body)]; the lead is ("", body). Reference-type sections are dropped.
    The plain-text export drops the bolded name from the first sentence ("(; Italian: ...) is an Italian
    ..."): the pronunciation is removed and the title put back."""
    text = _PRON.sub("", text or "")
    lead = text.lstrip()
    if title and re.match(r"(?:is|was|are|were)\b", lead):
        text = f"{title} {lead}"
    parts, last, head = [], 0, ""
    for m in _HEAD.finditer(text or ""):
        parts.append((head, text[last:m.start()].strip()))
        head, last = m.group(2).strip(), m.end()
    parts.append((head, (text or "")[last:].strip()))
    return [(h, b) for h, b in parts if b and not any(h.lower().startswith(s) for s in _SKIP_HEADS)]


_CITATION = re.compile(r"^[A-Z][\w'\-]+, [A-Z][\w.'\-]+(?: [A-Z][\w.'\-]+)*[,.] [\"“]|\(\w{3}(?:/\w{3})? \d{4}\): \d|\bpp?\. \d+")


def sentences(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n+", text or ""):
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", para.strip()):
            s = " ".join(s.split())
            if 40 <= len(s) <= 400 and s[-1:] in ".!?\"”)" and not _CITATION.search(s):
                out.append(s)
    return out


def sections_for(parts: list[tuple[str, str]], keys) -> list[tuple[str, str]]:
    """The article sections whose heading matches the aspect; the lead for an aspect with no keys."""
    if not keys:
        return [p for p in parts if p[0] == ""]
    return [p for p in parts if p[0] and any(k in p[0].lower() for k in keys)]


def pick(cands: list[str], query: str, n: int, topic: str = "", skip: set | None = None) -> list[str]:
    """The n sentences that share the most query words (topic words count less), in source order."""
    q = set(words(query)) - set(words(topic))
    tw = set(words(topic))
    bar = 0.5 if q else 0.25                         # "What is X?": only the topic's own words to go on
    scored = []
    for i, s in enumerate(cands):
        if skip and s in skip:
            continue
        w = set(words(s))
        score = len(q & w) + 0.3 * len(tw & w) - 0.001 * i
        if score > bar:
            scored.append((score, i, s))
    best = sorted(scored, reverse=True)[:n]
    return [s for _, _, s in sorted(best, key=lambda x: x[1])]


def evidence(sec: dict, q: str, article: dict | None, web: list[dict], max_chars: int = 1300) -> str:
    """What Rion reads for one sub-question: the best matching article sentences (this aspect's sections
    first, then the whole article), then the web results' snippets."""
    text = []
    if article:
        parts = split_article(article["text"], article.get("title", ""))
        own = [s for _, b in sections_for(parts, sec["keys"]) for s in sentences(b)]
        allsent = [s for _, b in parts for s in sentences(b)]
        chosen = (own[:4] if not sec["keys"] else pick(own, q, 5, sec["group"])) if own else []
        if len(chosen) < 4:
            chosen += pick(allsent, q, 5 - len(chosen), sec["group"], skip=set(chosen))
        text += chosen
    snips = [r["content"] for r in web or []]        # no site name: the 500M copies it into the answer
    text = (snips + text) if sec.get("web") and sec["title"] in _NEWS else (text + snips)
    out, used = [], 0
    for t in text:
        if used + len(t) > max_chars:
            continue                                 # one long snippet mustn't crowd out the short ones after it
        out.append(t)
        used += len(t) + 1
    if not out and text:                             # nothing fits whole: the first, cut at a word
        out = [text[0][:max_chars].rsplit(" ", 1)[0]]
    return "\n".join(out)


# ---- Rion's writing -------------------------------------------------------------------------------
def keep_supported(answer: str, context: str, seen: list, topic: str = "", founded: str | None = None,
                   first: bool = True) -> list[str]:
    """Rion's sentences worth keeping, at most MAX_KEEP per answer (the 500M drifts the longer it goes):
    - not a refusal, a copied search snippet, a fragment, or the start of a list (it stops there);
    - not a near-repeat of anything already in the report (`seen`: word sets shared by the whole report);
    - grounded: every number appears in what Rion read, and most of its other words do too;
    - no founding year that contradicts the article's (`founded`);
    - a part's first sentence doesn't open with a pronoun ("He served ..." with no one named).
    `first`: nothing has been kept for this part yet."""
    ctx = (context or "").replace(",", "")
    have = set(words(ctx))
    stems = {w[:5] for w in have}
    tw = set(words(topic))
    text = " ".join((answer or "").split())
    m = _LIST.search(text)
    if m:                                            # "... include: 1. ..." -- the list is where it drifts
        text = text[:m.start()]
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        s = s.strip()
        s = s[:1].upper() + s[1:]
        if len(out) >= MAX_KEEP:
            break
        if (len(s.split()) < 5 or _REFUSAL.search(s) or _SNIPPET.search(s) or s.count(" - ") >= 2
                or not s[:1].isalnum() or s.rstrip().endswith(":")):
            continue
        if (first and not out) and _PRONOUN.match(s):
            continue
        w = set(words(s))
        own = w - tw
        if len(own) < 3 or any(len(own & o) / len(own | o) >= 0.5 for o in seen):   # topic words don't count
            continue
        if any(n.replace(",", "").rstrip(".") not in ctx for n in _NUM.findall(s)):
            continue
        if sum(1 for x in own if x in have or x[:5] in stems) < 0.7 * len(own):
            continue
        if founded:
            y = _FOUNDED.search(s)
            if y and y.group(1) != founded:
                continue
        seen.append(own)
        out.append(s if s[-1] in ".!?" else s + ".")
    return out


# list-type questions: a bare phrase answer ("pacemakers, RFIDs, wearables") becomes a sentence
_FRAMES = [(re.compile(r"^What is (.+) used for\?$"), "Uses of {e} include {a}."),
           (re.compile(r"^What are the main parts of (.+)\?$"), "The main parts of {e} are {a}."),
           (re.compile(r"^Who are (.+)'s main competitors\?$"), "{e}'s main competitors include {a}."),
           (re.compile(r"^What are (.+)'s main products\?$"), "{e}'s main products include {a}."),
           (re.compile(r"^What is (.+) best known for\?$"), "{e} is best known for {a}."),
           (re.compile(r"^Who are the key people in (.+)'s history\?$"), "Key people in {e}'s history include {a}."),
           (re.compile(r"^What does (.+) make or sell\?$"), "{e} makes {a}."),
           (re.compile(r"^What is (.+) related to\?$"), "{e} is related to {a}.")]


def framed(question: str, answer: str) -> str:
    """A short answer without a verb, to a list-type question, put into a sentence; anything else as is."""
    a = " ".join((answer or "").split()).rstrip(".")
    if not a or len(a.split()) > 12 or re.search(r"\b(is|are|was|were|has|have|include[sd]?|makes?|uses?)\b", a, re.I):
        return answer
    for rx, tmpl in _FRAMES:
        m = rx.match(question.strip())
        if m:
            return tmpl.format(e=m.group(1), a=a[:1].lower() + a[1:] if not a[:2].isupper() else a)
    return answer


def _similar(a: str, others) -> bool:
    w = set(words(a))
    return any(len(w & set(words(o))) / max(1, len(w | set(words(o)))) >= 0.5 for o in others)


def quotes(sec: dict, article: dict | None, n: int = 3, skip: set | None = None) -> list[str]:
    """The source's own sentences for this aspect (shown under "From the sources"). `skip`: everything
    already on the page (Rion's text and earlier quotes); near-copies of it are left out. Picked quotes
    are added to `skip`."""
    if not article:
        return []
    skip = skip if skip is not None else set()
    parts = split_article(article["text"], article.get("title", ""))
    own = [s for _, b in sections_for(parts, sec["keys"]) for s in sentences(b)]
    if not sec["keys"]:                              # the Overview: the article's own opening
        pool = own
    else:
        pool = pick(own or [s for _, b in parts for s in sentences(b)],
                    " ".join(sec["qs"]) + " " + sec["title"], n * 3, sec["group"])
    out = []
    for x in pool:
        if len(out) >= n:
            break
        if x not in skip and not _similar(x, skip):
            out.append(x)
            skip.add(x)
    return out


def timeline(article: dict | None, n: int = 14) -> list[tuple[int, str]]:
    """Dated sentences from the article, one per year, earliest first."""
    if not article:
        return []
    by_year: dict[int, str] = {}
    for _, body in split_article(article["text"], article.get("title", "")):
        for s in sentences(body):
            m = _YEAR.search(s[:80])                 # the year near the start: the sentence is about it
            if m and int(m.group(1)) not in by_year and len(s) <= 260:
                by_year[int(m.group(1))] = s
    years = sorted(by_year)
    if len(years) > n:                               # spread the picks over the whole span
        step = len(years) / n
        years = [years[int(i * step)] for i in range(n)]
    return [(y, by_year[y]) for y in years]


_GLANCE = [
    ("Founded", re.compile(r"\b(?i:founded|established|formed|incorporated)\b[^.]{0,60}?\b(1[5-9]\d\d|20\d\d)\b")),
    ("Founder", re.compile(r"\b(?i:founded)\b[^.]{0,40}?\bby ((?:[A-Z][\w.\-]+(?:\s|,\s|\sand\s)?){1,6})")),
    ("Headquarters", re.compile(r"\b(?:headquartered|based|headquarters (?:is|are) located) in ((?:[A-Z][\w\-]+(?:,?\s)?){1,4})")),
]


def glance(article: dict | None) -> list[tuple[str, str]]:
    """A few facts the article states plainly (founded, founder, headquarters), plus its first sentence."""
    if not article:
        return []
    parts = split_article(article["text"], article.get("title", ""))
    rows = []
    first = sentences(parts[0][1]) if parts and parts[0][0] == "" else []
    if first:
        rows.append(("In one line", first[0]))
    text = " ".join(article["text"].split())[:20000]
    for label, rx in _GLANCE:
        m = rx.search(text)
        if m:
            rows.append((label, m.group(1).strip(" ,.")))
    return rows


# ---- the page -------------------------------------------------------------------------------------
def _md_text(t: str) -> str:
    """Link text from a web page or Wikipedia title: one line, no brackets that would end the link."""
    return re.sub(r"([\[\]])", r"\\\1", " ".join(str(t or "").split()))


def _md_url(u: str) -> str:
    """A URL safe inside (...): spaces and unbalanced brackets ("Ford_(company") would cut the link short."""
    return str(u or "").strip().replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def _key(src: dict) -> str:
    return src.get("file") or src.get("url") or ""


def _link(src: dict) -> str:
    if src.get("file"):
        return "note:" + quote(src["file"], safe="/")
    return _md_url(src.get("url", ""))


def build_long_report(question: str, sections: list[dict], summary: str | None, s: dict, title_of, when: str,
                      articles: dict, web: dict) -> tuple[str, list[dict]]:
    """The long Markdown page and its ordered source list.

    sections: outline() entries filled with "text" (Rion), "quotes", "sources" ([{"file"} | {"url", "title"}]).
    articles: topic -> Wikipedia article (or None); web: topic -> [web results] (shown as excerpts)."""
    order: list[dict] = []
    seen: dict[str, int] = {}

    def num(src: dict) -> int:
        k = _key(src)
        if k not in seen:
            order.append(src)
            seen[k] = len(order)
        return seen[k]

    def title(src: dict) -> str:
        return title_of(src["file"]) if src.get("file") else (src.get("title") or src.get("url", ""))

    def cite(srcs: list[dict]) -> str:
        out, done = [], set()
        for src in srcs:
            k = _key(src)
            if not k or k in done:
                continue
            done.add(k)
            n = num(src)
            label = str(n) if s.get("citations") != "names" else _md_text(title(src))
            out.append(f"[{label}]({_link(src)})" if src.get("file") else f"[\\[{label}\\]]({_link(src)})")
        return (" " + "".join(out)) if out else ""

    groups = list(dict.fromkeys(x["group"] for x in sections))
    lines = [f"# {question}", ""]
    meta = f"> Researched by Rion · {when} · {len(groups)} topic{'s' if len(groups) != 1 else ''} · {len(sections)} parts"
    lines += [meta + " · SOURCES_PLACEHOLDER", ""]
    if summary:
        lines += ["## Key findings", "", summary, ""]
    lines += ["## Contents", ""]
    for g in groups:
        parts = [x["title"] for x in sections if x["group"] == g] + (["Timeline"] if timeline(articles.get(g)) else [])
        if len(groups) > 1:
            lines.append(f"- **{g}**: " + " · ".join(parts))
        else:
            lines += [f"- {p}" for p in parts]
    lines.append("")
    for g in groups:
        art = articles.get(g)
        if len(groups) > 1:
            lines += [f"## {g}", ""]
        rows = glance(art)
        if rows:
            lines += ["| At a glance | |", "|---|---|"]
            lines += [f"| {k} | {v.replace('|', '/')} |" for k, v in rows]
            lines += ["", f"_From [{_md_text(art['title'])} on Wikipedia]({_md_url(art['url'])})._", ""]
        h = "###" if len(groups) > 1 else "##"
        for sec in (x for x in sections if x["group"] == g):
            lines += [f"{h} {sec['title']}", ""]
            body = (sec.get("text") or "").strip()
            lines.append((body + cite(sec.get("sources", []))) if body else "_Rion had nothing it could stand behind here._")
            lines.append("")
            if sec.get("quotes") and art:
                lines += ["**From the sources**", ""]
                lines += [f"- “{q}”{cite([{'url': art['url'], 'title': art['title'] + ' (Wikipedia)'}])}"
                          for q in sec["quotes"]]
                lines.append("")
        events = timeline(art)
        if events:
            lines += [f"{h} Timeline", ""] + [f"- **{y}**: {t}" for y, t in events] + [""]
    if order:
        lines += ["## Sources", ""]
        for i, src in enumerate(order, 1):
            if src.get("file"):
                folder = src["file"].rsplit("/", 1)[0] if "/" in src["file"] else "notes"
                lines.append(f"{i}. [{_md_text(title(src))}]({_link(src)}) · your notes, {folder}")
            else:
                host = re.sub(r"^www\.", "", src["url"].split("/")[2]) if src["url"].count("/") >= 2 else ""
                lines.append(f"{i}. [{_md_text(title(src))}]({_md_url(src['url'])}) · {host}")
        lines.append("")
    excerpts = [r for g in groups for r in web.get(g, [])]
    if excerpts:
        lines += ["## Collected findings", "", "What the web searches returned, as found (not checked by Rion).", ""]
        for r in excerpts:
            c = r["content"]
            snippet = c if len(c) <= 400 else c[:400].rsplit(" ", 1)[0] + "…"
            lines += [f"**[{_md_text(r['title'])}]({_md_url(r['url'])})**", "", snippet, ""]
    md = "\n".join(lines)
    n_words = len(re.findall(r"[A-Za-z]{2,}", md))
    md = md.replace("SOURCES_PLACEHOLDER", f"{len(order)} sources · about {round(n_words, -1):,} words", 1)
    srcs = [{"n": i, "file": x.get("file"), "url": x.get("url"), "title": title(x)} for i, x in enumerate(order, 1)]
    return md, srcs
