"""Web search through Rion's own SearXNG (docker container `rion-searxng`, http://127.0.0.1:8892).

SearXNG asks several search engines and returns JSON; nothing needs an API key. Results are turned
into a Context block shaped like vault notes (a heading, then text), the shape the 500M was trained on.
Set RION_SEARX_URL to use another instance.
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request

SEARX_URL = os.environ.get("RION_SEARX_URL", "http://127.0.0.1:8892")
TIMEOUT = 8.0
# Sites whose search snippets are rarely text worth reading (video, pins, photos). Forums such as Reddit
# are NOT skipped: they're often right, so they go through the same cross-check as everyone else.
SKIP_DOMAINS = ("pinterest.com", "tiktok.com", "instagram.com", "youtube.com", "facebook.com")
# Reference sites win ties in the cross-check.
PREFER_DOMAINS = ("wikipedia.org", "britannica.com", "wikidata.org", "gov", "edu", "reuters.com", "apnews.com",
                  "bbc.com", "bbc.co.uk")


def _on(url_or_host: str, domains) -> bool:
    """Whole-domain match: "x.com" matches x.com and www.x.com, never netflix.com."""
    host = domain(url_or_host) if "://" in url_or_host else url_or_host
    return any(host == d or host.endswith("." + d) for d in domains)


def search(query: str, n: int = 5, timeout: float = TIMEOUT, pool: int = 12) -> list[dict]:
    """-> [{"title", "url", "content", "engines", "support"}], best first, cross-checked (see
    `cross_check`). Raises RuntimeError when SearXNG can't be reached (so the caller can say so
    instead of silently answering from nothing)."""
    q = " ".join(query.split())[:300]
    if not q:
        return []
    url = f"{SEARX_URL}/search?" + urllib.parse.urlencode({"q": q, "format": "json", "language": "en"})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rion"}), timeout=timeout) as r:
            data = json.load(r)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"web search is unavailable ({e})") from None
    out, seen = [], set()
    for res in data.get("results", []):
        content = _clean(res.get("content") or "")
        link = res.get("url") or ""
        if not content or link in seen or _on(link, SKIP_DOMAINS):
            continue
        seen.add(link)
        out.append({"title": _clean(res.get("title") or link), "url": link, "content": content,
                    "engines": res.get("engines", [])})
        if len(out) >= pool:
            break
    return cross_check(out, q)[:n]


# Capitalised words that are not claims ("The", "In", month names, ...).
_NOT_CLAIM = set("""the a an in on at of and or but for to from by with this that these those it its is was are
were be has have had he she they we you i his her their our your its as after before during when where which
who what why how there here also however today yesterday january february march april may june july august
september october november december monday tuesday wednesday thursday friday saturday sunday learn read see
find get discover explore about home news official history overview wikipedia britannica map""".split())


def claims(text: str, query: str) -> set[str]:
    """The checkable bits of a snippet: years/numbers and names, minus words from the question."""
    qwords = set(re.findall(r"[a-z0-9]+", query.lower()))
    nums = set(re.findall(r"\b\d{3,4}\b", text))
    names = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z\-]{2,}\b", text)}
    names = {w for w in names if w not in _NOT_CLAIM and w not in qwords}
    return {c for c in nums | names if c not in qwords}


def cross_check(results: list[dict], query: str) -> list[dict]:
    """Rank results by how many OTHER websites back up what they say, so one site on its own -- a
    Reddit post, a fan wiki, a typo -- can't decide the answer. Each claim (a year or a name) counts the
    distinct other domains whose snippets contain it; a result's support is the share of its claims
    that at least one other domain confirms. When most results agree on something, results with
    nothing confirmed are dropped. Reference sites (Wikipedia, Britannica, .gov ...) win ties."""
    if not results:
        return []
    doms = [domain(r["url"]) for r in results]
    texts = [(r["title"] + " " + r["content"]).lower() for r in results]
    for i, r in enumerate(results):
        cs = claims(r["title"] + " " + r["content"], query)
        backed = sum(1 for c in cs if any(doms[j] != doms[i] and re.search(r"\b" + re.escape(c) + r"\b", texts[j])
                                          for j in range(len(results))))
        r["support"] = round(backed / len(cs), 2) if cs else 0.0
    agreed = sum(r["support"] > 0 for r in results)
    if agreed >= 3:                                    # a consensus exists: lone claims don't get a say
        results = [r for r in results if r["support"] > 0]
    return sorted(results, key=lambda r: (-r["support"], not _on(r["url"], PREFER_DOMAINS)))


MIN_AGREEMENT = 0.5      # below this, the best result's claims aren't confirmed by other sites: don't answer


def agreement(results: list[dict]) -> float:
    """How well the best result is backed up by other websites (0-1). Lego/IKEA/Super Bowl: 0.9-1.0;
    "capital of Mars" (each fan wiki/novel names a different one): 0.33."""
    return max((r.get("support", 0.0) for r in results), default=0.0)


def _clean(t: str) -> str:
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"^(?:[A-Z][a-z]{2} \d{1,2}, \d{4}|\d+ (?:minutes?|hours?|days?) ago) \.\.\. ", "", t)  # date prefixes
    return " ".join(t.split())


def domain(url: str) -> str:
    host = urllib.parse.urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def to_context(results: list[dict], max_chars: int = 1800) -> str:
    """Web results as note-shaped Context text, within max_chars."""
    parts, used = [], 0
    for r in results:
        block = f"# {r['title']}\n{r['content']}"     # no site name: the 500M copies it as the answer
        if used + len(block) > max_chars:
            room = max_chars - used
            if room > 200:
                parts.append(block[:room].rsplit(" ", 1)[0] + " ...")
            break
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)
