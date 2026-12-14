"""Web search through Rion's own SearXNG (docker container `rion-searxng`, http://127.0.0.1:8892).

SearXNG asks several search engines and returns JSON; nothing needs an API key. Results are turned
into a Context block shaped like vault notes (a heading, then text), the shape the 500M was trained on.
Set RION_SEARX_URL to use another instance.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

SEARX_URL = os.environ.get("RION_SEARX_URL", "http://127.0.0.1:8892")
TIMEOUT = 8.0
MIN_GAP_S = float(os.environ.get("RION_SEARCH_GAP_S", "1.0"))   # at least this long between searches
CACHE_TTL_S = 7 * 86400                     # a reference answer ("who founded IKEA") is good for a week
CACHE_TTL_NEWS_S = 1800                     # "latest / today / price" questions: half an hour
CACHE_DIR = os.environ.get("RION_WEB_CACHE", str(Path(__file__).resolve().parent.parent / "data" / "cache" / "web"))
COOLDOWN_S = 300                            # leave SearXNG alone this long after its engines block us
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_AGENT = "rion/0.14 (local personal assistant; low volume)"   # Wikipedia asks for a descriptive agent
# Why: search engines rate-limit one IP that searches fast (2026-12-10: DuckDuckGo CAPTCHAs and Google
# "too many requests" after a few hundred test searches). Rion never tries to get around a block; it slows down.
_lock = threading.Lock()
_last = 0.0
_cache: dict[str, tuple[float, list[dict]]] = {}
_cool_until = 0.0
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


def _get_json(url: str, timeout: float, agent: str = "rion") -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": agent}), timeout=timeout) as r:
        return json.load(r)


def _searxng(q: str, timeout: float) -> tuple[list[dict], list[str]]:
    """Raw SearXNG results and the engines it says are down. Raises OSError/ValueError on failure."""
    url = f"{SEARX_URL}/search?" + urllib.parse.urlencode({"q": q, "format": "json", "language": "en"})
    data = _get_json(url, timeout)
    return data.get("results", []), [u[0] for u in data.get("unresponsive_engines", [])]


_WIKI_FILLER = set("""hey hi hello yo ok okay so please pls tell me about explain describe give show teach what whats
what's who whos who's when where which why how is was are were did does do the a an can could would you your i
my know want need like to of me us info information on in""".split())


def wikipedia(q: str, n: int = 4, timeout: float = TIMEOUT) -> list[dict]:
    """Wikipedia's own search API: no key, and it doesn't CAPTCHA a low-volume client. The fallback when
    SearXNG's scraped engines are blocked. Returns the opening sentences of the top articles."""
    # Wikipedia's search wants every word to match: "tell me about Bugatti" finds nothing, "Bugatti" does
    words = [w for w in re.findall(r"[\w'\-]+", q) if w.lower() not in _WIKI_FILLER]
    q = " ".join(words) or q
    url = WIKI_API + "?" + urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": q, "gsrlimit": n, "prop": "extracts",
        "exintro": 1, "explaintext": 1, "exsentences": 4, "format": "json", "utf8": 1})
    try:
        pages = (_get_json(url, timeout, WIKI_AGENT).get("query") or {}).get("pages") or {}
    except (OSError, ValueError, AttributeError):
        return []
    out = []
    for pg in sorted(pages.values(), key=lambda p: p.get("index", 99)):
        text = " ".join((pg.get("extract") or "").split())
        if text:
            title = pg.get("title", "")
            out.append({"title": f"{title} - Wikipedia", "content": text[:600], "engines": ["wikipedia-api"],
                        "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))})
    return out


ARTICLE_MAX = 60_000                          # chars of one article kept for a research report


def wikipedia_article(topic: str, timeout: float = TIMEOUT) -> dict | None:
    """The whole plain-text Wikipedia article for a topic (research reports): {"title", "url", "text"},
    with "== Heading ==" lines between sections. Cached on disk for a week. None when nothing matches."""
    key = "article:" + " ".join(topic.lower().split())
    hit = _cache_get(key, CACHE_TTL_S)
    if hit is not None:
        return hit[0] if hit else None
    top = wikipedia(topic, n=1, timeout=timeout)
    if not top:
        return None
    title = top[0]["title"].removesuffix(" - Wikipedia")
    url = WIKI_API + "?" + urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1, "titles": title, "redirects": 1,
        "format": "json", "utf8": 1})
    try:
        pages = (_get_json(url, timeout, WIKI_AGENT).get("query") or {}).get("pages") or {}
    except (OSError, ValueError, AttributeError):
        return None
    page = next(iter(pages.values()), {}) if pages else {}
    text = (page.get("extract") or "").strip()
    if not text:
        return None
    name = page.get("title", title)
    art = {"title": name, "text": text[:ARTICLE_MAX],
           "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(name.replace(" ", "_"))}
    _cache_put(key, [art])
    return art


def _ttl(q: str) -> float:
    from src import lookup_gate                    # local import: lookup_gate must not depend on this module
    return CACHE_TTL_NEWS_S if lookup_gate.is_time_sensitive(q) else CACHE_TTL_S


def _cache_file(key: str) -> Path | None:
    return Path(CACHE_DIR) / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".json") if CACHE_DIR else None


def _cache_get(key: str, ttl: float) -> list[dict] | None:
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return [dict(r) for r in hit[1]]
    f = _cache_file(key)
    try:
        d = json.loads(f.read_text()) if f and f.exists() else None
    except (OSError, ValueError):
        d = None
    if not (isinstance(d, dict) and isinstance(d.get("t"), (int, float)) and isinstance(d.get("results"), list)):
        d = None                                  # a cache file from an older version, or hand-edited
    if d and time.time() - d["t"] < ttl:
        _cache[key] = (d["t"], d["results"])
        return [dict(r) for r in d["results"]]
    return None


def _cache_put(key: str, results: list[dict]) -> None:
    now = time.time()
    _cache[key] = (now, [dict(r) for r in results])
    if len(_cache) > 500:
        _cache.pop(next(iter(_cache)))
    f = _cache_file(key)
    if f:
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"t": now, "q": key, "results": results}))
        except OSError:
            pass                                      # no disk cache is fine; the memory one still works


def search(query: str, n: int = 5, timeout: float = TIMEOUT, pool: int = 12) -> list[dict]:
    """-> [{"title", "url", "content", "engines", "support"}], best first, cross-checked (see `cross_check`).

    Order: cache (30 min for news-type questions, 7 days otherwise; survives restarts) -> SearXNG -> Wikipedia's
    API when SearXNG gives fewer than 3 results. After SearXNG comes back nearly empty with engines blocked, it's
    left alone for COOLDOWN_S (asking a blocked engine again only extends the block). Raises RuntimeError
    when nothing can be reached, so the caller can say so instead of answering from nothing."""
    global _last, _cool_until
    q = " ".join(query.split())[:300]
    if not q:
        return []
    key = q.lower()
    hit = _cache_get(key, _ttl(q))
    if hit is not None:
        return hit[:n]
    raw, failed = [], None
    with _lock:                                   # one search at a time, MIN_GAP_S apart
        if time.time() >= _cool_until:
            wait = _last + MIN_GAP_S - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                raw, down = _searxng(q, timeout)
                if len(raw) < 3 and down:
                    _cool_until = time.time() + COOLDOWN_S
            except (OSError, ValueError) as e:
                failed = e
            finally:
                _last = time.time()
    out, seen = [], set()
    for res in raw:
        content = _clean(res.get("content") or "")
        link = res.get("url") or ""
        if not content or link in seen or _on(link, SKIP_DOMAINS) or not link.lower().startswith(("https://", "http://")) or not domain(link):
            continue
        seen.add(link)
        out.append({"title": _clean(res.get("title") or link), "url": link, "content": content,
                    "engines": res.get("engines", [])})
        if len(out) >= pool:
            break
    if len(out) < 3:
        out += [r for r in wikipedia(q, timeout=timeout) if r["url"] not in seen]
    if not out and failed is not None:
        raise RuntimeError(f"web search is unavailable ({failed})")
    ranked = cross_check(out, q)
    if ranked and agreement(ranked) >= MIN_AGREEMENT:      # never cache junk (a broken engine's results)
        _cache_put(key, ranked)
    return ranked[:n]


def health(timeout: float = 15.0) -> dict:
    """{"ok", "results", "down": [engine, ...]} from one test search (bypasses the cache)."""
    url = f"{SEARX_URL}/search?" + urllib.parse.urlencode({"q": "wikipedia", "format": "json"})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rion"}), timeout=timeout) as r:
            d = json.load(r)
    except (OSError, ValueError) as e:
        return {"ok": False, "results": 0, "down": [], "error": str(e)}
    down = [u[0] for u in d.get("unresponsive_engines", [])]
    return {"ok": len(d.get("results", [])) >= 5, "results": len(d.get("results", [])), "down": down}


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
    # who "said" it: the website, except that separate Wikipedia articles are written separately and count apart
    # (when SearXNG is blocked, Wikipedia's API is the only source and could never confirm anything otherwise)
    doms = [r["url"].split("#")[0] if _on(r["url"], ("wikipedia.org",)) else domain(r["url"]) for r in results]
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
