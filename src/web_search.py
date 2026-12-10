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
# Forums, social and fan-fiction sites: a small model repeats whatever is on top, and these are where
# made-up answers live ("capital of Mars" -> a worldbuilding subreddit's "Arestopolis").
SKIP_DOMAINS = ("reddit.com", "quora.com", "fandom.com", "pinterest.com", "tiktok.com", "facebook.com", "x.com",
                "twitter.com", "instagram.com", "youtube.com", "medium.com", "worldbuilding.stackexchange.com")
# Reference sites go first when they're in the results.
PREFER_DOMAINS = ("wikipedia.org", "britannica.com", "wikidata.org", "gov", "edu", "reuters.com", "apnews.com",
                  "bbc.com", "bbc.co.uk")


def _on(url_or_host: str, domains) -> bool:
    """Whole-domain match: "x.com" matches x.com and www.x.com, never netflix.com."""
    host = domain(url_or_host) if "://" in url_or_host else url_or_host
    return any(host == d or host.endswith("." + d) for d in domains)


def search(query: str, n: int = 5, timeout: float = TIMEOUT) -> list[dict]:
    """-> [{"title", "url", "content", "engines"}], best first. Raises RuntimeError when SearXNG
    can't be reached (so the caller can say so instead of silently answering from nothing)."""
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
    out.sort(key=lambda r: not _on(r["url"], PREFER_DOMAINS))   # stable: keeps rank otherwise
    return out[:n]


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
        block = f"# {r['title']} ({domain(r['url'])})\n{r['content']}"
        if used + len(block) > max_chars:
            room = max_chars - used
            if room > 200:
                parts.append(block[:room].rsplit(" ", 1)[0] + " ...")
            break
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)
