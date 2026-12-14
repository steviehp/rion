"""Lessons from past sessions (gem #31, the TokenEconomizer idea; ideas only, no code taken).

Reads the usage log (src/usage_log.py) and the rated answers (src/traces.py) and turns them into
a few plain tips: topics the vault keeps missing, tools Rion never calls, retries that rarely
help, and the slowest kind of answer. It only reports; it never changes a setting by itself.

Used by GET /api/lessons (Settings -> Data) and the morning summary.
"""
import re
import statistics
from collections import Counter, defaultdict

MIN_TURNS = 10          # below this there isn't enough to learn from

# Capitalised words that start questions or sentences, not topics.
_STOP = set("""what when where who whom whose why how which is are was were do does did can could
would should will tell give list name explain describe compare and or the a an of in on for to
i me my you your rion please hi hello hey thanks thank ok okay yes no""".split())
_TOKEN = re.compile(r"[^\W_][\w&'-]*|&|[^\w\s]")   # words, &, and punctuation (which ends a name)
_JOIN = ("of", "de", "&")


def topics(q: str) -> list[str]:
    """Capitalised names in a question: 'When was Mercedes Benz founded?' -> ['Mercedes Benz']."""
    runs, cur = [], []
    for tok in _TOKEN.findall(q or "") + [""]:   # "" closes the last run
        if tok[:1].isupper():                      # any capital, accented ones too ("École", "Škoda")
            cur.append(tok)
        elif cur and tok in _JOIN:
            cur.append(tok)
        else:
            if cur:
                runs.append(cur)
            cur = []
    out = []
    for words in runs:
        while words and words[0].lower() in _STOP:
            words.pop(0)
        while words and words[-1].lower() in _JOIN:
            words.pop()
        if words:
            t = " ".join(words).strip("'")
            if len(t) > 1 and t not in out:
                out.append(t)
    return out


def build(turns: list[dict], rated: list[dict] | None = None, model_tools: list[str] | None = None,
          days: int = 30) -> dict:
    """turns: usage_log.load(); rated: traces.load(); model_tools: 'server.tool' names Rion may call."""
    rated = rated or []
    n = len(turns)
    routes = Counter(t.get("route", "none") for t in turns)
    outcomes = Counter(t.get("outcome", "answered") for t in turns)
    secs = defaultdict(list)
    for t in turns:
        if isinstance(t.get("secs"), (int, float)):
            secs[t.get("route", "none")].append(float(t["secs"]))
    median = {r: round(statistics.median(v), 2) for r, v in secs.items() if v}
    prompt = _prompt_summary(turns)

    used = Counter(tool for t in turns for tool in t.get("tools") or [])
    never = sorted(set(model_tools or []) - set(used))

    web_retry = [t for t in turns if t.get("route") == "web-retry"]
    rescued = sum(t.get("outcome") == "answered" for t in web_retry)
    thought = sum(bool(t.get("thought_retry")) for t in turns)

    # topics the vault didn't cover: answered from the web, or not answered at all
    miss = defaultdict(list)
    for t in turns:
        if t.get("kind") == "chat" and (t.get("route") in ("web", "web-retry") or t.get("outcome") in ("refused", "empty")):
            for top in topics(t.get("q", "")):
                miss[top].append(t.get("q", ""))
    gaps = sorted(({"topic": k, "count": len(v), "examples": v[:3]} for k, v in miss.items() if len(v) >= 2),
                  key=lambda g: (-g["count"], g["topic"]))[:8]

    # the same window as the turns: an answer rated down a year ago isn't this month's lesson
    first = min((str(t.get("ts", "")) for t in turns), default="")
    down = [r for r in rated if r.get("rating", 0) < 0 and (not first or not r.get("ts") or str(r["ts"]) >= first[:10])]
    down_kinds = Counter(r.get("kind", "?") for r in down)

    tips = []
    if n < MIN_TURNS:
        tips.append(f"Only {n} chat turn{'s' if n != 1 else ''} in the last {days} days. "
                    f"Lessons start after {MIN_TURNS}.")
    else:
        for g in gaps[:3]:
            tips.append(f"Rion had to search the web or said it didn't know {g['count']} times about {g['topic']}. "
                        f"A vault note about {g['topic']} would make those answers instant and offline.")
        if len(web_retry) >= 5 and rescued / len(web_retry) < 0.25:
            tips.append(f"The web retry after \"I don't know\" rescued only {rescued} of {len(web_retry)} answers; "
                        f"most of that waiting was wasted.")
        if thought >= 3:
            tips.append(f"Thinking mode put its thoughts in place of the answer {thought} times and had to retry. "
                        f"Turning Think off for chat would save that time.")
        if never:
            shown = ", ".join(never[:5]) + (f" and {len(never) - 5} more" if len(never) > 5 else "")
            tips.append(f"Rion never called {len(never)} of its tools in {days} days ({shown}). "
                        f"Setting those servers to \"none\" in the MCP panel keeps the tool list short.")
        if len(median) >= 2:
            slow = max(median, key=median.get)
            overall = statistics.median([s for v in secs.values() for s in v])
            if median[slow] >= 2 * overall and len(secs[slow]) >= 3:
                tips.append(f"\"{slow}\" answers are the slowest: {median[slow]}s typically, against {overall:.1f}s overall.")
        if prompt["turns"] >= 3 and prompt["trimmed"] / prompt["turns"] >= 0.3:
            tips.append(f"{prompt['trimmed']} of {prompt['turns']} answers dropped older turns to fit the "
                        f"context. Long chats lose their start; a new chat keeps answers on topic.")
        refused = outcomes.get("refused", 0) + outcomes.get("empty", 0)
        if refused / n >= 0.3:
            tips.append(f"{refused} of {n} turns ended without an answer. The gaps list shows which topics to add notes for.")
    if len(down) >= 2:
        kinds = ", ".join(f"{c} {k}" for k, c in down_kinds.most_common())
        tips.append(f"You rated {len(down)} answers down ({kinds}). They stay out of training.")

    return {"days": days, "turns": n, "routes": dict(routes), "outcomes": dict(outcomes),
            "median_secs": median, "tools_used": dict(used), "tools_never_used": never,
            "web_retry": {"tries": len(web_retry), "rescued": rescued}, "thought_retries": thought,
            "gaps": gaps, "rated_down": len(down), "prompt": prompt, "tips": tips}


def _prompt_summary(turns: list[dict]) -> dict:
    """The prompt log (v0.29.0) summed up: typical prompt size and read time, the fullest context, and
    how many answers had to drop older turns. The baseline for gem #41."""
    ps = [t["prompt"] for t in turns if isinstance(t.get("prompt"), dict)]
    ps = [p for p in ps if all(isinstance(p.get(k), (int, float)) for k in ("tokens", "prefill_ms"))]
    if not ps:
        return {"turns": 0}
    return {"turns": len(ps),
            "median_tokens": round(statistics.median(p["tokens"] for p in ps)),
            "median_prefill_ms": round(statistics.median(p["prefill_ms"] for p in ps)),
            "max_fill": round(max(p["tokens"] / p["ctx"] if isinstance(p.get("ctx"), (int, float)) and p["ctx"] > 0
                                  else 0.0 for p in ps), 2),
            "trimmed": sum(1 for p in ps if p.get("dropped"))}


def load(days: int = 30, model_tools: list[str] | None = None) -> dict:
    from src import traces, usage_log
    return build(usage_log.load(days), traces.load(), model_tools, days)
