"""date_tool.py -- date and time questions answered from the clock, like calc (v0.28.0).

Before this, "what's the date today?" went to the web (lookup_gate marks "today" as time-sensitive) and
"what day is it?", "how many days until Christmas?" or "how old is Ford?" went to the notes, so the 500M
guessed a date it can't know. The clock knows; the arithmetic is exact. Same contract as calc and the
fact tool: answer(question) returns a sentence, or None when the question isn't one of these shapes,
and then the turn goes on exactly as before.

  today / time / year / month       "what's the date?", "what day is it?", "what time is it?"
  weekday of a date                 "what day of the week is January 1 2027?", "what day is Christmas?"
  days until / since / between      "how many days until March 3?", "days since 12/1/2026"
  years ago                         "how many years ago was 1903?"
  how old is <company>              needs `founded(question) -> (name, year) | None` (the fact store)

Kept narrow on purpose: "what day did WW2 end?", "what time does the store open?" and "how many days
until the launch?" are not clock questions and return None.
"""
from __future__ import annotations

import re
from datetime import date, datetime

MONTHS = {m[:3]: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}

# fixed-date holidays: name in the question -> (month, day, how to say it). Longer names first.
HOLIDAYS = [
    (r"christmas eve", 12, 24, "Christmas Eve"),
    (r"new year'?s eve", 12, 31, "New Year's Eve"),
    (r"christmas(?: day)?|xmas", 12, 25, "Christmas"),
    (r"new year'?s(?: day)?|the new year", 1, 1, "New Year's Day"),
    (r"halloween", 10, 31, "Halloween"),
    (r"valentine'?s(?: day)?", 2, 14, "Valentine's Day"),
    (r"(?:the )?(?:4th|fourth) of july|july (?:4th|fourth)|independence day", 7, 4, "Independence Day"),
]

_MON = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE_PATTERNS = [
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),                                        # 2027-01-01
    re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b"),                                   # 1/1/2027 (US order)
    re.compile(rf"\b{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b"),          # January 1, 2027
    re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}(?:,?\s+(\d{{4}}))?\b"),   # 1st of January
]


def _fmt(d: date) -> str:
    return f"{d:%B} {d.day}, {d.year}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _year_for(mo: int, dd: int, today: date, future: bool | None) -> int:
    """A date without a year: this year's, or next year's when counting forward and it has passed."""
    y = today.year
    if future and date(y, mo, dd) < today:
        y += 1
    return y


def find_dates(text: str, today: date, future: bool | None = None) -> list[tuple[int, int, date | None, str]]:
    """[(start, end, date or None, holiday name or "")] for each date in the text, in order. None marks
    something shaped like a date that isn't one ("February 30"). Overlapping matches count once."""
    t = text.lower()
    found = []
    for rx, mo, dd, name in HOLIDAYS:
        for hit in re.finditer(rf"\b(?:{rx})\b", t):
            found.append((hit.start(), hit.end(), date(_year_for(mo, dd, today, future), mo, dd), name))
    for i, rx in enumerate(_DATE_PATTERNS):
        for hit in rx.finditer(t):
            g = hit.groups()
            try:
                if i == 0:
                    y, mo, dd = int(g[0]), int(g[1]), int(g[2])
                elif i == 1:
                    mo, dd, y = int(g[0]), int(g[1]), int(g[2]) if g[2] else None
                elif i == 2:
                    mo, dd, y = MONTHS[g[0][:3]], int(g[1]), int(g[2]) if g[2] else None
                else:
                    dd, mo, y = int(g[0]), MONTHS[g[1][:3]], int(g[2]) if g[2] else None
                d = date(y if y is not None else _year_for(mo, dd, today, future), mo, dd)
            except (ValueError, KeyError):
                d = None
            found.append((hit.start(), hit.end(), d, ""))
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out, end = [], -1
    for s, e, d, name in found:
        if s < end:
            continue                          # inside a longer match already taken
        out.append((s, e, d, name))
        end = e
    return out


def _only_date(text: str, today: date, future: bool | None = None):
    """The one date the text is made of ("christmas", "march 3", "christmas this year"), else None:
    "the launch", "the meeting", two dates, or a date that doesn't exist."""
    found = find_dates(text, today, future)
    if len(found) != 1 or found[0][2] is None:
        return None
    s, e, d, name = found[0]
    rest = (text[:s] + " " + text[e:]).lower()
    rest = re.sub(r"\b(?:this year|next year|this coming|the|day|of the week|on|fall|falls|land|lands)\b", " ", rest)
    if re.search(r"[a-z0-9]", rest):
        return None
    return d, name


_TODAY = re.compile(r"^(?:what(?:'s| is)? (?:the |today'?s )?date(?: today| is it| today is)?|"
                    r"what day is (?:it|today)(?: today)?|today'?s date|what(?:'s| is) today(?:'s date)?)$")
_TIME = re.compile(r"^(?:what(?:'s| is)? the (?:current )?time(?: now| right now)?|"
                   r"what time is it(?: now| right now)?|current time|time now|what time it is)$")
_YEAR = re.compile(r"^what year is it(?: now)?$")
_MONTH = re.compile(r"^what month is it(?: now)?$")
_WEEKDAY = re.compile(r"^what day (?:of the week )?(?:is|was|will be|does|did) (.+)$")
_UNTIL = re.compile(r"^(?:how many )?days (?:are )?(?:left )?(?:until|till|til|to|before) (.+)$")
_SINCE = re.compile(r"^(?:how many )?days (?:since|after) (.+)$|^how many days ago (?:was|is) (.+)$")
_BETWEEN = re.compile(r"^(?:how many )?days (?:between|from) (.+?) (?:and|to|until) (.+)$")
_YEARS_AGO = re.compile(r"^(?:how many years ago (?:was|is)|how long ago (?:was|is)) (\d{4})$")
_HOW_OLD = re.compile(r"^how old is (.+)$")


def _clean(q: str) -> str:
    q = " ".join((q or "").lower().replace("’", "'").split())
    q = re.sub(r"^(?:hey|hi|ok|okay|so|rion)[,!. ]+", "", q)
    q = re.sub(r"^(?:can you tell me|do you know|tell me|please tell me)\s+", "", q)
    return q.rstrip(" ?!.")


def answer(question: str, now: datetime | None = None, founded=None) -> str | None:
    """A sentence answering a clock or calendar question, or None (not one of these: ask the model)."""
    now = now or datetime.now()
    today = now.date()
    q = _clean(question)
    if not q:
        return None
    day_line = f"{today:%A}, {_fmt(today)}"
    if _TODAY.match(q):
        return f"Today is {day_line}."
    if _TIME.match(q):
        return f"It's {now:%I:%M %p}".replace("It's 0", "It's ") + f" on {day_line}."
    if _YEAR.match(q):
        return f"It's {today.year}."
    if _MONTH.match(q):
        return f"It's {today:%B} {today.year}."

    m = _WEEKDAY.match(q)
    if m:
        hit = _only_date(m.group(1), today)
        if not hit:
            return None
        d = hit[0]
        return f"{_fmt(d)} {'was' if d < today else 'is'} a {d:%A}."

    m = _BETWEEN.match(q)
    if m:
        a, b = _only_date(m.group(1), today), _only_date(m.group(2), today)
        if not (a and b):
            return None
        return f"{_plural(abs((b[0] - a[0]).days), 'day')} between {_fmt(a[0])} and {_fmt(b[0])}."

    m = _UNTIL.match(q)
    if m:
        hit = _only_date(m.group(1), today, future=True)
        if not hit:
            return None
        d, name = hit
        n = (d - today).days
        if n == 0:
            return "That's today."
        if n < 0:
            return f"{_fmt(d)} was {_plural(-n, 'day')} ago."
        return (f"{_plural(n, 'day')} until {name} ({d:%A}, {_fmt(d)})." if name
                else f"{_plural(n, 'day')} until {_fmt(d)} (a {d:%A}).")

    m = _SINCE.match(q)
    if m:
        hit = _only_date(m.group(1) or m.group(2), today, future=False)
        if not hit:
            return None
        n = (today - hit[0]).days
        if n < 0:
            return f"{_fmt(hit[0])} is {_plural(-n, 'day')} from now."
        return f"{_plural(n, 'day')} since {_fmt(hit[0])}."

    m = _YEARS_AGO.match(q)
    if m:
        y = int(m.group(1))
        n = today.year - y
        return f"{y} is {_plural(-n, 'year')} from now." if n < 0 else f"{y} was {_plural(n, 'year')} ago."

    m = _HOW_OLD.match(q)
    if m and founded is not None:
        hit = founded(question)
        if not hit:
            return None
        name, year = hit
        n = today.year - int(year)
        return None if n < 0 else f"{name} was founded in {year}, so it's about {_plural(n, 'year')} old."
    return None


def founded_from(store):
    """`founded` for answer(), over a FactStore: the one company a "how old is X" question names, and
    the year from its note. None when it names none, several, or the note has no founding year."""
    from src.fact_lookup import _norm

    def founded(question):
        ents = store.entities_in(question)
        if len(ents) != 1:
            return None
        m = _HOW_OLD.match(_clean(question))
        subj = re.sub(r"^the ", "", _norm(m.group(1))) if m else ""
        # the company's own name only (tiers 1, 2, 6: file name, heading, short name). Not "the CEO of Ford",
        # and not a product the note links to ("ChatGPT", "Mustang" are tier 3-5 aliases of their maker).
        if store.alias.get(subj) != ents[0] or store.tier.get(subj) not in (1, 2, 6):
            return None
        m = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", str(store.get(ents[0], "founded") or ""))
        if not m:
            return None
        return store.display.get(ents[0]) or ents[0], int(m.group(1))
    return founded
