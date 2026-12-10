"""
mouth.py -- the Mouth (project-manager front-end): rules-based, deterministic, NO model.

Parses a raw, messy user turn into a clean structured "ticket" the Stomach (500M) can act on, plus a
`route` telling the orchestrator which path to take. Intent by keyword/regex; parameters by
deterministic extraction. Reliable by construction -- the PM's whole job is to be bulletproof, which a
tiny generative model is not (it would hallucinate JSON and fumble copying entity names, the same
operand-copy failure calc hit).

    ticket = parse("write a python function to check if a number is prime, with type hints")
    -> {"intent":"generate_code","route":"code","language":"python",
        "task":"check if a number is prime","flags":["type_hints"], "raw":..., "clean":...}

Routes: smalltalk | calc | code | create | web | shell | rag (default for questions) | chat.
Escalation path (later): if intent ever needs to be learned, swap the intent step for an embedding
nearest-class (reuse the MiniLM already loaded for RAG) or a LoRA intent adapter -- slots stay
deterministic regardless.
"""
import re

from src import self_knowledge

try:
    from src.text_normalizer import normalize as _normalize
except Exception:                                  # standalone / no-dep fallback
    def _normalize(s):
        return re.sub(r"\s+", " ", (s or "")).strip()

# ---------------------------------------------------------------------------
# trigger vocab
# ---------------------------------------------------------------------------
_GREET = {"hi", "hello", "hey", "yo", "sup", "good morning", "good evening", "good afternoon",
          "good night", "whats up", "what's up", "thanks", "thank you", "ty", "ok", "okay", "k",
          "bye", "goodbye", "cya", "nice", "cool", "lol", "np", "no problem"}

_MATH_RE = re.compile(
    r"\d\s*[-+*/^]\s*\d|\d\s*[x×]\s*\d|"
    r"\b(plus|minus|times|divided by|multiplied by|squared|cubed|square root|sqrt|modulo|"
    r"to the power)\b", re.I)
_QUESTION_RE = re.compile(
    r"^\s*(who|what|whats|what's|when|where|which|how|why|whose|is|are|was|were|does|do|did|"
    r"can|could|will|would|should)\b|\?\s*$", re.I)

# Requests phrased as commands are questions too ("tell me about lego", "explain transformers"):
# before this they fell through to open chat, so nothing was retrieved or looked up.
_REQUEST_RE = re.compile(
    r"^\s*(?:(?:great|ok|okay|cool|nice|alright|right|so|and|now|also|next|then|thanks|perfect)[\s,!.]+)*"
    r"(?:(?:please|pls|can you|could you|would you)\s+)?"
    r"(tell me|explain|describe|define|summari[sz]e|give me|show me|teach me|walk me through|"
    r"what about|how about|i (?:want|need|would like|'d like) to (?:know|learn)|i wonder|"
    r"(?:any )?(?:info|information|details|facts) (?:on|about)|look into)\b", re.I)

# Chit-chat questions to Rion itself: smalltalk, not facts to look up.
_CHAT_Q = re.compile(
    r"^\s*(?:and\s+)?(?:how are (?:you|u|things)|how(?:'s| is) it going|how have you been|how do you do|"
    r"what(?:'s| is) up|wh?at'?s good|how(?:'s| is) your day|you (?:good|ok|okay|alright)|are you (?:ok|okay|good|there)|"
    r"how are you doing|how you doing|hru)\b[\s?!.]*$", re.I)

# Thanks/acknowledgements with a few more words ("thanks, that was helpful!", "got it, makes sense").
_ACK = re.compile(r"^\s*(?:that(?:'s| was| is)? (?:helpful|great|perfect|awesome|useful|it|enough|all)|that helps|"
                  r"got it|makes sense|sounds good|perfect|awesome|great|amazing|nice|all good|no worries|you rock|"
                  r"good (?:job|answer|stuff)|well done|i see|understood|appreciate it)\b[\s!.,]*(?:thanks?|thank you)?[\s!.]*$", re.I)

# Words that may follow a greeting without making it more than a greeting ("hey rion", "thanks man").
_GREET_TAIL = {"", "rion", "there", "man", "dude", "bro", "buddy", "friend", "again", "so much", "a lot",
               "lots", "all", "everyone", "you", "to you", "too", "very much", "bye"}

_CREATE_KW = re.compile(r"\b(write|create|make|draft|generate|compose|build|put together)\b", re.I)
_CODE_KW = re.compile(r"\b(code|function|func|script|program|class|method|algorithm|regex|snippet|app)\b", re.I)
_DOC_KW = re.compile(r"\b(profile|note|notes|document|doc|article|page|report|summary|essay|post|bio|"
                     r"write-?up|entry)\b", re.I)
_WEB_KW = re.compile(r"\b(research|look up|search (?:the )?(?:web|online|internet)|google|latest|"
                     r"current|recent news|find online|on the web)\b", re.I)
_SHELL_KW = re.compile(r"\b(list|show|find|grep|search|open|read|count)\b.{0,20}\b"
                       r"(files?|notes?|vault|folder|directory|dir)\b", re.I)

_LANGS = ["python", "javascript", "typescript", "java", "kotlin", "swift", "c\\+\\+", "c#", "rust",
          "go", "golang", "ruby", "php", "bash", "shell", "sql", "html", "css", "r"]
_LANG_CANON = {"c\\+\\+": "c++", "c#": "c#", "golang": "go"}

_CODE_FLAGS = {
    "type_hints": r"\btype[ -]?hints?\b|\btyped\b",
    "lru_cache":  r"\blru[ _-]?cache\b|\bmemoi[sz]",
    "comments":   r"\bcomments?\b|\bdocstrings?\b|\bcommented\b",
    "tests":      r"\b(unit )?tests?\b|\btested\b",
    "async":      r"\basync\b|\basynchronous\b",
    "recursive":  r"\brecursi(ve|on)\b",
}

_FILLER = re.compile(
    r"\b(please|pls|plz|if you (don'?t mind|can|could)|for me|can you|could you|would you|"
    r"i (dont|don'?t) know how to|hey|yo|oh and|also,? make sure( it has)?|just|maybe|"
    r"i was wondering if you could|i need you to|i want you to)\b", re.I)


def _strip_filler(s):
    return re.sub(r"\s+", " ", _FILLER.sub("", s)).strip(" ,.?!")


def _clip(s):
    """Cut a slot value at the first sentence/clause boundary so trailing requests don't leak in."""
    return re.split(r"[?.!,;]|\boh\b|\band make\b|\bwith (?:type|an?|comments|tests)\b", s, maxsplit=1)[0].strip()


def _language(low):
    for pat in _LANGS:
        if re.search(r"\b" + pat + r"\b", low):
            return _LANG_CANON.get(pat, pat.replace("\\", ""))
    return None


def _code_task(low):
    m = re.search(r"\b(?:function|func|script|program|code|method|class|app|that|to)\b\s+"
                  r"(?:to |that |which |for )?(.+)", low)
    return _strip_filler(_clip(m.group(1))) if m else None


def _subject(clean, low):
    # The operative "about X" usually comes LAST, after the request verb, e.g.
    # "i dont know how to write about a ferrari, can you write about the laferrari" -> laferrari.
    # Prefer about/on/regarding; fall back to "of".
    span = None
    for kw in (r"\b(?:about|on|regarding)\s+", r"\bof\s+"):
        starts = [mm.end() for mm in re.finditer(kw, low)]
        if starts:
            span = _strip_filler(_clip(low[starts[-1]:]))
            break
    if not span:
        return None
    span = re.sub(r"^(the|a|an)\s+", "", span)                # drop leading article
    idx = clean.lower().find(span)                            # recover original casing
    return clean[idx:idx + len(span)] if idx != -1 else span


def _entities(clean, vocab):
    """Match query tokens against a supplied vault vocabulary (file/folder stems). Deterministic, lenient:
    a name matches if a single-token name appears, or >=2 of a multi-token name's significant parts do
    (so 'porsche 911' matches Porsche-911-Premium-2020 without needing the trim/year)."""
    if not vocab:
        return []
    low = clean.lower()
    hits = []
    for name in vocab:
        parts = [p for p in re.split(r"[^a-z0-9]+", name.lower()) if len(p) > 2]
        if not parts:
            continue
        present = sum(p in low for p in parts)
        if (len(parts) == 1 and present == 1) or present >= 2:
            hits.append((present, name))
    return [n for _, n in sorted(hits, reverse=True)][:3]


# Conversation-meta questions ("what was the first company I asked about?") -- answered by the
# memory tier in RULES, not the 500M: asking the weakest component to introspect over a one-line
# summary is a job for a dict lookup (same philosophy as the calc route). Conservative triggers:
# needs a conversation verb or an explicit my-first/last-question form.
# Comparison-of-precedence questions ("which was founded first, X or Y?"): the measured regime
# where the 500M's parametric knowledge BEATS retrieval (a retrieved chunk distracts it).
_COMPARE_RE = re.compile(
    r"\bwhich\b[^?]*\b(founded|established|created|started|launched|released|came)\b[^?]*"
    r"\b(first|earlier|earliest|later|latest|last)\b"
    r"|\b(founded|established|created|started|launched|released)\b[^?]*\b(before|after)\b", re.I)

_RECALL_RE = re.compile(
    r"\b(first|last|previous|earlier)\b[^?]*\b(ask(ed)?|talk(ed)? about|discuss(ed)?|mention(ed)?)\b"
    r"|\b(ask(ed)?|talk(ed)? about|discuss(ed)?|mention(ed)?)\b[^?]*\b(first|last|previous|earlier)\b"
    r"|\bwhat (have|did) (we|i) (talk(ed)? about|discuss(ed)?|ask(ed)?)\b"
    r"|\bwhat was (my|the) (first|last|previous) (question|topic)\b", re.I)


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def parse(raw, vocab=None, compare_gate=False):
    """Raw user turn -> structured ticket. `vocab` (optional) is the vault's name list for entity match.
    compare_gate: enable the Cycle-80 comparison->parametric gate (opt-in since 2026-07-05: three
    live serving failures — contaminated year, refusal, hallucinated founder — against evidence
    measured only in the old cycle76/77 prompt format; re-enable after serving-format proof)."""
    clean = _normalize(raw or "")
    low = clean.lower().strip()
    base = {"raw": raw, "clean": clean}
    bare = low.strip(" .!?")

    # 1. greeting / acknowledgement: only when nothing but a greeting is there. "hey who founded ikea"
    #    used to count (short + starts with a greeting); now the greeting is stripped and the rest is routed.
    lead = next((g for g in sorted(_GREET, key=len, reverse=True)
                 if re.match(r"\b" + re.escape(g) + r"\b", bare)), None)
    tail = bare[len(lead):].strip(" ,.!?") if lead is not None else None
    if bare in _GREET or _CHAT_Q.match(bare) or _ACK.match(bare) or (
            tail is not None and (tail in _GREET_TAIL or _CHAT_Q.match(tail) or _ACK.match(tail))):
        return {**base, "intent": "smalltalk", "route": "smalltalk"}
    if lead is not None:                 # "thanks, tell me about bmw" -> route "tell me about bmw"
        rest = bare[len(lead):].strip(" ,.!?")
        while True:                      # "ok thanks, ..." -> strip every leading greeting
            nxt = next((g for g in sorted(_GREET, key=len, reverse=True)
                        if re.match(r"\b" + re.escape(g) + r"\b", rest)), None)
            if nxt is None:
                break
            rest = rest[len(nxt):].strip(" ,.!?")
        low = rest + ("?" if low.rstrip().endswith("?") else "")

    # 1b. questions about Rion itself ("what are you?", "can you search the web?") -> answered from the
    #     About Rion block, never the web: the web knows nothing about this Rion
    if self_knowledge.is_about_me(low):
        return {**base, "intent": "about_me", "route": "rag", "about_me": True, "search_query": "Rion"}

    # 2. arithmetic -> calc tool (the skill parses the expression)
    if _MATH_RE.search(low):
        return {**base, "intent": "calculate", "route": "calc", "expression": clean}

    # 3. code generation
    if _CODE_KW.search(low) and _CREATE_KW.search(low):
        return {**base, "intent": "generate_code", "route": "code",
                "language": _language(low), "task": _code_task(low),
                "flags": sorted(k for k, p in _CODE_FLAGS.items() if re.search(p, low))}

    # 4. document / note creation
    if _CREATE_KW.search(low) and (_DOC_KW.search(low) or re.search(r"\b(about|on|regarding)\b", low)):
        return {**base, "intent": "create_document", "route": "create",
                "subject": _subject(clean, low), "template": None}

    # 5. live web research
    if _WEB_KW.search(low):
        return {**base, "intent": "research", "route": "web", "query": clean}

    # 6. vault / shell command
    if _SHELL_KW.search(low):
        return {**base, "intent": "command", "route": "shell", "query": clean}

    # 6b. conversation recall -> the memory tier answers in rules; no model, no retrieval
    if _RECALL_RE.search(low):
        which = ("first" if re.search(r"\bfirst\b", low)
                 else "last" if re.search(r"\b(last|previous|earlier)\b", low) else "all")
        return {**base, "intent": "recall_conversation", "route": "recall", "which": which}

    # 6c. retrieve-or-not gate v1 (Cycle 80): comparison-of-precedence questions are answered
    # PARAMETRICALLY -- Cycle 77+80 showed retrieval actively hurts here (A 6/6, B 3/6; s1 AUC
    # 0.939 on hard) and the rules gate hits the oracle (92.5%) on the saved rows. Conservative:
    # only the precedence pattern, which is the only comparison kind measured.
    if compare_gate and _COMPARE_RE.search(low):
        ents = _entities(clean, vocab)
        return {**base, "intent": "answer_question", "route": "rag", "entities": ents,
                "retrieve": False}

    # 7. default: a question (or names a known entity) -> RAG; otherwise open chat
    ents = _entities(clean, vocab)
    if _QUESTION_RE.search(low) or _REQUEST_RE.search(low) or ents:
        return {**base, "intent": "answer_question", "route": "rag", "entities": ents}
    return {**base, "intent": "chat", "route": "smalltalk"}


# ---------------------------------------------------------------------------
# Unified Mouth (the single input-digestion front door)
# ---------------------------------------------------------------------------
class Mouth:
    """The Mouth: routes the turn (intent + params, via `parse`) AND extracts vault entities + a cleaned
    search query (via the n-gram KeywordFilteringMouth). One input-digester; the CEO/dispatcher
    (`route_dispatch`) consumes its ticket. The bare `parse()` function stays for vault-free / unit-test
    use; this class is the production front door."""

    def __init__(self, vault_dir="rion_memory"):
        from src.keyword_mouth import KeywordFilteringMouth     # the n-gram vault-entity extractor
        self._kw = KeywordFilteringMouth(vault_dir)

    def parse(self, raw, compare_gate=False):
        ticket = parse(raw, self._kw.vocabulary, compare_gate=compare_gate)   # rules-based routing
        # for routes that hit the vault/web, enrich with the richer entity + cleaned-query extraction
        if ticket["route"] in ("rag", "create", "web"):
            kept, _dropped = self._kw.extract_keywords(ticket["clean"])
            ticket["entities"] = kept
            ticket["search_query"] = " ".join(kept) if kept else ticket["clean"]
        return ticket
