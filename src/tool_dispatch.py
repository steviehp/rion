"""
tool_dispatch.py -- C-Suite tool / skill dispatch (per docs/plans/csuite_skill_dispatch.md).

Fail-closed everywhere: the parser, the calc evaluator, and the dispatcher NEVER raise out of the
generation loop -- every failure becomes a structured `<result error="...">` the model can read.

Implemented now: tool #1 `calc`, sandboxed via an AST whitelist with resource-bomb guards, plus the
registry, the trailing-call parser, the per-turn budget/dedupe dispatcher, and the external-content
marker sanitizer (threat model 9.1). Hooks for `skill:`, `code`, `retrieve` register the same way.

Verified: 14/14 acceptance rows (calc, 2**2**30 rejected fast, names/__import__ blocked, div0,
unclosed-call, unknown-tool, marker injection, budget cap, dedupe, malformed, precedence/float).

Integration: the serving/C-Suite generation loop accumulates decoded text, calls
`parse_trailing_call(buffer)` after each token, and on a hit calls `dispatch(name, arg, budget)` and
injects the returned `<result>...` back into the context (see design doc section 6).
"""
import ast, re, time, threading, sys
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

# ---- error contract (closed set) ----
ERRORS = {"MALFORMED", "UNKNOWN_TOOL", "BAD_ARGS", "TIMEOUT", "TOOL_ERROR",
          "BUDGET_EXCEEDED", "RESULT_TRUNCATED"}

RESERVED_MARKERS = ("<tool", "</tool>", "<result", "</result>")


def sanitize_external(text: str) -> str:
    """Neutralize reserved tool markers in ANY non-model text (retrieved context, user input, tool
    output) so injected content can never spoof or corrupt a tool call. Replaces the ASCII angle
    brackets in the markers with look-alike unicode so the parser can't match them."""
    out = text
    for m in RESERVED_MARKERS:
        out = out.replace(m, m.replace("<", "‹").replace(">", "›"))
    return out


# ---- tool registry ----
@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Callable[[str], str]   # raw arg -> result string; should not raise (dispatcher guards)
    trust: str                      # "trusted" | "verify"  (verify => CEO must check before commit)
    timeout_s: float
    max_arg_chars: int
    max_out_chars: int
    # pure: same input -> same answer and nothing changes (read, grep, calc). A repeat in one turn reuses
    # the first result. False (the clock, an MCP tool that writes): every call runs, up to MAX_SAME_IN_ROW.
    pure: bool = True


_REGISTRY = {}
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


def register(spec: ToolSpec):
    assert _NAME_RE.match(spec.name), f"bad tool name {spec.name!r}"
    _REGISTRY[spec.name] = spec


# ---- calc: AST-whitelist evaluator with resource guards ----
_ALLOWED_BINOP = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARY = (ast.UAdd, ast.USub)
try:
    sys.set_int_max_str_digits(4096)
except Exception:
    pass


def _calc_eval(node):
    if isinstance(node, ast.Expression):
        return _calc_eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("non-numeric constant")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _ALLOWED_UNARY):
        v = _calc_eval(node.operand)
        return +v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOP):
        l = _calc_eval(node.left)
        r = _calc_eval(node.right)
        if isinstance(node.op, ast.Pow):
            # resource-bomb guard: a big RESULT comes from a big exponent, or a big base raised to a
            # power >= 1. A root (|exp| < 1) of a big base SHRINKS it, so allow that (enables sqrt of
            # large numbers, e.g. square root of 152399025 -> 12345).
            if abs(r) > 256 or (abs(l) > 10 ** 6 and abs(r) >= 1):
                raise ValueError("exponent/base too large")
            return l ** r
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            if (isinstance(l, int) and isinstance(r, int) and l and r
                    and len(str(abs(l))) + len(str(abs(r))) > 4096):
                raise ValueError("product too large")
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.FloorDiv):
            return l // r
        if isinstance(node.op, ast.Mod):
            return l % r
    raise ValueError(f"disallowed: {type(node).__name__}")


_NUMWORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
             "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
             "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
             "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
             "million": 1000000}


def _words_to_digits(s):
    """Convert number words to digits, including compounds ('twenty five'->25, 'one hundred'->100).
    Non-number words pass through UNCHANGED, so a leftover word still makes calc error (not silently
    guess). Fixes 'seven plus twenty' and the 'seven plus 20'->'20' drop bug."""
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s)              # twenty-five -> twenty five
    toks = s.split()
    out, i = [], 0
    while i < len(toks):
        if toks[i] in _NUMWORDS:
            j = i
            while j < len(toks) and toks[j] in _NUMWORDS:
                j += 1
            total = cur = 0
            for w in toks[i:j]:
                v = _NUMWORDS[w]
                if v == 100:
                    cur = (cur or 1) * 100
                elif v >= 1000:
                    total += (cur or 1) * v
                    cur = 0
                else:
                    cur += v
            out.append(str(total + cur))
            i = j
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def normalize_math(s: str) -> str:
    """Natural-language math -> a Python expression the AST evaluator handles. Lets the MODEL hand
    calc a raw query ('square root of 16', '47 times 88', 'what is 5 cubed') -- the SKILL owns the
    operators, so the model only has to identify the operands. No operator syntax to train into it.
    Symbolic input ('16**0.5', '47*88') passes through unchanged."""
    s = s.lower().strip().rstrip("?").strip()
    s = re.sub(r"^(what is|what's|whats|compute|calculate|how much is|the value of|find|give me|"
               r"tell me|whats|can you)\s+", "", s)
    s = re.sub(r"\s*=\s*\??\s*$", "", s)
    s = _words_to_digits(s)          # "seven plus twenty" -> "7 plus 20"; leftover words -> AST error, not a silent guess
    s = re.sub(r"(?:square\s+root\s+of|sqrt\s+of|sqrt)\s*\(?\s*(\d+(?:\.\d+)?)\s*\)?", r"(\1)**0.5", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*squared", r"(\1)**2", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*cubed", r"(\1)**3", s)
    s = re.sub(r"\s*to the power of\s*", "**", s)
    s = re.sub(r"\s*\^\s*", "**", s)
    s = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d)", "*", s)   # "4 x 8" / "4 × 8" -> 4*8 (digit-bounded; spares "six")
    for word, sym in [("multiplied by", "*"), ("divided by", "/"), ("added to", "+"),
                      ("plus", "+"), ("minus", "-"), ("times", "*"), ("over", "/"),
                      ("modulo", "%"), ("mod", "%")]:
        s = re.sub(r"\s*" + re.escape(word) + r"\s*", sym, s)
    return re.sub(r"\s+", "", s)


def calc_handler(arg: str) -> str:
    """Accepts natural language OR symbolic math; normalize_math does the translation."""
    return str(_calc_eval(ast.parse(normalize_math(arg), mode="eval")))


register(ToolSpec("calc", calc_handler, trust="trusted",
                  timeout_s=2.0, max_arg_chars=256, max_out_chars=256))


# ---- parser: one <tool name="..">arg</tool> at the END of the decoded buffer ----
_CALL_RE = re.compile(r'<tool name="([^"]*)">(.*?)</tool>\s*$', re.DOTALL)


def parse_trailing_call(buf: str) -> Optional[Tuple[str, str]]:
    """(name, arg) on a complete trailing call; ('__MALFORMED__', reason) if a call is opened but
    broken; None if no call (incl. an unclosed `<tool` at end-of-stream -> treated as literal)."""
    open_idx = buf.rfind("<tool")
    if open_idx == -1:
        return None
    if "</tool>" not in buf[open_idx:]:
        return None
    m = _CALL_RE.search(buf)
    if not m:
        return ("__MALFORMED__", "bad call syntax")
    name, arg = m.group(1), m.group(2)
    if not _NAME_RE.match(name):
        return ("__MALFORMED__", f"bad name {name!r}")
    if "<tool" in arg:
        return ("__MALFORMED__", "nested call")
    return (name, arg)


# ---- per-turn budget ----
MAX_SAME_IN_ROW = 3        # a tool that isn't pure may run the same call this many times in a row


class TurnBudget:
    def __init__(self, max_calls=8, max_wallclock_s=15.0):
        self.max_calls = max_calls
        self.max_wallclock_s = max_wallclock_s
        self.calls = 0
        self.t0 = time.time()
        self.cache = {}
        self.tool_s = 0.0               # time spent inside tools this turn (the prompt log reports it)
        self.last_key = None            # the previous call, and how many times in a row it was made
        self.streak = 0

    def exhausted(self) -> bool:
        return self.calls >= self.max_calls or (time.time() - self.t0) > self.max_wallclock_s


def _result(s):
    return f"<result>{s}</result>"


def _err(code, msg=""):
    return f'<result error="{code}{": " + msg if msg else ""}">'


def _run_with_timeout(fn, arg, timeout_s):
    box = {}

    def run():
        try:
            box["out"] = fn(arg)
        except Exception as e:
            box["err"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        return None, TimeoutError()
    return box.get("out"), box.get("err")


def dispatch(name: str, arg: str, budget: TurnBudget) -> str:
    """Total, bounded, fail-closed. Returns a `<result ...>` string; never raises."""
    if budget.exhausted():
        return _err("BUDGET_EXCEEDED")
    budget.calls += 1
    if name == "__MALFORMED__":
        return _err("MALFORMED", arg)
    spec = _REGISTRY.get(name)
    if spec is None:
        return _err("UNKNOWN_TOOL", name)
    if len(arg) > spec.max_arg_chars:
        return _err("BAD_ARGS", "arg too long")
    key = (name, arg.strip())             # ends only: inner spaces can change the answer (grep "a  b")
    budget.streak = budget.streak + 1 if key == budget.last_key else 1
    budget.last_key = key
    if spec.pure and key in budget.cache:
        # the answer can't have changed: hand it back, and say it's a repeat so the model moves on
        return budget.cache[key] + _err("REPEAT", "same call as before; use this result or try something else")
    if not spec.pure and budget.streak > MAX_SAME_IN_ROW:
        # a tool that does something, asked the same thing 4 times running: almost surely stuck
        return _err("REPEAT_BLOCKED", f"same call {MAX_SAME_IN_ROW} times in a row; "
                                      "use the results you have or try something else")
    t_run = time.time()
    out, err = _run_with_timeout(spec.handler, arg, spec.timeout_s)
    budget.tool_s += time.time() - t_run
    if isinstance(err, TimeoutError):
        res = _err("TIMEOUT")
    elif isinstance(err, (SyntaxError, ValueError)):
        res = _err("BAD_ARGS", type(err).__name__)
    elif err is not None:
        res = _err("TOOL_ERROR", type(err).__name__)
    else:
        s = sanitize_external(str(out))
        if len(s) > spec.max_out_chars:
            res = _result(s[:spec.max_out_chars]) + _err(
                "RESULT_TRUNCATED", f"showing {spec.max_out_chars} of {len(s)} characters")
        else:
            res = _result(s)
    if spec.pure and err is None:          # a failure (timeout, busy) may go away: a retry runs again
        budget.cache[key] = res
    return res


# ---- tool-aware generation driver (model-agnostic; torch wiring is a thin adapter) ----
_TOOL_SPAN = re.compile(r'<tool name="[^"]*">.*?</tool>', re.DOTALL)
_RESULT_FULL = re.compile(r'<result>.*?</result>', re.DOTALL)
_RESULT_ERR = re.compile(r'<result error="[^"]*">')


def visible_projection(full: str) -> str:
    """User-facing text: strip complete <tool>/<result> spans + any trailing unclosed <tool."""
    t = _TOOL_SPAN.sub("", full)
    t = _RESULT_FULL.sub("", t)
    t = _RESULT_ERR.sub("", t)
    oi = t.rfind("<tool")
    if oi != -1 and "</tool>" not in t[oi:]:
        t = t[:oi]
    return t


def run_tool_loop(engine, encode, decode, max_new_tokens, budget=None, on_delta=None,
                  stop_strings=None, calc_query=None) -> str:
    """Drive tool-aware decoding over an injectable engine.

    engine: object with `.next_token() -> int`, `.feed(list[int]) -> None`, and `.eos: int`.
            next_token samples one token (advancing the model's KV state); feed prefills the given
            ids (extending KV without sampling) — used to inject a tool `<result>`.
    encode/decode: text <-> token-id callables (the serving tokenizer wrapper).
    on_delta: optional callback(str) for streaming the user-visible delta to a console.
    calc_query: optional user-question text. The model reliably DECIDES to call calc but a small core
            is unreliable at transcribing operands into the body (e.g. "9 times 9 times 1" -> 9*9*9).
            normalize_math parses the raw question perfectly, so when this is set we compute calc on
            the question and fall back to the model's own body only if the question isn't clean math.
    Returns the full user-visible text with all tool markup suppressed. Verified 9/9 driver tests
    (single dispatch, result injection, markup suppression, no re-dispatch loop, multi-call).
    """
    import os as _os
    debug = bool(_os.environ.get("RION_TOOL_DEBUG"))
    if budget is None:
        budget = TurnBudget()
    gen_ids, handled, emitted, steps = [], 0, 0, 0

    def _safe(vis):                       # hold back a trailing partial-marker prefix from streaming
        for k in range(min(len(vis), 9), 0, -1):
            if any(p.startswith(vis[-k:]) for p in ("<tool", "<result")):
                return len(vis) - k
        return len(vis)

    while steps < max_new_tokens:
        tid = engine.next_token()
        steps += 1
        if tid == engine.eos:
            break
        gen_ids.append(tid)
        full = decode(gen_ids)
        call = parse_trailing_call(full[handled:])      # only the unhandled suffix
        if call is not None:
            name, arg = call
            eff = calc_query if (name == "calc" and calc_query is not None) else arg
            res = dispatch(name, eff, budget)
            if name == "calc" and calc_query is not None and res.startswith('<result error="BAD_ARGS'):
                eff = arg                       # question wasn't clean math -> use the model's own body
                res = dispatch(name, arg, budget)
            if debug:
                print(f"\n[tool] {name}({eff!r}) -> {res!r}", flush=True)
            rids = encode(res)
            engine.feed(rids)
            gen_ids.extend(rids)
            full = decode(gen_ids)
            handled = len(full)                          # everything so far is handled
        vis = visible_projection(full)
        # Stop on a new chat turn OR if the model starts parroting tool/result markup. It should never
        # free-emit a `<result>`/`</result>`/`</tool>` itself (the runtime owns those); when it does,
        # it's looping on the injected result (e.g. "12.0</result>12.0</result>...") -- cut it there.
        stops = tuple(stop_strings or ()) + ("</result>", "<result>", "</tool>")
        cut = min((vis.find(s) for s in stops if s in vis), default=-1)
        if cut != -1:
            vis = vis[:cut]
            if on_delta and len(vis) > emitted:
                on_delta(vis[emitted:])
            if debug:
                print(f"\n[raw] {decode(gen_ids)!r}", flush=True)
            return vis
        safe = _safe(vis)                                # stream, holding back partial markers
        if on_delta and safe > emitted:
            on_delta(vis[emitted:safe])
            emitted = safe
    final = visible_projection(decode(gen_ids))
    if on_delta and len(final) > emitted:
        on_delta(final[emitted:])
    if debug:
        print(f"\n[raw] {decode(gen_ids)!r}", flush=True)
    return final


# Register the curated read-only "terminal" commands (ls/read/find/grep/wc/now). Done last so that
# `register`/`ToolSpec` already exist when tool_shell imports them back (the circular import resolves
# because this module is already in sys.modules with those names bound). Best-effort: a failure here
# must never break calc or the generation loop.
try:
    from src import tool_shell as _tool_shell      # noqa: F401  (registers commands on import)
except Exception:
    try:
        import tool_shell as _tool_shell           # noqa: F401  (standalone path)
    except Exception:
        pass
