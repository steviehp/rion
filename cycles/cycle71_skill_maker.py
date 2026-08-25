"""
cycle71_skill_maker.py  --  CTO Skill Maker  (EXTENSION of the dynamic sub-agent maker).

WHERE THIS FITS
  The sub-agent maker (cycle30 + cycle61 employee cards) caches the WORKER: a persona
  (role + system_prompt + keywords + an `assertions` rubric). On every re-hire it RE-PROMPTS
  the model and regenerates the code. The saved card holds no code. This adds the missing half --
  caching the WORK. When a CTO output passes its assertion gate, persist the verified CODE as a
  named SKILL. On a later matching request the board RUNS the cached skill directly (deterministic,
  ZERO model tokens) instead of re-prompting the core.

REUSES EXISTING MACHINERY (not a parallel system)
  - The card `assertions` block {function_name, verify_value, expected_output} is BOTH the
    acceptance gate (a fresh skill must pass before caching) AND the revalidation gate (a cached
    skill is re-checked before every replay; stale -> caller regenerates).
  - find_skill() mirrors the CIO Jaccard keyword matcher used for re-hiring specialists.

INTEGRATION (cycles/cycle61_gui_server.py : run_csuite_simulation) -- all calls fully guarded so a
skill-maker failure can NEVER break the normal CTO flow:
  1. CIO stage, before the model call:  card, score = find_skill(prompt); if card: res, st =
     invoke_skill(card, arg)  -> on st=="OK", serve res, log a 0-token skill HIT, skip rion_generate.
  2. CEO stage, after verification PASSES:  make_skill(role_name, model_output, assertions, keywords)
     to cache the verified code for next time.

HARDENING (audited):
  - _run executes model code in an isolated subprocess and NEVER raises: catches TimeoutExpired and
    all exceptions, applies a CPU+address-space rlimit on POSIX, returns (None, status) on any failure.
  - Skill names are slugified (no path traversal). Card writes are atomic (tempfile + os.replace).
    Card reads are guarded (a corrupt/half-written card is skipped, never crashes a request).
  - make_skill takes the CTO's ALREADY-GENERATED code (it does not own the model call).

Env: RION_SKILLS_DIR, RION_RUN_TIMEOUT (default 10s), RION_MEM_MB (default 256, POSIX only).
Run:  python cycles/cycle71_skill_maker.py    # standalone smoke (model call mocked)
"""
import os, re, json, sys, subprocess, tempfile, datetime

SKILLS_DIR = os.environ.get("RION_SKILLS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scratch", "skills_sandbox"))
os.makedirs(SKILLS_DIR, exist_ok=True)
RUN_TIMEOUT = int(os.environ.get("RION_RUN_TIMEOUT", "10"))
MEM_LIMIT_MB = int(os.environ.get("RION_MEM_MB", "256"))


def _slug(name):
    s = re.sub(r"[^A-Za-z0-9_]", "", str(name).replace(" ", "_"))
    return s[:64] or "skill"


def _posix_limits():  # applied in the child before exec (POSIX only)
    import resource
    b = MEM_LIMIT_MB * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (b, b))
    resource.setrlimit(resource.RLIMIT_CPU, (RUN_TIMEOUT, RUN_TIMEOUT))


def _run(code, fn, arg):
    """Execute code in an isolated subprocess; call fn(arg). NEVER raises -> (result, status)."""
    harness = code + f'\nimport json\nprint("RION_RESULT:" + json.dumps({fn}({arg!r})))\n'
    fd, p = tempfile.mkstemp(suffix=".py", prefix="rion_skill_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(harness)
        kw = {"preexec_fn": _posix_limits} if os.name == "posix" else {}
        o = subprocess.run([sys.executable, p], capture_output=True, text=True,
                           timeout=RUN_TIMEOUT, **kw)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except Exception as e:
        return None, f"error:{type(e).__name__}"
    finally:
        try:
            os.remove(p)
        except OSError:
            pass
    if o.returncode != 0:
        return None, f"exit{o.returncode}:{(o.stderr or '').strip()[:80]}"
    ln = [l for l in o.stdout.splitlines() if l.startswith("RION_RESULT:")]
    if not ln:
        return None, "no-result"
    try:
        return json.loads(ln[-1][len("RION_RESULT:"):]), "OK"
    except Exception:
        return None, "bad-json"


def verify(code, a):
    """Gate: run fn(verify_value), compare to expected_output. Returns (ok, got_or_status)."""
    got, st = _run(code, a["function_name"], a["verify_value"])
    return (st == "OK" and got == a["expected_output"]), (got if st == "OK" else st)


def _spath(name):
    return os.path.join(SKILLS_DIR, _slug(name) + ".json")


def _atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    try:
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2)
        except Exception:
            pass
        try:
            os.remove(tmp)
        except Exception:
            pass


def _load_card(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def make_skill(name, code, assertions, keywords):
    """Verify the CTO's GIVEN code against its assertion gate; cache if it passes. Returns status str."""
    try:
        ok, got = verify(code, assertions)
    except Exception as e:
        return f"REJECTED (verify error: {type(e).__name__})"
    if not ok:
        return f"REJECTED (gate: {got})"
    card = {"name": _slug(name), "function_name": assertions["function_name"], "code": code,
            "assertions": assertions, "keywords": list(keywords),
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "hits": 0}
    _atomic_write(_spath(name), card)
    return "CACHED"


def find_skill(prompt, threshold=0.3):
    """Jaccard keyword match over cached skills (mirrors the CIO re-hire matcher)."""
    pk = set(w.lower().strip(".,") for w in str(prompt).split())
    best, bs = None, 0.0
    if not os.path.isdir(SKILLS_DIR):
        return None, 0.0
    for fn in os.listdir(SKILLS_DIR):
        if not fn.endswith(".json"):
            continue
        c = _load_card(os.path.join(SKILLS_DIR, fn))
        if not c or "keywords" not in c:
            continue
        kk = set(c["keywords"])
        j = len(pk & kk) / len(pk | kk) if (pk | kk) else 0.0
        if j > bs:
            bs, best = j, c
    return (best, bs) if (best and bs >= threshold) else (None, bs)


def invoke_skill(card, arg):
    """Replay a cached skill; revalidate gate first. Any failure -> (None,'STALE') so caller regenerates."""
    try:
        ok, _ = verify(card["code"], card["assertions"])
    except Exception:
        return None, "STALE"
    if not ok:
        return None, "STALE"
    res, st = _run(card["code"], card["function_name"], arg)
    if st != "OK":
        return None, "STALE"
    try:
        card["hits"] = card.get("hits", 0) + 1
        _atomic_write(_spath(card["name"]), card)
    except Exception:
        pass
    return res, "OK"


def replay_skill(card):
    """Re-verify a cached skill's gate and return its CODE for reuse (0 model tokens).
    Returns (code|None, status). Used when the deliverable IS the function source (C-Suite CTO)."""
    try:
        ok, _ = verify(card["code"], card["assertions"])
    except Exception:
        return None, "STALE"
    if not ok:
        return None, "STALE"
    try:
        card["hits"] = card.get("hits", 0) + 1
        _atomic_write(_spath(card["name"]), card)
    except Exception:
        pass
    return card["code"], "OK"


# ----------------------------- standalone smoke (model call mocked) -----------------------------
_MOCK = {"compute_prime_factors": ('''
def compute_prime_factors(val: int):
    """Return the list of prime factors of val."""
    out = []; d = 2
    while d * d <= val:
        while val % d == 0:
            out.append(d); val //= d
        d += 1
    if val > 1:
        out.append(val)
    return out
''', 128)}


def _smoke():
    for f in os.listdir(SKILLS_DIR):
        if f.endswith(".json"):
            try:
                os.remove(os.path.join(SKILLS_DIR, f))
            except OSError:
                pass
    A = {"function_name": "compute_prime_factors", "verify_value": 42, "expected_output": [2, 3, 7]}
    KW = ["factor", "factors", "prime", "compute"]
    total = 0
    for prompt, arg in [("compute the prime factors of a number", 84),
                        ("prime factors please", 990),
                        ("factor this prime compute", 360)]:
        card, score = find_skill(prompt)
        if card:
            res, st = invoke_skill(card, arg)
            if st == "OK":
                print(f"  HIT  match={score:.2f} -> replay, 0 tokens -> f({arg})={res}")
                continue
        code, ntok = _MOCK[A["function_name"]]              # <- src.rion_inference.generate in prod
        status = make_skill("PrimeFactorSkill", code, A, KW)
        total += ntok
        print(f"  MISS -> CTO generate+verify -> {status} ({ntok} tokens)")
        card, _ = find_skill(prompt)
        if card:
            res, _ = invoke_skill(card, arg)
            print(f"       first run via fresh skill -> f({arg})={res}")
    print(f"\n=> total model tokens: {total} (vs ~{3*128} if regenerated every request)")


if __name__ == "__main__":
    _smoke()
