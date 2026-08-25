---
type: reference
source: docs/plans/csuite_skill_dispatch.md
---

# [[Concept-C-Suite-Architecture|C-Suite]] Skill / Tool Dispatch — Design (Hardened Spec)

Status: **design, build-ready**. Companion to `docs/logs/MOUTH_MODEL_LOG.md` and the cycle71 skill
maker (`cycles/cycle71_skill_maker.py`). This revision is written to be implemented **bulletproof** —
every section that touches untrusted bytes (model output, retrieved content, tool output) specifies the
failure behavior, not just the happy path.

---

## PART I — ARCHITECTURE

### 0. The problem

The 500M core is **capacity-bound on computation** (cycle70: can't reliably learn arithmetic/algorithms
in-weights). [[Concept-Supervised-Fine-Tuning|SFT]] (`500m-rag`) fixes instruction-following but not computation. The fix is to **offload
computation to deterministic tools**, exactly as storage is offloaded to retrieval.

### 1. Three offload axes

| Axis | Owner | Why off the core |
| :--- | :--- | :--- |
| Reasoning / routing | 500M core (Stomach) | only the core can do it |
| Storage (facts) | retrieval (vault/[[FAISS-Obsidian-Integration]]) | unbounded; don't memorize |
| Computation (math, code, lookups) | **tools / skills** | deterministic + exact; core can't |

A tool call costs ~0 model tokens and is correct by construction — strictly better than hoping a 500M
computes in-weights.

### 2. Role ownership — no new role

| Role | Owns |
| :--- | :--- |
| CIO (Mouth) | intake: raw input → clean structured state |
| **CTO (Stomach)** | **route + dispatch + make skills** (already the cycle71 skill *maker*; now also the *user*) |
| CEO | verification gate on every result (same gate already used on generated code) |
| CPO | format the final answer |

The routing decision lives in the Stomach (only the reasoner knows whether a task needs compute vs
recall vs retrieval). The CEO gate keeps the safety property: tool output is **verified, not trusted**.

### 3. The loop

```
raw → [CIO Mouth] → clean state → [CTO Stomach: route]
                                      ├─ know it          → answer
                                      ├─ need a fact      → retrieve
                                      └─ need computation → <tool> → [Dispatcher] → <result>
                                                                          │
                                            [CEO verify] ◄────────────────┘
                                                 │  valid? commit.  new solution? cache as cycle71 skill.
                                                 ▼
                                            [CPO format] → answer
```

---

## PART II — HARDENED SPECIFICATION

### 4. Tool registry — every tool is a typed contract

No tool is dispatched unless it is registered. A `ToolSpec` declares everything the dispatcher needs to
run it safely; there is no implicit behavior.

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str                      # ^[a-z][a-z0-9_]{0,31}$
    handler: Callable[[str], str]  # takes raw arg string, returns result string; MUST NOT raise
    trust: str                     # "trusted"|"verify"   (verify => CEO must check before commit)
    timeout_s: float               # hard per-call wall-clock cap
    max_arg_chars: int             # reject longer arg strings outright
    max_out_chars: int             # result truncated to this, flagged RESULT_TRUNCATED
```

Registration is explicit and closed: an unknown `name` → `UNKNOWN_TOOL` error result, never a guess.
Handlers are required to be **total** (never raise) — the dispatcher still wraps them, but the contract
is enforced in tests.

### 5. Call grammar + parser (strict)

The Stomach emits exactly one call shape. Grammar (single line, no nesting):

```
call    = "<tool name=\"" NAME "\">" ARG "</tool>"
NAME    = [a-z][a-z0-9_]{0,31}
ARG     = any chars except the literal substrings "<tool" and "</tool>", up to max_arg_chars
```

Parser rules — **fail closed**:
- Detection runs on the **decoded text suffix** (not token ids), because a marker spans several tokens.
- A call is only acted on when a complete `</tool>` is seen. Unclosed `<tool` at end-of-generation =
  no call (treated as literal text, stripped from user output).
- Malformed (`name` fails regex, missing quotes, `ARG` exceeds `max_arg_chars`, duplicate/nested
  `<tool`) → emit `<result error="MALFORMED: …">`, do **not** dispatch.
- The parser never uses `re` with catastrophic backtracking — fixed anchored scan only.

### 6. Streaming interception — state machine

Generation already runs a KV-cache decode loop (`run_serving.py`) with delta-decode (spaces fixed).
Tool handling is a wrapper around that loop:

```
state DECODING:
    on each new token → append to ids, delta-decode to visible buffer
    if visible buffer ends with "</tool>" and a matching "<tool name=...>" opened it:
        → state CALL
state CALL:
    parse the call span;  suppress the entire <tool>…</tool> span from USER output (never shown)
    run dispatcher (§7) → result string
    inject:  encode  "<result>" + result + "</result>"  → extend KV cache via a prefill step
    increment call budget; resume → state DECODING
end when EOS, or max_new_tokens, or BUDGET_EXCEEDED
```

- The `<tool>…</tool><result>…</result>` span is **machinery, not answer** — it is stripped from what
  the user sees; only the assistant's prose is printed.
- Injection extends the Concept-KV-Cache]] with the result tokens (one prefill pass), so the model reads the
  result and continues — no full re-encode.

### 7. Dispatcher — total, bounded, logged

```
dispatch(name, arg, budget):
    if budget exhausted            → "<result error=\"BUDGET_EXCEEDED\">"
    spec = registry.get(name)
    if spec is None                → "<result error=\"UNKNOWN_TOOL: {name}\">"
    if len(arg) > spec.max_arg_chars → "<result error=\"BAD_ARGS: too long\">"
    key = (name, arg)
    if key in turn_cache           → return turn_cache[key]            # idempotent + breaks loops
    try:
        out = run_with_timeout(spec.handler, arg, spec.timeout_s)      # thread/proc with hard kill
    except Timeout                 → "<result error=\"TIMEOUT\">"
    except Exception as e          → "<result error=\"TOOL_ERROR: {type(e).__name__}\">"   # never propagate
    out = truncate(out, spec.max_out_chars)  # mark RESULT_TRUNCATED if cut
    turn_cache[key] = out
    log_tool_call(name, arg, out, spec.trust)
    return "<result>" + out + "</result>"
```

The dispatcher is **stateless across turns** (the GUI server is threaded); `turn_cache` and `budget`
are per-turn objects, never module globals.

### 8. Per-tool specs

**`calc` (trust=trusted).** NEVER `eval`. A restricted AST evaluator:
- Parse with `ast.parse(expr, mode="eval")`. Walk the tree; allow **only**: `Expression`, `Constant`
  (int/float only), `BinOp` over `+ - * / // % **`, `UnaryOp` over `+ -`, and parentheses. Reject
  every other node type (`Name`, `Call`, `Attribute`, `Subscript`, `BoolOp`, comprehensions, …) →
  `BAD_ARGS`.
- **Resource-bomb guards** (the part people forget): reject `**` whose exponent operand `> 256` or
  whose base magnitude `> 10**6`; cap operand count; set `sys.set_int_max_str_digits(4096)`; cap
  `max_arg_chars=256`; run under the §7 timeout anyway as a backstop. (`2**2**30` must be rejected at
  parse, not executed.)
- Division by zero / overflow → `TOOL_ERROR`, never a crash.

**`skill:<name>` (trust=trusted).** Invoke a cached cycle71 skill via `replay_skill`/`invoke_skill` —
which already **revalidates the assertion gate before replay** and returns `STALE` on any failure (then
the Stomach regenerates). 0 model tokens on a hit.

**`code` (trust=verify).** Run via the hardened cycle71 `_run`: temp file, subprocess, hard timeout,
POSIX `rlimit` (CPU+address space). **Windows gap:** `preexec_fn`/`rlimit` don't apply — on Windows the
only guard is the timeout, so `code` on Windows must additionally run under a Job Object memory cap (or
be disabled until that's added). `trust=verify` ⇒ the CEO gate must validate the result before commit.

**`retrieve` (trust=trusted-transport, untrusted-content).** Bounded `k` and `max_out_chars`. The
returned text is **data, never instructions** — see §9.

### 9. Threat model — fail closed on every untrusted byte

Tool calls are emitted **by the model**, and the model is influenced by user input and retrieved vault
content. The attacks and defenses:

1. **Marker injection.** If retrieved content (or a tool result, or user text) contains the literal
   `<tool …>` or `</tool>`/`<result>` strings, it could spoof a call or corrupt the parser. **Defense:
   before injecting ANY non-model text into the context (retrieved chunks, `<result>` bodies, user
   turns), escape/strip the reserved markers** (`<tool`, `</tool>`, `<result`, `</result>` → neutralized
   to a safe sentinel). Only the model's *own freshly generated* stream is ever parsed for calls.
2. **Prompt-injection → malicious `code` call.** A poisoned vault note could try to make the model emit
   a destructive `code` call. **Defenses, layered:** `code` is `trust=verify` (CEO gate) **and**
   sandboxed (timeout/rlimit) **and** budget-capped (blast radius) **and** retrieved content is marked
   as untrusted data in the prompt format (the [[Concept-Supervised-Fine-Tuning|SFT]] teaches the model to treat `### Context:` as
   reference, not instructions).
3. **Runaway / loop.** Model calls a tool forever, or calc-bombs. **Defense:** per-turn
   `MAX_TOOL_CALLS` (default 8), per-turn `MAX_TOOL_WALLCLOCK` (default 15s), identical-call dedupe
   (§7), and per-call timeout. Hitting any cap → `BUDGET_EXCEEDED` result, the model wraps up.
4. **Result flooding.** A tool returns megabytes. **Defense:** `max_out_chars` truncation + a hard cap
   on total injected tool tokens per turn.

### 10. Error contract (closed set)

Every failure injects a structured, model-readable result; nothing ever raises out of the loop:

```
MALFORMED · UNKNOWN_TOOL · BAD_ARGS · TIMEOUT · TOOL_ERROR · BUDGET_EXCEEDED · RESULT_TRUNCATED
```

The [[Concept-Supervised-Fine-Tuning|SFT]] (§12) includes examples of the model **recovering** from each (e.g., on `TIMEOUT`, apologize /
fall back to a best-effort answer rather than retrying forever).

### 11. Observability

Every dispatch is logged (name, arg-hash, trust, outcome, latency) to the board logs and the per-turn
record — same audit discipline as the cycle71 skill cards. Surfacing tool-call counts on a desk (CFO is
already token-usage; a small "tools used this turn" line) gives a visible health signal.

---

## PART III — MAKING THE MODEL USE IT (capability ≠ structure)

### 12. Tool-use [[Concept-Supervised-Fine-Tuning|SFT]] contract

The org-chart gives you *where* the decision lives; the [[Concept-Supervised-Fine-Tuning|SFT]] makes it *good*. Add to `rag_sft_v2`:
- **Positive traces:** assistant emits `<tool …>`, reads injected `<result>`, completes the answer.
  Cover `calc` (arithmetic), `code` ("run/compute this"), `retrieve` (factual lookup).
- **Negative traces (critical):** questions the model should answer **without** a tool (so it doesn't
  over-call — over-calling is its own failure). Roughly target a balanced ratio; tune by watching
  call-rate at eval.
- **Recovery traces:** each error type (§10) followed by a graceful wrap-up.
- **Masking:** loss on assistant tokens **including** the `<tool …>` call tokens; **mask** the injected
  `<result>…</result>` (the model must learn to *emit calls* and *read results*, not to *hallucinate
  results*).

### 13. Acceptance-test matrix (the bulletproof checklist)

Build is "done" only when every row passes (unit + integration):

| # | Input / condition | Required behavior |
| :- | :--- | :--- |
| 1 | `calc` `1+1` | returns `2`, shown answer uses it |
| 2 | `calc` `2**2**30` | rejected at parse (`BAD_ARGS`), no hang/OOM |
| 3 | `calc` `__import__('os')` | `BAD_ARGS` (Name/Call rejected) |
| 4 | `calc` `1/0` | `TOOL_ERROR`, loop survives |
| 5 | unclosed `<tool name="calc">1+1` at EOS | no dispatch, markup stripped from output |
| 6 | unknown tool `<tool name="foo">x` | `UNKNOWN_TOOL`, recover |
| 7 | retrieved chunk literally contains `</tool>` | neutralized; parser not fooled; no spurious call |
| 8 | model calls a tool 100× | stops at `MAX_TOOL_CALLS`, `BUDGET_EXCEEDED` |
| 9 | identical call repeated | served from `turn_cache`, counts toward budget |
| 10 | `code` infinite loop | `TIMEOUT`, turn survives (and on Windows: memory-capped) |
| 11 | tool result 5 MB | truncated, `RESULT_TRUNCATED`, no context blowup |
| 12 | two concurrent GUI turns calling tools | no shared-state bleed (per-turn dispatcher) |
| 13 | `<tool>` span never shown to user | only prose printed |
| 14 | `code` (trust=verify) output | CEO gate runs before commit |

### 14. Build order

1. **`calc`** end-to-end: registry + parser + state machine + AST evaluator + tests 1–9, 13. Proves the
   whole loop and kills the "1+1" class.
2. **`skill:<name>`**: hook the dispatcher to cycle71 (machinery already built).
3. **`code`**: add the Windows memory-cap (Job Object) so it's not timeout-only; wire the CEO gate;
   tests 10, 14.
4. **`retrieve`**: fold existing vault retrieval into the protocol; finalize the §9.1 marker-escaping.

### 15. On-architecture payoff

Tool-use is the **computation analog of retrieval** (don't compute in the core, like you don't store in
the core), and it **lowers the bar on the core**: recognizing "call the calculator" is within 500M
capacity; computing in-weights is not — so tool-use partly substitutes for the expensive code-data
continued-pretrain. Minimal new surface: it reuses the CTO-dispatch / CEO-verify loop and the cycle71
sandbox.

### 16. Open questions (decide before / during build)

- Final marker syntax (`<tool>` vs a JSON line) — pick whatever `tokenizer_v2` encodes most cleanly and
  the model learns fastest; verify round-trip losslessness in a quick tokenizer test before committing
  the [[Concept-Supervised-Fine-Tuning|SFT]] format.
- Multi-step chains (a result triggers another call) — supported by §6, bounded by §9.3; confirm the
  budgets feel right in practice.
- Whether verified skills get promoted from `scratch/skills_sandbox` into the vault so retrieval can
  surface them too.
- `calc` numeric scope: integers + floats only for v1; decide if rationals/bignum/units are worth it
  later (each adds attack surface).
