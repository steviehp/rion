"""
route_dispatch.py -- the CEO / coordinator: turns a Mouth ticket into action.

Role map: the **Mouth** (`src/mouth.Mouth`) digests the raw turn into a ticket (route + intent + params
+ entities). The **CEO** (this module) takes that ticket and DELEGATES it to the right worker, then
returns the result. The **Stomach** (the 500M, injected as `generate`) does the actual generation.
So: Mouth digests -> CEO dispatches -> Stomach/tool executes.

Model-dependent work is INJECTED so this file stays torch-free and unit-testable: the orchestrator
(run_rag / C-Suite) passes in `generate(prompt)->text` and `retrieve(query)->context`. Torch-free
routes (calc) are handled directly via `tool_dispatch`.

    dispatch = make_dispatcher(generate=model_gen, retrieve=vault_search)
    out = dispatch("whats 9 times 9 times 1")
    # -> {"route":"calc", "response":"81", "ticket":{...}}

Pure math skips the model entirely (the calc tool computes it) -- the offload thesis taken one step
further: the 500M is only invoked when actual language reasoning is needed.
"""
from src.mouth import parse
from src.rag_prompt import build_prompt


def _default_calc(expr):
    """Compute a natural-language math expression via the (torch-free) calc tool. Returns a value
    string, or a short apology on a tool error."""
    import re
    from src.tool_dispatch import dispatch as _td, TurnBudget
    res = _td("calc", expr, TurnBudget())
    m = re.match(r"<result>(.*)</result>", res)
    return m.group(1) if m else "I could not compute that."


def make_dispatcher(generate, retrieve=None, calc=None, shell=None, web=None, mouth=None):
    """Build a `dispatch(user_input, vocab=None)` callable (the CEO).

    generate(prompt) -> text     : the Stomach model's generation (required)
    retrieve(query)  -> context  : vault retrieval; None disables RAG grounding
    calc/shell/web   -> handlers : optional overrides (calc defaults to the calc tool)
    mouth            -> Mouth     : a `src.mouth.Mouth` instance; falls back to the bare `parse()`
    """
    calc = calc or _default_calc

    def dispatch(user_input, vocab=None):
        t = mouth.parse(user_input) if mouth is not None else parse(user_input, vocab)
        route = t["route"]

        if route == "calc":
            resp = calc(t["expression"])                       # pure compute -- model not needed

        elif route == "smalltalk":
            resp = generate(build_prompt(user_input, context=None))   # just chat, no retrieval/tools

        elif route == "rag":
            ctx = retrieve(t["clean"]) if retrieve else None          # ground in the vault
            resp = generate(build_prompt(user_input, context=ctx))

        elif route == "code":
            resp = generate(build_prompt(user_input, context=None))   # model writes code (code tool/adapter later)

        elif route == "shell":
            resp = shell(t) if shell else "(file/vault commands are not wired in yet.)"

        elif route == "web":
            resp = web(t) if web else "(live web research is not wired in yet.)"

        elif route == "create":
            resp = generate(build_prompt(user_input, context=None))   # authoring pipeline later

        else:
            resp = generate(build_prompt(user_input, context=None))

        return {"route": route, "ticket": t, "response": resp}

    return dispatch
