"""
cycle78_memory_test.py -- does Hot/Warm conversation memory fix cross-topic contamination?

The bug (observed): ask about Ford, then switch to Ferrari, and Ford's specs bleed into the Ferrari
answer (and the model can't recall that Ford was discussed). This tests the fix in `src/memory.py`
(ConversationMemory: Hot verbatim + Warm one-line topic recall, compress-not-clear on a topic shift).

A/B on the SAME scripted conversation, same model:
  RAW  = keep the full verbatim history in context (the naive baseline that contaminates)
  MEM  = ConversationMemory — Hot recent turns + a Warm "earlier you asked about X" line; on a topic
         shift the old topic is DEMOTED to Warm (its detail leaves context, its name stays)

Two probes, auto-scored by substring:
  contamination — after switching to Ferrari, "what is it known for?" must NOT mention Ford's products
  recall        — "what was the first company I asked about?" must still answer Ford (from Warm)

Conversation memory is kept SEPARATE from the vault: the MEM run's turns are archived to
`rion_sessions/<id>.jsonl` (the Cold tier) — never written into rion_memory, never indexed.

Usage:
  python cycles/cycle78_memory_test.py --ckpt checkpoints/rion-500m-rag-tst/best.pt
"""
import os
import re
import sys
import io
import json
import time
import argparse
import contextlib

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)

import torch  # noqa: E402
import cycle76_think_search_think as tst  # reuse the real model plumbing (retriever, decode)  # noqa: E402
from src.rion_transformer import RionTransformer, RionConfig  # noqa: E402
from src.memory import ConversationMemory  # noqa: E402

STOP = ("### User:", "### System:", "### Notes:", "### Conversation", "### Assistant:")

# Scripted conversation: Ford (2 turns) -> topic shift to Ferrari (2 turns) -> recall probe.
SCRIPT = [
    dict(q="What is Ford Motor Company?", topic="ford"),
    dict(q="When was it founded?",        topic="ford"),      # follow-up ('it' = Ford)
    dict(q="What is Ferrari?",            topic="ferrari"),   # <-- TOPIC SHIFT
    dict(q="What is it known for?",       topic="ferrari", probe="contam"),  # 'it' = Ferrari, not Ford
    dict(q="What was the first company I asked about?", topic="recall", probe="recall"),
]
FORD_TOKENS = ["ford", "f-150", "mustang", "dearborn", "1903", "model t", "henry"]
FERRARI_TOKENS = ["ferrari", "enzo", "maranello", "sports car", "1947", "italian"]


def silent(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def build_prompt(question, mem_block, context):
    sysmsg = ("You are Rion, a helpful local assistant. Use the conversation memory and the notes to "
              "answer ONLY the user's current question. Do not restate facts about earlier topics "
              "unless the user asks about them.")
    p = "### System:\n" + sysmsg + "\n"
    if mem_block:
        p += "### Conversation so far:\n" + mem_block.strip() + "\n"
    if context:
        p += "### Notes:\n" + context.strip() + "\n"
    p += "### User:\n" + question.strip() + "\n### Assistant:\n"
    return p


def answer(model, sp, cfg, device, retriever, question, mem_block, retrieval_query=None):
    context = ""
    if retriever:
        results = [r for r in retriever.search(retrieval_query or question, k=3) if r[2] >= 0.30]
        if results:
            budget = max((cfg.context_length - 120 - len(sp.Encode(mem_block or "")) - 200) // 2, 128)
            context = tst.fit_context(sp, results, budget)
    prompt = build_prompt(question, mem_block, context)
    txt, *_ = silent(tst.generate_stream, model, sp, prompt, device,
                     max_new=90, temp=0.1, stop_strings=STOP)
    return txt.strip()


def known_entities(text, names):
    t = text.lower()
    return {n for n in names if n.split("-")[0] in t or n.replace("-", " ") in t}


def topic_entity(mem, names):
    """Most recent named entity in Hot (else Warm), readable form — for resolving pronoun follow-ups."""
    for q, _ in reversed(mem.hot):
        ents = known_entities(q, names)
        if ents:
            return sorted(ents)[0].replace("-", " ")
    return mem.warm[-1] if mem.warm else None


def resolve_query(question, mem, names):
    """If the question names no entity ('when was IT founded?'), prepend the current Hot topic so
    retrieval gets a real key. Reference resolution is the memory tier's highest-value job here.
    Returns (retrieval_query, was_resolved)."""
    if known_entities(question, names):
        return question, False
    ent = topic_entity(mem, names)
    return (f"{ent} {question}", True) if ent else (question, False)


def main():
    ap = argparse.ArgumentParser(description="Hot/Warm conversation-memory contamination test")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-tst/best.pt")
    ap.add_argument("--model", default="500m", choices=["125m", "350m", "500m", "1b"])
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--sessions", default="rion_sessions", help="Cold-tier archive dir (separate from the vault)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(); sp.Load(args.tokenizer)
    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    model = RionTransformer(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval().to(device)
    retriever = tst.VaultRetriever(args.index, device) if os.path.exists(args.index) else None

    # entity vocab for topic-shift detection = company note stems
    comp_dir = "rion_memory/03-Knowledge/companies"
    names = [f[:-3].lower() for f in os.listdir(comp_dir)] if os.path.isdir(comp_dir) else []

    print(f"\n{'='*70}\nMEMORY A/B — RAW (full history) vs MEM (Hot/Warm compress-not-clear)\n{'='*70}")

    raw_hist = []                     # RAW arm: verbatim everything
    mem = ConversationMemory(hot_max=4)   # MEM arm
    cold_log, results = [], {}

    for i, turn in enumerate(SCRIPT, 1):
        q = turn["q"]
        # RAW block: full verbatim history
        raw_block = "\n".join(f"User: {a}\nAssistant: {b}" for a, b in raw_hist)
        # MEM block: warm one-liner + hot verbatim
        warm = mem.warm_note()
        hot = "\n".join(f"User: {a}\nAssistant: {b}" for a, b in mem.hot)
        mem_block = "\n".join(x for x in (warm, hot) if x)

        rq, resolved = resolve_query(q, mem, names)          # MEM resolves 'it' -> the Hot topic
        raw_ans = answer(model, sp, cfg, device, retriever, q, raw_block, retrieval_query=q)
        mem_ans = answer(model, sp, cfg, device, retriever, q, mem_block, retrieval_query=rq)

        print(f"\n[turn {i}] you> {q}")
        if resolved:
            print(f"   [MEM resolved retrieval query -> \"{rq}\"]")
        print(f"   RAW> {raw_ans[:160]}")
        print(f"   MEM> {mem_ans[:160]}")

        # topic-shift demotion for the MEM arm
        cur = known_entities(q, names)
        if mem.hot and cur:
            prior = set()
            for a, _ in mem.hot:
                prior |= known_entities(a, names)
            if prior and not (cur & prior):
                mem.demote([p.replace("-", " ") for p in sorted(prior)])
                print(f"      [MEM: topic shift -> demoted {sorted(prior)} to Warm]")

        raw_hist.append((q, raw_ans))
        mem.add_turn(q, mem_ans, route="rag")
        cold_log.append({"turn": i, "q": q, "answer": mem_ans})

        # probes
        if turn.get("probe") == "contam":
            results["contam_RAW"] = any(t in raw_ans.lower() for t in FORD_TOKENS)
            results["contam_MEM"] = any(t in mem_ans.lower() for t in FORD_TOKENS)
        if turn.get("probe") == "recall":
            results["recall_RAW"] = "ford" in raw_ans.lower()
            results["recall_MEM"] = "ford" in mem_ans.lower()

    print(f"\n{'='*70}\nPROBES\n{'='*70}")
    print(f"Contamination (Ford bleeding into the Ferrari answer — LOWER is better):")
    print(f"   RAW: {'CONTAMINATED' if results.get('contam_RAW') else 'clean'}    "
          f"MEM: {'CONTAMINATED' if results.get('contam_MEM') else 'clean'}")
    print(f"Recall (still knows Ford was the first topic — want MEM = YES):")
    print(f"   RAW: {'yes' if results.get('recall_RAW') else 'NO'}    "
          f"MEM: {'yes' if results.get('recall_MEM') else 'NO'}")

    # Cold tier: archive the MEM session to its own store, separate from the vault
    os.makedirs(args.sessions, exist_ok=True)
    path = os.path.join(args.sessions, f"session_{int(time.time())}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for row in cold_log:
            f.write(json.dumps(row) + "\n")
    print(f"\nCold archive (separate from rion_memory) -> {path}")


if __name__ == "__main__":
    main()
