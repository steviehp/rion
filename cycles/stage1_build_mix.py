"""Stage 1 mix (Cycle 110): teach the healed 4B to talk and to look back, without forgetting what it knows.

About 300M tokens, as one uint16 token stream for cycles/pretrain_500m.py (via cycles/long_ctx_train.py):

- knowledge, 50%: Cycle 105's recommended mix for Rion's job (answering from notes), drawn whole-document from
  data/mix_domains/<domain>/train.bin. Each domain is used at most once (QA twice: it's small); what a cap cuts
  goes to the others.
- conversation, 35%: UltraChat 200k, SmolTalk and OASST2 (English, best-ranked path), in Rion's own chat format.
  SmolTalk's tool-calling (apigen, a different tool syntax from Rion's) and code (Cycle 106) subsets are left out.
- notes, 15%: Rion's answer-from-notes set (data/rag_sft_v2_mt16_think3: mt16 plus <thinking> examples) once, plus "far-back" copies: the right note
  hidden among 4-10 other notes, so the answer needs a passage 1-3K tokens up the prompt (Cycle 109 found the 4B
  barely looks back).

Held out, never trained on: data/stage1_mix/val.bin (all sources) and val_<source>.bin per source, for the eval.
Third-party sets are read from data/raw/ (pinned revisions in each SOURCE.txt).

    python -I cycles/stage1_build_mix.py --out data/stage1_mix
"""
import argparse
import glob
import json
import os
import random
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rag_prompt import ASSISTANT_MARK, CONTEXT_MARK, SYSTEM_MARK, SYSTEM_PROMPT, USER_MARK, defang  # noqa: E402

EOS = 2
# Cycle 105, RegMix fit on 48 runs, recommended mix for the rag target (data/mix_domains/report.md)
KNOWLEDGE_MIX = {"wiki": 0.406, "dclm": 0.330, "qa": 0.119, "fineweb_edu": 0.050, "math": 0.043,
                 "cosmopedia": 0.033, "code": 0.010, "tinystories": 0.009}
SMOL_SKIP = {"apigen-80k", "self-oss-instruct"}
_ROLE = {"user": USER_MARK, "prompter": USER_MARK, "assistant": ASSISTANT_MARK}
_MARKS = {"System": SYSTEM_MARK, "Context": CONTEXT_MARK, "User": USER_MARK, "Assistant": ASSISTANT_MARK}


# ---------------------------------------------------------------------------------------------- formatting
def format_chat(messages, system=None):
    """A conversation in Rion's prompt format, or None if it has no real reply. A system message in the data
    replaces Rion's default one; trailing user turns with no reply are dropped."""
    msgs = list(messages or [])
    if msgs and msgs[0].get("role") == "system":
        system = msgs.pop(0).get("content")
    while msgs and msgs[-1].get("role") != "assistant":
        msgs.pop()
    if not msgs or any(not str(x.get("content") or "").strip() or x.get("role") not in _ROLE for x in msgs):
        return None
    parts = [SYSTEM_MARK + (system or SYSTEM_PROMPT).strip() + "\n"]
    parts += [_ROLE[x["role"]] + defang(str(x["content"])).strip() + "\n" for x in msgs]
    return "".join(parts)


def oasst_threads(rows):
    """OASST2 message rows -> one conversation per English tree, following the best-ranked reply at each step.
    Deleted or review-failed messages (and everything under them) are left out."""
    keep = {r["message_id"]: r for r in rows
            if r.get("lang") == "en" and not r.get("deleted") and r.get("review_result") is True}
    kids = {}
    for r in keep.values():
        kids.setdefault(r.get("parent_id"), []).append(r)
    threads = []
    for root in kids.get(None, []):
        path, cur = [root], root
        while kids.get(cur["message_id"]):
            cur = min(kids[cur["message_id"]], key=lambda r: (r.get("rank") is None, r.get("rank") or 0))
            path.append(cur)
        if len(path) >= 2:
            threads.append([{"role": r["role"], "content": r["text"]} for r in path])
    return threads


def norm_marks(text):
    """Decoded token text has lost its newlines ("### User: hi"): put the markers back in their usual form."""
    return re.sub(r"\s*###[ \t]*(System|Context|User|Assistant):[ \t]*", lambda m: "\n" + _MARKS[m.group(1)],
                  text).lstrip()


def split_context(text):
    """(head, passage, tail) around the Context block of a formatted example, or None if it has none."""
    i = text.find(CONTEXT_MARK)
    if i < 0:
        return None
    rest = text[i + len(CONTEXT_MARK):]
    j = rest.find(USER_MARK)
    if j < 0:
        return None
    return text[:i], rest[:j].strip(), rest[j:]


def multi_doc(text, distractors, rng):
    """The same example, its note hidden among other notes at a random place: the answer needs a look back."""
    parts = split_context(text)
    if parts is None:
        return None
    head, passage, tail = parts
    notes = list(distractors)
    notes.insert(rng.randint(0, len(notes)), passage)
    return head + CONTEXT_MARK + "\n\n".join(notes) + "\n" + tail


# ---------------------------------------------------------------------------------------------- budgets
def split_docs(arr, eos=EOS):
    """A token stream -> its documents, each ending in EOS."""
    cuts = np.flatnonzero(arr == eos) + 1
    docs = [d for d in np.split(arr, cuts) if len(d)]
    if docs and docs[-1][-1] != eos:
        docs[-1] = np.append(docs[-1], np.uint16(eos))
    return docs


def take_budget(docs, budget, rng):
    """Whole documents in random order until `budget` tokens; another shuffled pass if one isn't enough."""
    out, n = [], 0
    while n < budget and docs:
        order = list(range(len(docs)))
        rng.shuffle(order)
        for i in order:
            out.append(docs[i])
            n += len(docs[i])
            if n >= budget:
                break
    return out


def knowledge_budgets(total, weights, caps):
    """Token budget per domain: shares of `total` by weight, none above its cap, the excess shared out."""
    left, free, out = total, dict(weights), {}
    while free:
        s = sum(free.values())
        over = {d: caps[d] for d, w in free.items() if d in caps and left * w / s > caps[d]}
        if not over:
            out.update({d: int(round(left * w / s)) for d, w in free.items()})
            break
        for d, c in over.items():
            out[d] = int(c)
            left -= c
            free.pop(d)
    return out


# ---------------------------------------------------------------------------------------------- build
def main():
    import pyarrow.parquet as pq
    import sentencepiece as spm
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/stage1_mix")
    ap.add_argument("--total", type=float, default=300e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--far-max", type=int, default=4000, help="longest far-back example, tokens (8000 for an 8K run)")
    ap.add_argument("--far-k", default="4,10", help="how many other notes hide the right one: min,max")
    ap.add_argument("--rag-dir", default="data/rag_sft_v2_mt16_think3",
                    help="Rion's notes set; think3 = mt16 plus <thinking> examples (the 500M passed its switch test)")
    args = ap.parse_args()
    os.chdir(ROOT)
    rng = random.Random(args.seed)
    sp = spm.SentencePieceProcessor()
    sp.Load("data/tokenizer_v2/tokenizer.model")
    T = args.total
    want = {"knowledge": 0.50 * T, "ultrachat": 0.15 * T, "smoltalk": 0.15 * T, "oasst": 0.05 * T,
            "rag": 0.15 * T}
    train, val, got = [], {}, {}

    def enc(texts):
        ids = sp.Encode(texts, num_threads=8)
        return [np.array(x + [EOS], dtype=np.uint16) for x in ids if x]

    def chat_from(rows, budget, label):
        """Format, encode and take conversations from `rows` (already shuffled) until `budget` tokens."""
        out, n = [], 0
        for i in range(0, len(rows), 4000):
            texts = [t for t in (format_chat(r) for r in rows[i:i + 4000]) if t]
            for d in enc(texts):
                out.append(d)
                n += len(d)
                if n >= budget:
                    return out, n
        return out, n

    # --- knowledge -----------------------------------------------------------------------------------------
    caps = {}
    for d in KNOWLEDGE_MIX:
        meta = json.load(open(f"data/mix_domains/{d}/meta.json"))
        caps[d] = meta["train_tokens"] * (2 if d == "qa" else 1)
    kb = knowledge_budgets(want["knowledge"], KNOWLEDGE_MIX, caps)
    vk = []
    for d, b in kb.items():
        docs = split_docs(np.array(np.memmap(f"data/mix_domains/{d}/train.bin", dtype=np.uint16, mode="r")))
        take = take_budget(docs, b, rng)
        train += take
        got[f"knowledge/{d}"] = int(sum(map(len, take)))
        vdocs = split_docs(np.array(np.memmap(f"data/mix_domains/{d}/val.bin", dtype=np.uint16, mode="r")))
        vk += take_budget(vdocs, 4_000_000 * KNOWLEDGE_MIX[d], rng)
        print(f"knowledge {d}: {got[f'knowledge/{d}']:,} tokens", flush=True)
    val["knowledge"] = vk

    # --- conversation ---------------------------------------------------------------------------------------
    rows = pq.read_table(glob.glob("data/raw/oasst2/data/train-*.parquet")[0],
                         columns=["message_id", "parent_id", "role", "text", "rank", "lang", "review_result",
                                  "deleted"]).to_pylist()
    threads = oasst_threads(rows)
    rng.shuffle(threads)
    n_val = max(200, len(threads) // 50)
    val["oasst"] = enc([t for t in map(format_chat, threads[:n_val]) if t])
    take, n = chat_from(threads[n_val:], want["oasst"], "oasst")
    train += take
    got["oasst"] = n
    print(f"oasst: {len(threads):,} English threads, {n:,} tokens", flush=True)
    want["smoltalk"] += max(0, want["oasst"] - n)                # what OASST2 lacks, SmolTalk makes up

    for name, pattern, test_pattern in [
            ("ultrachat", "data/raw/ultrachat_200k/data/train_sft-*.parquet",
             "data/raw/ultrachat_200k/data/test_sft-*.parquet"),
            ("smoltalk", "data/raw/smoltalk/data/all/train-*.parquet",
             "data/raw/smoltalk/data/all/test-*.parquet")]:
        files = sorted(glob.glob(pattern))
        n_all = 0
        for f in files:
            t = pq.read_table(f, columns=["messages"] + (["source"] if name == "smoltalk" else []))
            msgs = t.column("messages").to_pylist()
            if name == "smoltalk":
                msgs = [mm for mm, s in zip(msgs, t.column("source").to_pylist()) if s not in SMOL_SKIP]
            rng.shuffle(msgs)
            take, n = chat_from(msgs, want[name] / len(files), name)
            train += take
            n_all += n
            del t, msgs
        got[name] = n_all
        tt = pq.read_table(sorted(glob.glob(test_pattern))[0],
                           columns=["messages"] + (["source"] if name == "smoltalk" else []))
        vm = tt.column("messages").to_pylist()
        if name == "smoltalk":
            vm = [mm for mm, s in zip(vm, tt.column("source").to_pylist()) if s not in SMOL_SKIP]
        rng.shuffle(vm)
        val[name], _ = chat_from(vm, 600_000, name)
        print(f"{name}: {n_all:,} tokens", flush=True)

    # --- Rion's notes, as is and far-back ---------------------------------------------------------------------
    def rag_examples(split):
        d = torch.load(os.path.join(args.rag_dir, f"{split}.pt"))
        o, tok = d["offsets"].tolist(), d["tokens"].numpy()
        docs = []
        for a, b in zip(o[:-1], o[1:]):
            x = tok[a:b].astype(np.uint16)
            docs.append(x if x[-1] == EOS else np.append(x, np.uint16(EOS)))
        return docs

    def far_back(docs, budget):
        texts = [norm_marks(sp.Decode(d[:-1].tolist())) for d in docs]
        with_ctx = [t for t in texts if split_context(t)]
        pool = [split_context(t)[1] for t in with_ctx]
        out, n = [], 0
        while n < budget:
            t = rng.choice(with_ctx)
            k = rng.randint(*map(int, args.far_k.split(",")))
            x = multi_doc(t, [p for p in rng.sample(pool, k + 1) if p not in t][:k], rng)
            ids = sp.Encode(x)
            while len(ids) > args.far_max and k > 1:          # keep it inside the training window
                k -= 1
                x = multi_doc(t, [p for p in rng.sample(pool, k + 1) if p not in t][:k], rng)
                ids = sp.Encode(x)
            if len(ids) <= args.far_max:
                out.append(np.array(ids + [EOS], dtype=np.uint16))
                n += len(ids) + 1
        return out, n

    rag_train = rag_examples("train")
    train += rag_train
    got["rag"] = int(sum(map(len, rag_train)))
    take, n = far_back(rag_train, want["rag"] - got["rag"])
    train += take
    got["rag_far_back"] = n
    rag_val = rag_examples("val")
    val["rag"] = rag_val
    val["rag_far_back"], _ = far_back(rag_val, 400_000)
    print(f"rag: {got['rag']:,} as is + {n:,} far-back", flush=True)

    # --- write ------------------------------------------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    rng.shuffle(train)
    n_train = 0
    with open(os.path.join(args.out, "train.bin"), "wb") as f:
        for d in train:
            f.write(d.tobytes())
            n_train += len(d)
    allval = [d for v in val.values() for d in v]
    rng.shuffle(allval)
    with open(os.path.join(args.out, "val.bin"), "wb") as f:
        n_val_tok = sum(f.write(d.tobytes()) for d in allval) // 2
    for name, docs in val.items():
        with open(os.path.join(args.out, f"val_{name}.bin"), "wb") as f:
            for d in docs:
                f.write(d.tobytes())
    sources = {d: open(f"data/raw/{d}/SOURCE.txt").read().strip() for d in ("smoltalk", "ultrachat_200k", "oasst2")}
    meta = {"tokenizer": "data/tokenizer_v2/tokenizer.model", "vocab_size": 32000, "dtype": "uint16",
            "train_tokens": n_train, "val_tokens": n_val_tok, "by_source": got,
            "val_by_source": {k: int(sum(map(len, v))) for k, v in val.items()},
            "knowledge_mix": KNOWLEDGE_MIX, "rag_dir": args.rag_dir, "far_max": args.far_max, "far_k": args.far_k, "sources": sources, "seed": args.seed}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
