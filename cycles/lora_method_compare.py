"""
lora_method_compare.py -- Cycle: which adapter method (LoRA vs PiSSA vs DoRA) fits Rion best?

Trains the SAME multi-fact extraction task on the frozen 500M three ways and reports, per method:
multi-fact accuracy (did the answer contain ALL queried fields?), val loss, trainable params, peak
VRAM, and wall time. The task doubles as the multi-fact-gap fix: given a note as context + a question
asking for 2-3 fields, produce all of them. Data is parsed from the curated vault notes
(rion_memory/03-Knowledge/{cars,companies}/), so the answers are real and in-vocab.

Run (GPU):
  python cycles/lora_method_compare.py --steps 400 --r 8
Then log the printed table in docs/logs/TRAINING_LOG.md as a cycle.
"""
import os
import re
import sys
import time
import random
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EOS_ID = 2


def _select_gpu():
    import subprocess
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    sel = os.environ.get("RION_GPU", "blackwell")
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name",
                                       "--format=csv,noheader"], text=True)
    except Exception:
        return
    gpus = [tuple(p.strip() for p in l.split(",", 2)) for l in out.strip().splitlines() if l.strip()]
    ch = next(((u, n) for i, u, n in gpus if sel.lower() in n.lower() or sel == i or sel == u), None)
    if ch:
        os.environ["CUDA_VISIBLE_DEVICES"] = ch[0]
        print(f"[gpu] {ch[1]} ({ch[0]})")


# --- parse curated notes into {title, fields{}, body} -----------------------
def parse_notes():
    roots = [os.path.join("rion_memory", "03-Knowledge", d) for d in ("companies", "cars")]
    recs = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for fn in sorted(os.listdir(root)):
            if not fn.endswith(".md"):
                continue
            body = open(os.path.join(root, fn), encoding="utf-8", errors="ignore").read()
            title = next((l[2:].strip() for l in body.splitlines() if l.startswith("# ")), fn[:-3])
            fields = {}
            for k, v in re.findall(r"^- ([A-Za-z0-9 /()-]+):\s*(.+)$", body, re.MULTILINE):
                k = k.strip()
                if k.lower() not in ("name", "make", "model") and v.strip():
                    fields[k] = v.strip()
            if len(fields) >= 3:
                recs.append({"title": title, "fields": fields, "body": body})
    return recs


def make_qa(recs, rng, per=4):
    """(question, answer, context, [values]) multi-field extraction examples."""
    qa = []
    for r in recs:
        keys = list(r["fields"].keys())
        for _ in range(per):
            n = rng.choice([2, 2, 3])
            chosen = rng.sample(keys, min(n, len(keys)))
            klist = ", ".join(chosen[:-1]) + (f", and {chosen[-1]}" if len(chosen) > 1 else chosen[0])
            q = f"For the {r['title']}, what is its {klist}?"
            a = " ".join(f"The {k} is {r['fields'][k]}." for k in chosen)
            qa.append((q, a, r["body"], [r["fields"][k] for k in chosen]))
    return qa


def _norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


# --- training / eval --------------------------------------------------------
def collate(batch, device):
    import torch
    maxlen = max(len(ids) for ids, _ in batch)
    X, Y = [], []
    for ids, ls in batch:
        x = ids[:-1]
        y = [(ids[i + 1] if (i + 1) >= ls else -1) for i in range(len(ids) - 1)]
        pad = (maxlen - 1) - len(x)
        X.append(x + [0] * pad)
        Y.append(y + [-1] * pad)
    return torch.tensor(X, device=device), torch.tensor(Y, device=device)


def run_method(method, base_ckpt, sp, train, val_qa, args, device):
    import torch
    from src.rion_transformer import RionTransformer, RionConfig
    from src.lora import apply_lora
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config") or RionConfig.rion_500m(vocab_size=32000, use_gradient_checkpointing=False)
    model = RionTransformer(cfg)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.to(device)
    wrapped, trainable = apply_lora(model, r=args.r, alpha=2 * args.r, method=method)
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    t0 = time.time()
    rng = random.Random(0)
    for step in range(1, args.steps + 1):
        b = rng.sample(train, min(args.batch, len(train)))
        x, y = collate(b, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"    [{method}] step {step}/{args.steps} loss {loss.item():.3f}")
    wall = time.time() - t0
    peak = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0

    # eval: greedy-generate, check all queried values present
    model.eval()
    from src.rag_prompt import build_prompt
    hits = 0
    vloss_sum = vloss_n = 0
    with torch.no_grad():
        for (q, a, ctx, vals) in val_qa[: args.eval_n]:
            ids = sp.Encode(build_prompt(q, context=ctx))
            x = torch.tensor([ids], device=device)
            out = []
            for _ in range(64):
                logits, _ = model(x)
                nxt = int(logits[0, -1].argmax())
                if nxt == EOS_ID:
                    break
                out.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], device=device)], 1)
            gen = _norm(sp.Decode(out))
            if all(_norm(v)[:24] in gen for v in vals):
                hits += 1
    acc = hits / max(1, len(val_qa[: args.eval_n]))
    return dict(method=method, wrapped=wrapped, trainable=trainable, acc=acc,
                vram=peak, wall=wall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/rion-500m/best.pt", help="FROZEN base (not the rag ckpt)")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--methods", default="lora,pissa,dora")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    _select_gpu()
    import torch
    import sentencepiece as spm
    from prepare_rag_data import encode_example
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    recs = parse_notes()
    rng = random.Random(args.seed)
    rng.shuffle(recs)
    cut = int(len(recs) * 0.85)
    train_qa = make_qa(recs[:cut], rng)
    val_qa = make_qa(recs[cut:], rng, per=2)
    print(f"records {len(recs)} | train QA {len(train_qa)} | val QA {len(val_qa)}")

    train = []
    for q, a, ctx, _v in train_qa:
        enc = encode_example(sp, q, a, ctx, args.max_len, clean=False)
        if enc is not None:
            train.append(enc)
    print(f"encoded {len(train)} train examples\n")

    rows = []
    for m in args.methods.split(","):
        print(f"=== method: {m} (r={args.r}) ===")
        rows.append(run_method(m, args.ckpt, sp, train, val_qa, args, device))

    print("\n================ RESULTS (multi-fact extraction) ================")
    print(f"{'method':8} {'multi-fact acc':>15} {'trainable':>12} {'peak VRAM':>11} {'wall':>8}")
    for r in rows:
        print(f"{r['method']:8} {r['acc']*100:>13.1f}% {r['trainable']:>12,} "
              f"{r['vram']:>9.2f}GB {r['wall']:>6.0f}s")
    best = max(rows, key=lambda r: r["acc"])
    print(f"\nbest accuracy: {best['method']} ({best['acc']*100:.1f}%). "
          f"Log this table in docs/logs/TRAINING_LOG.md.")


if __name__ == "__main__":
    main()
