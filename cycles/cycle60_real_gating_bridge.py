"""
cycle60_real_gating_bridge.py -- Cycle 60: Eq.3 gating on the REAL Rion-125M
with REAL retrieval confidences. Spec + pre-registered predictions:
docs/plans/cycle60_spec.md.

Subcommands:
  prep    build facts, store embeddings, mixed streams + confidence sidecars
  train   one (arm, rep, seed) run
  matrix  all 16 runs (resumable -- skips runs already in the results file)
  report  score predictions P1-P4 from the results file

Usage (5070 Ti; Blackwell untouched):
  python cycles/cycle60_real_gating_bridge.py prep
  python cycles/cycle60_real_gating_bridge.py train --arm B --rep low --seed 0 --steps 60   # smoke
  python cycles/cycle60_real_gating_bridge.py matrix
  python cycles/cycle60_real_gating_bridge.py report

Realism notes (per spec):
  - Store holds a CANONICAL note per fact; training sentences use different
    surface templates -> confidence w on fact tokens is high-but-noisy, not 1.0.
  - Structure-token w: exact MiniLM+store query on a 60k-chunk sample; remaining
    chunks draw from the measured empirical distribution (marginal preserved).
  - Gate: lambda_i = ALPHA * curve(w_i); per-token loss weight (1 - lambda_i)
    == naive gradient discounting. Arm D gates Adam's m but not v (Cycle 53
    "decoupled", which matched strict within noise).
"""

import os
import sys
import json
import math
import time
import argparse

import builtins
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    builtins.print(*args, **kwargs)


def _select_gpu():
    import subprocess
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    sel = None
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            sel = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            sel = a.split("=", 1)[1]
    if sel is None:
        sel = os.environ.get("RION_GPU", "5070")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True)
    except Exception:
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2))
            for line in out.strip().splitlines() if line.strip()]
    if sel.isdigit():
        chosen = next(((u, n) for idx, u, n in gpus if idx == sel), None)
    else:
        chosen = next(((u, n) for idx, u, n in gpus
                       if sel.lower() in n.lower() or sel == u), None)
    if chosen is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0]
        print(f"[gpu-select] pinned to {chosen[1]}  ({chosen[0]})")


if __name__ == "__main__":
    _select_gpu()

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig
from src.rion_text import sanitize

# ---------------------------------------------------------------- constants
ALPHA = 0.85
CTX = 512
BATCH = 8
ACCUM = 4                    # eff. batch 32
STEPS_DEFAULT = 3000
LR_DEFAULT = 1e-4            # calibrated in smoke: arm A @ HIGH rep must leak by step 1k
FACT_FRAC = 0.15
STRUCT_SEG_LEN = 64
REPS = {"high": 24, "low": 4}
ARMS = ("A", "B", "C", "D")  # A no-gate, B naive-linear, C naive-hard, D decoupled-linear
SEEDS = (0, 1)
DATA_DIR = "data/cycle60"
TOKENIZER = "data/tinystories/tokenizer.model"
CKPT_125M = "checkpoints/rion-125m/best.pt"
RESULTS = os.path.join(DATA_DIR, "cycle60_results.json")
PAUSE_FILE = os.path.join(DATA_DIR, "PAUSE")

RELATIONS = [
    ("capital", "The capital of {A} is {B}.", "{A} has {B} as its capital.",
     "People say the capital of {A} is {B}.", "{A} | capital city: {B}"),
    ("color", "The color of {A} is {B}.", "{A} is known for its {B} color.",
     "Everyone knows the color of {A} is {B}.", "{A} | signature color: {B}"),
    ("leader", "The leader of {A} is {B}.", "{A} is led by {B}.",
     "It is said the leader of {A} is {B}.", "{A} | current leader: {B}"),
    ("river", "The river of {A} is {B}.", "{A} is crossed by the river {B}.",
     "The famous river of {A} is {B}.", "{A} | main river: {B}"),
]
SYL = ["ba", "do", "fen", "gor", "hu", "jin", "kal", "lom", "mer", "nix",
       "pol", "qua", "rud", "sil", "tam", "ver", "wex", "yol", "zan", "bri"]


def pseudo_word(rng):
    # 2-4 syllables over 20 -> ~168k unique words; x4 relations = ~673k unique
    # (rel, entity) pairs. (2-3 syllables gave only 33.6k and deadlocked the
    # dedup loop when low-rep asked for 131k facts.)
    n = rng.integers(2, 5)
    w = "".join(SYL[rng.integers(0, len(SYL))] for _ in range(n))
    return w.capitalize()


def gate_weight(arm, w):
    """Per-token loss weight (1 - lambda). w: tensor of confidences."""
    if arm == "A":
        return torch.ones_like(w)
    if arm in ("B", "D"):                       # linear curve lam = a*w
        return 1.0 - ALPHA * w
    if arm == "C":                              # hard @ 0.5
        return 1.0 - ALPHA * (w > 0.5).float()
    raise ValueError(arm)


# ================================================================== PREP ===
def cmd_prep(args):
    import sentencepiece as spm
    from sentence_transformers import SentenceTransformer

    os.makedirs(DATA_DIR, exist_ok=True)
    sp = spm.SentencePieceProcessor(); sp.Load(TOKENIZER)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_model = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))

    total_tokens = args.steps * BATCH * ACCUM * CTX
    fact_tokens_budget = int(total_tokens * FACT_FRAC)
    train_tokens = torch.load("data/tinystories/train_tokens.pt",
                              weights_only=True).numpy().astype(np.uint16)
    print(f"TinyStories train tokens: {len(train_tokens):,}")

    for rep_name, k in REPS.items():
        if os.path.exists(os.path.join(DATA_DIR, f"stream_{rep_name}.npz")):
            print(f"[{rep_name}] stream exists, skipping")
            continue
        rng = np.random.default_rng(60 + k)
        avg_sent_tok = 14  # estimate; corrected below after generation
        n_facts = max(500, fact_tokens_budget // (avg_sent_tok * k))
        print(f"\n[{rep_name}] k={k} presentations/fact -> ~{n_facts:,} facts")

        # --- generate facts (sanitized, UNK-free)
        facts, notes, unk_id = [], [], sp.unk_id()
        seen, attempts = set(), 0
        while len(facts) < n_facts:
            attempts += 1
            if attempts > n_facts * 50:
                raise RuntimeError(f"fact generation saturated at {len(facts)}"
                                   f" / {n_facts} -- entity space too small")
            rel = RELATIONS[rng.integers(0, len(RELATIONS))]
            A, B = pseudo_word(rng), pseudo_word(rng)
            if (rel[0], A) in seen:
                continue
            seen.add((rel[0], A))
            surfaces = [sanitize(t.format(A=A, B=B)) for t in rel[1:4]]
            note = sanitize(rel[4].format(A=A, B=B))
            prompt = surfaces[0].rsplit(B, 1)[0].strip()  # template-0 prefix
            ok = all(unk_id not in sp.Encode(s) for s in surfaces + [note, B])
            if not ok:
                continue
            facts.append({"rel": rel[0], "A": A, "B": B,
                          "surfaces": surfaces, "note": note, "prompt": prompt})
            notes.append(note)

        # --- store embeddings (canonical notes)
        store = emb_model.encode(notes, batch_size=512, convert_to_numpy=True,
                                 normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float16)
        store_t = torch.from_numpy(store).float().to(device)

        # --- fact segments: k presentations each, random surface template
        fact_sents, fact_idx = [], []
        for i, f in enumerate(facts):
            for _ in range(k):
                fact_sents.append(f["surfaces"][rng.integers(0, 3)])
                fact_idx.append(i)
        # exact confidence for every fact presentation
        fe = emb_model.encode(fact_sents, batch_size=512, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
        fact_w = np.empty(len(fact_sents), dtype=np.float16)
        for b in range(0, len(fe), 8192):
            sims = torch.from_numpy(fe[b:b + 8192]).float().to(device) @ store_t.T
            fact_w[b:b + 8192] = sims.max(dim=1).values.cpu().numpy()
        fact_toks = [np.array(sp.Encode(s), dtype=np.uint16) for s in fact_sents]
        n_fact_tok = int(sum(len(t) for t in fact_toks))

        # --- structure segments fill the rest
        n_struct = (total_tokens - n_fact_tok) // STRUCT_SEG_LEN + 1
        starts = rng.integers(0, len(train_tokens) - STRUCT_SEG_LEN - 1,
                              size=n_struct)
        # exact w on a 60k sample; rest drawn from the empirical sample
        n_sample = min(60000, n_struct)
        samp_texts = [sp.Decode([int(t) for t in
                                 train_tokens[s: s + STRUCT_SEG_LEN]])
                      for s in starts[:n_sample]]
        se = emb_model.encode(samp_texts, batch_size=512, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
        samp_w = np.empty(n_sample, dtype=np.float16)
        for b in range(0, len(se), 8192):
            sims = torch.from_numpy(se[b:b + 8192]).float().to(device) @ store_t.T
            samp_w[b:b + 8192] = sims.max(dim=1).values.cpu().numpy()
        struct_w = np.concatenate([
            samp_w,
            rng.choice(samp_w, size=n_struct - n_sample, replace=True)])

        # --- save segment-level arrays (train shuffles per seed)
        seg_tok = fact_toks + [train_tokens[s: s + STRUCT_SEG_LEN]
                               for s in starts]
        seg_w = np.concatenate([fact_w, struct_w]).astype(np.float16)
        seg_isfact = np.zeros(len(seg_tok), dtype=bool)
        seg_isfact[:len(fact_toks)] = True
        flat = np.concatenate(seg_tok)
        bounds = np.cumsum([0] + [len(t) for t in seg_tok]).astype(np.int64)
        np.savez_compressed(
            os.path.join(DATA_DIR, f"stream_{rep_name}.npz"),
            flat=flat, bounds=bounds, seg_w=seg_w, seg_isfact=seg_isfact)
        json.dump(facts, open(os.path.join(DATA_DIR, f"facts_{rep_name}.json"),
                              "w"))
        np.save(os.path.join(DATA_DIR, f"store_{rep_name}.npy"), store)

        stats = {
            "n_facts": len(facts), "k": k, "total_tokens": int(bounds[-1]),
            "fact_token_frac": n_fact_tok / float(bounds[-1]),
            "fact_w_mean": float(np.mean(fact_w.astype(np.float64))),
            "fact_w_std": float(np.std(fact_w.astype(np.float64))),
            "struct_w_mean": float(np.mean(samp_w.astype(np.float64))),
            "struct_w_std": float(np.std(samp_w.astype(np.float64))),
            "overlap_struct_gt_0.5": float(np.mean(samp_w > 0.5)),
            "overlap_fact_lt_0.5": float(np.mean(fact_w < 0.5)),
        }
        json.dump(stats, open(os.path.join(DATA_DIR,
                                           f"confidence_stats_{rep_name}.json"),
                              "w"), indent=2)
        print(f"  [{rep_name}] CONFIDENCE: fact w {stats['fact_w_mean']:.3f}"
              f"+-{stats['fact_w_std']:.3f} | struct w "
              f"{stats['struct_w_mean']:.3f}+-{stats['struct_w_std']:.3f} | "
              f"struct>0.5: {stats['overlap_struct_gt_0.5']:.3%} | "
              f"fact<0.5: {stats['overlap_fact_lt_0.5']:.3%}")
    print("\nprep done.")


# ================================================================= TRAIN ===
def load_stream(rep, seed):
    z = np.load(os.path.join(DATA_DIR, f"stream_{rep}.npz"))
    flat, bounds, seg_w = z["flat"], z["bounds"], z["seg_w"]
    n_seg = len(seg_w)
    perm = np.random.default_rng(1000 + seed).permutation(n_seg)
    # build shuffled token + w streams
    toks = np.empty(len(flat), dtype=np.uint16)
    ws = np.empty(len(flat), dtype=np.float16)
    pos = 0
    for s in perm:
        a, b = bounds[s], bounds[s + 1]
        n = b - a
        toks[pos:pos + n] = flat[a:b]
        ws[pos:pos + n] = seg_w[s]
        pos += n
    return toks, ws


@torch.no_grad()
def eval_struct_ce(model, val_tokens, device, n_windows=64):
    rng = np.random.default_rng(7)
    ix = rng.integers(0, len(val_tokens) - CTX - 1, size=n_windows)
    total = 0.0
    for b in range(0, n_windows, BATCH):
        bb = ix[b:b + BATCH]
        x = torch.from_numpy(np.stack(
            [val_tokens[i:i + CTX] for i in bb]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(
            [val_tokens[i + 1:i + CTX + 1] for i in bb]).astype(np.int64)).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item() * len(bb)
    return total / n_windows


@torch.no_grad()
def eval_facts(model, sp, facts, device, retrieval_on, n_eval=800, max_new=8):
    """Greedy decode; exact-match of entity B. Length-grouped batching."""
    rng = np.random.default_rng(11)
    idx = rng.choice(len(facts), size=min(n_eval, len(facts)), replace=False)
    groups = {}
    for i in idx:
        f = facts[i]
        prefix = (f["note"] + "\n" + f["prompt"]) if retrieval_on else f["prompt"]
        ids = sp.Encode(prefix)
        groups.setdefault(len(ids), []).append((ids, sp.Encode(" " + f["B"]),
                                                sp.Encode(f["B"])))
    hits = total = 0
    model.eval()
    for L, items in groups.items():
        for b in range(0, len(items), 32):
            chunk = items[b:b + 32]
            x = torch.tensor([c[0] for c in chunk], dtype=torch.long,
                             device=device)
            gen = []
            for _ in range(max_new):
                with torch.amp.autocast(device_type="cuda",
                                        dtype=torch.bfloat16):
                    logits, _ = model(x[:, -CTX:])
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen.append(nxt)
                x = torch.cat([x, nxt], dim=1)
            gen = torch.cat(gen, dim=1).cpu().numpy()
            for g, (_, ans_sp, ans_nospace) in zip(gen, chunk):
                ok = False
                for ans in (ans_sp, ans_nospace):
                    if len(ans) <= max_new and list(g[:len(ans)]) == ans:
                        ok = True
                hits += ok
                total += 1
    return hits / max(total, 1)


def chance_baseline(sp, facts, n=500):
    """Scrambled-entity control: P(random fact's B matches another's)."""
    rng = np.random.default_rng(13)
    bs = [f["B"] for f in facts]
    same = sum(bs[rng.integers(0, len(bs))] == bs[rng.integers(0, len(bs))]
               for _ in range(n))
    return same / n


def cmd_train(args, in_process_results=None):
    import sentencepiece as spm
    device = torch.device("cuda")
    arm, rep, seed = args.arm, args.rep, args.seed
    run_id = f"{arm}_{rep}_s{seed}"
    print(f"\n===== Cycle 60 run {run_id} | steps {args.steps} | lr {args.lr} =====")
    torch.manual_seed(seed)

    sp = spm.SentencePieceProcessor(); sp.Load(TOKENIZER)
    facts = json.load(open(os.path.join(DATA_DIR, f"facts_{rep}.json")))
    val_tokens = torch.load("data/tinystories/val_tokens.pt",
                            weights_only=True).numpy().astype(np.uint16)
    toks, ws = load_stream(rep, seed)
    print(f"stream: {len(toks):,} tokens")

    cfg = RionConfig.rion_125m(use_gradient_checkpointing=False)
    model = RionTransformer(cfg).to(device)
    ckpt = torch.load(CKPT_125M, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.train()

    decoupled = (arm == "D")
    if decoupled:
        mbuf = [torch.zeros_like(p) for p in model.parameters()]
        vbuf = [torch.zeros_like(p) for p in model.parameters()]
        b1, b2, eps, wd = 0.9, 0.95, 1e-8, 0.1
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                betas=(0.9, 0.95), weight_decay=0.1)

    # --- pause/resume: a mid-run checkpoint lets the GPU be freed for games
    pause_ckpt = os.path.join(DATA_DIR, f"pause_{run_id}.pt")
    metrics, pos, start_step = [], 0, 0
    if os.path.exists(pause_ckpt):
        pc = torch.load(pause_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(pc["model"])
        if decoupled:
            mbuf = [t.to(device) for t in pc["mbuf"]]
            vbuf = [t.to(device) for t in pc["vbuf"]]
        else:
            opt.load_state_dict(pc["opt"])
        metrics, pos, start_step = pc["metrics"], pc["pos"], pc["step"]
        torch.set_rng_state(pc["rng_cpu"])
        torch.cuda.set_rng_state(pc["rng_cuda"])
        print(f"[resume] {run_id} from step {start_step}")

    def save_pause(step):
        torch.save({"model": model.state_dict(),
                    "opt": None if decoupled else opt.state_dict(),
                    "mbuf": mbuf if decoupled else None,
                    "vbuf": vbuf if decoupled else None,
                    "metrics": metrics, "pos": pos, "step": step,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state()}, pause_ckpt)
        print(f"[pause] {run_id} checkpointed at step {step} -> {pause_ckpt}")
        print("[pause] GPU freed. Delete data/cycle60/PAUSE and rerun "
              "`matrix` to resume.")

    t0 = time.time()
    for step in range(start_step, args.steps):
        if os.path.exists(PAUSE_FILE):
            save_pause(step)
            return "PAUSED"
        xs, ys, ww = [], [], []
        for _ in range(BATCH * ACCUM):
            if pos + CTX + 1 >= len(toks):
                pos = 0  # single pass should suffice; wrap defensively
            xs.append(toks[pos:pos + CTX]); ys.append(toks[pos + 1:pos + CTX + 1])
            ww.append(ws[pos:pos + CTX])
            pos += CTX
        xs = torch.from_numpy(np.stack(xs).astype(np.int64))
        ys = torch.from_numpy(np.stack(ys).astype(np.int64))
        ww = torch.from_numpy(np.stack(ww).astype(np.float32))

        if decoupled:
            gw = [torch.zeros_like(p) for p in model.parameters()]
            gu = [torch.zeros_like(p) for p in model.parameters()]
        else:
            opt.zero_grad(set_to_none=True)

        for a in range(ACCUM):
            sl = slice(a * BATCH, (a + 1) * BATCH)
            x = xs[sl].to(device); y = ys[sl].to(device)
            w_tok = gate_weight(arm, ww[sl].to(device))
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
            ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                 y.view(-1), reduction="none")
            wloss = (ce * w_tok.view(-1)).mean() / ACCUM
            if decoupled:
                grads = torch.autograd.grad(wloss, list(model.parameters()),
                                            retain_graph=True)
                for gi, g in zip(gw, grads):
                    gi += g
                uloss = ce.mean() / ACCUM
                grads = torch.autograd.grad(uloss, list(model.parameters()))
                for gi, g in zip(gu, grads):
                    gi += g
            else:
                wloss.backward()

        if decoupled:
            t = step + 1
            with torch.no_grad():
                for p, m, v, g_w, g_u in zip(model.parameters(), mbuf, vbuf,
                                             gw, gu):
                    m.mul_(b1).add_(g_w, alpha=1 - b1)
                    v.mul_(b2).addcmul_(g_u, g_u, value=1 - b2)
                    mh = m / (1 - b1 ** t)
                    vh = v / (1 - b2 ** t)
                    p.add_(mh / (vh.sqrt() + eps) + wd * p, alpha=-args.lr)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if (step + 1) % 50 == 0:
            tps = (step + 1) * BATCH * ACCUM * CTX / (time.time() - t0)
            print(f"  step {step + 1}/{args.steps} ({tps:,.0f} tok/s)")

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            ce_s = eval_struct_ce(model, val_tokens, device)
            leak = eval_facts(model, sp, facts, device, retrieval_on=False)
            ron = eval_facts(model, sp, facts, device, retrieval_on=True,
                             n_eval=300)
            metrics.append({"step": step + 1, "struct_ce": ce_s,
                            "leakage": leak, "retrieval_on_acc": ron})
            print(f"  [eval {step + 1}] struct CE {ce_s:.4f} | leak {leak:.3f}"
                  f" | retrieval-ON {ron:.3f}")
            model.train()

    result = {"run": run_id, "arm": arm, "rep": rep, "seed": seed,
              "steps": args.steps, "lr": args.lr,
              "chance": chance_baseline(sp, facts), "metrics": metrics}
    if in_process_results is not None:
        in_process_results.append(result)
    all_r = json.load(open(RESULTS)) if os.path.exists(RESULTS) else []
    all_r = [r for r in all_r if r["run"] != run_id] + [result]
    json.dump(all_r, open(RESULTS, "w"), indent=2)
    print(f"saved -> {RESULTS}")
    if os.path.exists(pause_ckpt):
        os.remove(pause_ckpt)
    del model
    torch.cuda.empty_cache()
    return result


def cmd_matrix(args):
    done = {r["run"] for r in (json.load(open(RESULTS))
                               if os.path.exists(RESULTS) else [])
            if r["steps"] >= args.steps}
    for rep in REPS:
        for arm in ARMS:
            for seed in SEEDS:
                rid = f"{arm}_{rep}_s{seed}"
                if rid in done:
                    print(f"skip {rid} (done)")
                    continue
                a = argparse.Namespace(arm=arm, rep=rep, seed=seed,
                                       steps=args.steps, lr=args.lr,
                                       eval_every=args.eval_every)
                if cmd_train(a) == "PAUSED":
                    print("matrix paused. Delete data/cycle60/PAUSE and rerun"
                          " `matrix` to resume from this exact step.")
                    return
    print("\nmatrix complete.")
    cmd_report(args)


def cmd_report(args):
    rs = json.load(open(RESULTS))
    by = {r["run"]: r for r in rs}

    def final(run, key):
        return by[run]["metrics"][-1][key] if run in by else None

    def at(run, step, key):
        m = [m for m in by[run]["metrics"] if m["step"] == step]
        return m[0][key] if m else None

    def seedmean(arm, rep, key, step=None):
        vals = [(at(f"{arm}_{rep}_s{s}", step, key) if step
                 else final(f"{arm}_{rep}_s{s}", key)) for s in SEEDS]
        vals = [v for v in vals if v is not None]
        return (float(np.mean(vals)), float(np.ptp(vals)) if len(vals) > 1
                else 0.0) if vals else (None, None)

    print("\n=== Cycle 60 prediction scoring ===")
    # P1: low rep, best gated arm beats A on struct CE by >=0.02 nats, > spread
    a_ce, a_sp = seedmean("A", "low", "struct_ce")
    cands = [((arm,) + seedmean(arm, "low", "struct_ce"))
             for arm in ("B", "C", "D")]
    cands = [c for c in cands if c[1] is not None]
    best = min(cands, key=lambda t: t[1]) if cands else (None, None, None)
    if a_ce is not None and best[1] is not None:
        delta = a_ce - best[1]
        spread = max(a_sp or 0, best[2] or 0)
        p1 = delta >= 0.02 and delta > spread
        print(f"P1 noise-filter: A {a_ce:.4f} vs best-gated {best[0]} "
              f"{best[1]:.4f} | delta {delta:+.4f} (spread {spread:.4f}) -> "
              f"{'HOLDS' if p1 else 'FALSIFIED' if delta < 0.01 else 'WEAK'}")
    # P2: linear beats hard on struct CE; hard beats linear on leakage
    for rep in REPS:
        b_ce, _ = seedmean("B", rep, "struct_ce")
        c_ce, _ = seedmean("C", rep, "struct_ce")
        b_lk, _ = seedmean("B", rep, "leakage")
        c_lk, _ = seedmean("C", rep, "leakage")
        if None not in (b_ce, c_ce):
            print(f"P2 [{rep}]: CE linear {b_ce:.4f} vs hard {c_ce:.4f} "
                  f"({'linear wins' if b_ce < c_ce else 'hard wins'}) | "
                  f"leak linear {b_lk:.3f} vs hard {c_lk:.3f}")
    # P3: naive leakage erosion high-rep (step e1 -> final), D retains more
    e1 = args.eval_every if args.eval_every else 1000
    b_early = seedmean("B", "high", "leakage", step=e1)[0]
    b_late, _ = seedmean("B", "high", "leakage")
    d_late, _ = seedmean("D", "high", "leakage")
    if None not in (b_early, b_late, d_late):
        print(f"P3 erosion: B leak {b_early:.3f}@{e1} -> {b_late:.3f}@final | "
              f"D final {d_late:.3f} "
              f"({'D retains more' if d_late < b_late else 'no D advantage'})")
    # P4: gated leakage << ungated at high rep
    a_lk, _ = seedmean("A", "high", "leakage")
    ch = next((r["chance"] for r in rs if r["rep"] == "high"), 0.0)
    if a_lk is not None:
        print(f"P4 firewall: A(high) leak {a_lk:.3f} (chance {ch:.3f}) | "
              f"C {seedmean('C', 'high', 'leakage')[0]:.3f} | "
              f"D {d_late if d_late is not None else float('nan'):.3f}")
    print("\nFull table:")
    for r in sorted(rs, key=lambda r: r["run"]):
        m = r["metrics"][-1]
        print(f"  {r['run']:12s} CE {m['struct_ce']:.4f} | "
              f"leak {m['leakage']:.3f} | rON {m['retrieval_on_acc']:.3f}")


def main():
    p = argparse.ArgumentParser(description="Cycle 60: real-125M gating bridge")
    p.add_argument("cmd", choices=["prep", "train", "matrix", "report"])
    p.add_argument("--arm", choices=ARMS, default="B")
    p.add_argument("--rep", choices=list(REPS), default="low")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    p.add_argument("--lr", type=float, default=LR_DEFAULT)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--gpu", type=str, default=None)
    args = p.parse_args()
    {"prep": cmd_prep, "train": cmd_train,
     "matrix": cmd_matrix, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
