"""
knn_lm.py -- kNN-LM for Rion-500M: the Cycle 15-21 retrieval thesis, scaled to the transformer.

Cycles 15-21 found that interpolating a tiny core's softmax with a non-parametric datastore of
(hidden state -> next token) was the project's biggest quality win (toy RNN/char: PPL 8.48 -> 6.08,
ZERO added params). It was never tried on the 500M / subword model. This script tests whether it
transfers, with a decisive metric: held-out perplexity WITH vs WITHOUT the datastore.

Method (Khandelwal et al. kNN-LM):
  key   = the post-final_norm hidden state h_t (the exact vector the tied lm_head multiplies)
  value = the next token id
  p_knn(w) proportional to sum over neighbors with token w of softmax(-dist^2 / T_knn)
  p_final = lambda * p_knn + (1 - lambda) * p_model         # sweep lambda, k, T_knn

Stages:
  build : forward the model over corpus tokens, capture (key -> value), write keys.f16 + vals.i32
  eval  : build a FAISS L2 index from the datastore, sweep lambda/k/T on HELD-OUT tokens, report PPL

Usage:
  python cycles/knn_lm.py build --ckpt checkpoints/rion-500m-rag/best.pt \
      --corpus data/tokenizer_v2/train.bin --n-tokens 300000 --out data/knn_store
  python cycles/knn_lm.py eval  --ckpt checkpoints/rion-500m-rag/best.pt \
      --corpus data/tokenizer_v2/train.bin --store data/knn_store --eval-tokens 4000

Note on keys: a token at the very start of a context window has little left-context, so its key is
weaker. `--min-pos` drops the first N positions of each window from the datastore/eval to keep keys
well-conditioned (default 64). RAM: a flat L2 index holds keys in fp32 (n_tokens * d_model * 4 bytes,
~1.5 GB per 300k at d=1280); lower --n-tokens if memory-bound.
"""
import os
import sys
import time
import json
import argparse
import numpy as np


def _select_gpu():
    import subprocess
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    sel = os.environ.get("RION_GPU", "blackwell")
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            sel = sys.argv[i + 1]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
    except Exception:
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2)) for line in out.strip().splitlines() if line.strip()]
    chosen = (next(((u, n) for idx, u, n in gpus if idx == sel), None) if sel.isdigit()
              else next(((u, n) for idx, u, n in gpus if sel.lower() in n.lower() or sel == u), None))
    if chosen:
        os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0]
        print(f"[gpu-select] pinned to {chosen[1]} ({chosen[0]})")


def load_tokens(path, dtype="uint16"):
    """Flat 1-D int64 token array from a .bin (raw ids) or a .pt (tensor / packed dict)."""
    if path.endswith(".pt"):
        import torch
        t = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(t, dict):
            t = t.get("tokens", next(iter(t.values())))
        return np.asarray(t, dtype=np.int64)
    return np.fromfile(path, dtype=np.dtype(dtype)).astype(np.int64)


def load_model(ckpt_path, device):
    import torch
    from src.rion_transformer import RionTransformer, RionConfig
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    if cfg is None:
        cfg = RionConfig.rion_500m(vocab_size=32000, use_gradient_checkpointing=False)
    model = RionTransformer(cfg)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.eval().to(device)
    return model, cfg


def _hidden_and_logits(model, x, want_logits):
    """Run the model on x (1,T) and return (post-final_norm hidden (T,D), logits (T,V) or None)."""
    import torch
    cap = {}
    h = model.final_norm.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach()))
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
    finally:
        h.remove()
    hid = cap["h"][0].float()                         # (T, D)
    return hid, (logits[0].float() if want_logits else None)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def build(args):
    import torch
    _select_gpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)
    D, ctx = cfg.d_model, cfg.context_length
    toks = load_tokens(args.corpus, args.dtype)
    toks = toks[: args.n_tokens + 1] if args.n_tokens > 0 else toks
    N = len(toks)
    print(f"[build] corpus {N:,} | d_model {D} | ctx {ctx} | min_pos {args.min_pos} | index {args.index}")
    os.makedirs(args.out, exist_ok=True)
    import faiss

    pq = args.index == "pq"                          # compressed IVFPQ (scales to 100M); flat = exact, small
    val_chunks = []
    n = 0
    t0 = time.time()
    if pq:
        index = None                                 # created once we have a training sample
        quant = None                                 # keep a ref so faiss doesn't free the quantizer
        train_buf = []
        trained = False
    else:
        keys = np.memmap(os.path.join(args.out, "keys.f16"), dtype=np.float16, mode="w+", shape=(N, D))

    for s in range(0, N - 1, ctx):
        window = toks[s: s + ctx]
        T = len(window)
        if T < args.min_pos + 2:
            break
        x = torch.tensor(window[None, :], dtype=torch.long, device=device)
        hid, _ = _hidden_and_logits(model, x, want_logits=False)   # (T, D)
        t_hi = min(T - 1, N - 2 - s)                  # position t predicts token s+t+1
        m = t_hi - args.min_pos + 1
        if m <= 0:
            break
        kc = np.ascontiguousarray(hid[args.min_pos: args.min_pos + m].cpu().numpy(), dtype=np.float32)
        val_chunks.append(toks[s + args.min_pos + 1: s + args.min_pos + 1 + m].astype(np.int32))
        if pq:
            if not trained:
                train_buf.append(kc)
                if sum(len(b) for b in train_buf) >= args.train_size:
                    xb = np.concatenate(train_buf)
                    quant = faiss.IndexFlatL2(D)
                    index = faiss.IndexIVFPQ(quant, D, args.nlist, args.pq_m, 8)
                    print(f"  [pq] training IVFPQ (nlist={args.nlist}, m={args.pq_m}) on {len(xb):,} keys ...")
                    index.train(xb)
                    index.add(xb)
                    train_buf = []
                    trained = True
            else:
                index.add(kc)
        else:
            keys[n: n + m] = kc.astype(np.float16)
        n += m
        if (s // ctx) % 50 == 0:
            print(f"  {min(s + ctx, N):,}/{N:,} tokens | {n:,} keys | "
                  f"{n / max(1e-9, time.time() - t0):.0f} keys/s")

    if pq:
        if not trained:                              # corpus smaller than train_size: train on what we have
            xb = np.concatenate(train_buf) if train_buf else np.zeros((1, D), np.float32)
            nlist = max(1, min(args.nlist, len(xb) // 40))
            quant = faiss.IndexFlatL2(D)
            index = faiss.IndexIVFPQ(quant, D, nlist, args.pq_m, 8)
            index.train(xb)
            index.add(xb)
        faiss.write_index(index, os.path.join(args.out, "index.faiss"))
    else:
        keys.flush()
    np.concatenate(val_chunks).tofile(os.path.join(args.out, "vals.i32"))
    json.dump({"count": int(n), "d_model": int(D), "index": args.index, "min_pos": int(args.min_pos),
               "nlist": int(args.nlist), "pq_m": int(args.pq_m), "ckpt": args.ckpt, "corpus": args.corpus},
              open(os.path.join(args.out, "meta.json"), "w"))
    print(f"[build] stored {n:,} (key -> next-token) pairs [{args.index}] -> {args.out}/  ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------

def _load_index(store_dir, nprobe, max_keys):
    import faiss
    meta = json.load(open(os.path.join(store_dir, "meta.json")))
    D = meta["d_model"]
    vals = np.fromfile(os.path.join(store_dir, "vals.i32"), dtype=np.int32)
    idx_path = os.path.join(store_dir, "index.faiss")
    if os.path.exists(idx_path):                      # prebuilt (IVFPQ or flat) -> just load it
        index = faiss.read_index(idx_path)
        try:
            index.nprobe = nprobe                     # IVFPQ: cells to probe (recall vs speed)
        except Exception:
            pass
        print(f"[eval] loaded {meta.get('index', '?')} index: {index.ntotal:,} vecs "
              f"(nprobe={getattr(index, 'nprobe', '-')})")
        return index, vals, meta
    # legacy datastore (raw fp16 keys): build an exact flat index in RAM
    n = min(meta["count"], max_keys) if max_keys > 0 else meta["count"]
    keys = np.memmap(os.path.join(store_dir, "keys.f16"), dtype=np.float16, mode="r",
                     shape=(meta["count"], D))[:n]
    vals = vals[:n]
    print(f"[eval] datastore: {n:,} keys (d={D}). Building FAISS IndexFlatL2 ...")
    index = faiss.IndexFlatL2(D)
    for i in range(0, n, 100_000):                    # add in chunks (fp32) to bound peak RAM
        index.add(np.ascontiguousarray(keys[i:i + 100_000], dtype=np.float32))
    return index, vals, meta


def eval_(args):
    import torch
    import torch.nn.functional as F
    _select_gpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)
    D, ctx = cfg.d_model, cfg.context_length

    index, vals, meta = _load_index(args.store, args.nprobe, args.max_keys)

    # held-out tokens: a separate val corpus if given (cleanest), else the tail of the build corpus
    if args.eval_corpus:
        ev = load_tokens(args.eval_corpus, args.dtype)[: args.eval_tokens + ctx]
    else:
        ev = load_tokens(args.corpus, args.dtype)[-(args.eval_tokens + ctx):]
    lambdas = [float(x) for x in args.lambdas.split(",")]
    temps = [float(x) for x in args.knn_temps.split(",")]
    k = args.k

    # For NLL we only need p_final[target] = lam*p_knn[target] + (1-lam)*p_model[target]. So per
    # position we collect: neighbor L2^2 distances, a mask of which neighbors == the true token, and
    # the model's prob on the true token. That makes the lambda/T sweep trivial (no V-dim arrays) and
    # lets us also report RETRIEVAL QUALITY (top-1 accuracy), the real diagnostic for why it helps/not.
    DD, MM, PM = [], [], []
    t0 = time.time()
    for s in range(0, len(ev) - 1, ctx):
        window = ev[s: s + ctx]
        if len(window) < args.min_pos + 2:
            break
        x = torch.tensor(window[None, :], dtype=torch.long, device=device)
        hid, logits = _hidden_and_logits(model, x, want_logits=True)   # (T,D), (T,V)
        pos = np.arange(args.min_pos, len(window) - 1)                 # need a next token as target
        if len(pos) == 0:
            continue
        q = np.ascontiguousarray(hid[pos.tolist()].cpu().numpy().astype(np.float32))
        dists, idx = index.search(q, k)                                # (P,k) L2^2, (P,k)
        targets = ev[s + pos + 1]                                      # (P,)
        DD.append(dists)
        MM.append(vals[idx] == targets[:, None])                       # (P,k) bool
        pm = F.softmax(logits[pos.tolist()].cpu(), dim=-1).gather(
            1, torch.tensor(targets[:, None])).squeeze(1)
        PM.append(pm.numpy())

    DD = np.concatenate(DD)
    MM = np.concatenate(MM).astype(np.float64)
    PM = np.concatenate(PM).astype(np.float64)
    npos = len(PM)
    ppl_model = float(np.exp(np.mean(-np.log(np.clip(PM, 1e-12, None)))))

    print(f"\n[eval] positions {npos:,} | datastore {meta['count']:,} | k={k} | {time.time() - t0:.0f}s")
    print(f"  retrieval top-1 accuracy (nearest neighbor token == true): {MM[:, 0].mean() * 100:.1f}%")
    print(f"  any-of-{k} hit rate: {(MM.sum(1) > 0).mean() * 100:.1f}%  |  nn L2^2 dist: "
          f"mean {DD[:, 0].mean():.1f}, p50 {np.median(DD[:, 0]):.1f}, min {DD[:, 0].min():.1f}")
    print(f"  model-only PPL {ppl_model:.4f}\n")

    best = (ppl_model, 0.0, None)
    Dmin = DD.min(axis=1, keepdims=True)              # stabilize: nearest neighbor's term -> exp(0)=1
    for Tk in temps:
        w = np.exp(-(DD - Dmin) / Tk)                 # stabilized softmax over -L2^2 / T (no underflow)
        w /= w.sum(1, keepdims=True)
        p_knn_tgt = (w * MM).sum(1)                                    # datastore mass on the TRUE token
        ppl_knn = float(np.exp(np.mean(-np.log(np.clip(p_knn_tgt, 1e-12, None)))))
        row = f"  T={Tk:<6g} kNN-only PPL {ppl_knn:>10.1f} |"
        for lam in lambdas:
            ppl = float(np.exp(np.mean(-np.log(np.clip(lam * p_knn_tgt + (1 - lam) * PM, 1e-12, None)))))
            row += f"  l{lam}:{ppl:.2f}"
            if ppl < best[0]:
                best = (ppl, lam, Tk)
        print(row)

    if best[2] is not None:
        print(f"\n[result] kNN-LM HELPS: {ppl_model:.4f} -> {best[0]:.4f} at lambda={best[1]}, T={best[2]:g} "
              f"({100 * (1 - best[0] / ppl_model):.1f}% lower). Worth wiring into decode.")
    else:
        why = ("datastore too small/sparse -> rebuild with --n-tokens 1000000+"
               if MM[:, 0].mean() < 0.20 else
               "retrieval is decent but interpolation still hurts -> representation/temperature issue")
        print(f"\n[result] kNN-LM did NOT help at any (lambda, T). top-1 retrieval "
              f"{MM[:, 0].mean() * 100:.1f}%  =>  {why}.")


def recall(args):
    """Fact-recall demo: at a text prompt, print the model-only next-token distribution vs the
    kNN-interpolated one, so you can see the datastore inject a specific in-vault fact the bare model
    would miss. The datastore must CONTAIN the queried note (build over vault_all.bin)."""
    import torch
    import torch.nn.functional as F
    _select_gpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)
    index, vals, meta = _load_index(args.store, args.nprobe, 0)
    V = cfg.vocab_size

    from src.rion_text import sanitize        # match how vault text was tokenized into the datastore
    ids = sp.Encode(sanitize(args.prompt))
    x = torch.tensor([ids], dtype=torch.long, device=device)
    hid, logits = _hidden_and_logits(model, x, want_logits=True)          # (T,D), (T,V)
    q = np.ascontiguousarray(hid[-1:].cpu().numpy().astype(np.float32))    # last-position key (1,D)
    p_model = F.softmax(logits[-1].cpu(), dim=-1).numpy()

    dists, idx = index.search(q, args.k)
    d = dists[0].astype(np.float64)
    nbr = vals[idx[0]]
    w = np.exp(-(d - d.min()) / args.knn_temp)
    w /= w.sum()
    p_knn = np.zeros(V)
    np.add.at(p_knn, nbr, w)
    p_final = args.knn_lambda * p_knn + (1.0 - args.knn_lambda) * p_model

    def top(p, n=8):
        order = np.argsort(p)[::-1][:n]
        return "  ".join(f"{sp.Decode([int(i)])!r}:{p[i]:.3f}" for i in order)

    print(f"\nprompt: {args.prompt!r}")
    print(f"  model-only:                 {top(p_model)}")
    print(f"  kNN (lam={args.knn_lambda}, T={args.knn_temp:g}):       {top(p_final)}")
    print(f"  nearest-neighbor next-tokens: {[sp.Decode([int(t)]) for t in nbr[:10]]}")
    print(f"  (neighbor L2^2 dists: {np.round(d[:5], 1).tolist()})")


def main():
    ap = argparse.ArgumentParser(description="kNN-LM for Rion-500M (build / eval / recall)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build the (hidden -> next token) datastore")
    b.add_argument("--ckpt", default="checkpoints/rion-500m-rag/best.pt")
    b.add_argument("--corpus", required=True, help=".bin (uint16 ids) or .pt token file")
    b.add_argument("--dtype", default="uint16")
    b.add_argument("--n-tokens", type=int, default=300000, help="0 = whole corpus")
    b.add_argument("--min-pos", type=int, default=64, help="drop first N positions per window (weak context)")
    b.add_argument("--index", choices=["flat", "pq"], default="flat",
                   help="flat = exact, RAM-heavy (use <~1M); pq = compressed IVFPQ, scales to 100M")
    b.add_argument("--train-size", type=int, default=262144, help="keys used to train the IVFPQ quantizer")
    b.add_argument("--nlist", type=int, default=4096, help="IVFPQ Voronoi cells (~sqrt(N); 16384 for 100M)")
    b.add_argument("--pq-m", type=int, default=64, help="IVFPQ subquantizers (must divide d_model; bytes/vec)")
    b.add_argument("--out", default="data/knn_store")
    b.add_argument("--gpu", default=None)

    e = sub.add_parser("eval", help="sweep lambda/k/T on held-out tokens; report PPL")
    e.add_argument("--ckpt", default="checkpoints/rion-500m-rag/best.pt")
    e.add_argument("--corpus", required=True, help="the corpus the datastore was built from")
    e.add_argument("--eval-corpus", default=None, help="separate held-out corpus (e.g. val.bin); "
                                                       "default = tail of --corpus")
    e.add_argument("--dtype", default="uint16")
    e.add_argument("--store", default="data/knn_store")
    e.add_argument("--eval-tokens", type=int, default=4000)
    e.add_argument("--min-pos", type=int, default=64)
    e.add_argument("--k", type=int, default=32)
    e.add_argument("--knn-temps", default="500,1000,2000,4000,8000",
                   help="comma list of softmax temps over -L2^2 to sweep (≈ the nn L2^2 distance scale)")
    e.add_argument("--lambdas", default="0.05,0.1,0.2,0.3")
    e.add_argument("--max-keys", type=int, default=0, help="cap keys (legacy flat stores only)")
    e.add_argument("--nprobe", type=int, default=16, help="IVFPQ cells to probe at search (recall vs speed)")
    e.add_argument("--gpu", default=None)

    r = sub.add_parser("recall", help="model-only vs kNN next-token at a prompt (fact-recall demo)")
    r.add_argument("--ckpt", default="checkpoints/rion-500m-rag/best.pt")
    r.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    r.add_argument("--store", default="data/knn_vault_full")
    r.add_argument("--prompt", required=True)
    r.add_argument("--k", type=int, default=32)
    r.add_argument("--knn-temp", type=float, default=500.0)
    r.add_argument("--knn-lambda", type=float, default=0.3)
    r.add_argument("--nprobe", type=int, default=16)
    r.add_argument("--gpu", default=None)

    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if args.cmd == "build":
        build(args)
    elif args.cmd == "eval":
        eval_(args)
    else:
        recall(args)


if __name__ == "__main__":
    main()
