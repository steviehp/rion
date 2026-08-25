"""
cycle80_uncertainty.py -- can a cheap signal tell WHEN the 500M knows the answer parametrically?
Spec: docs/plans/cycle80_retrieval_gate_spec.md   (measurement first; the gate ships only on GO)

Oracle (verified from saved rows 2026-07-02): per-question max(A,B) beats always-retrieve B by
+11.8 pts on hard, +2.8 on facts. This cycle measures whether any FREE signal approaches it:

  s1  mean logprob of the generated answer tokens      (free -- comes with the decode)
  s2  entropy of the FIRST generated-token distribution (free)
  s3  retriever top-1 cosine on the raw question        (free -- CRO computes it anyway)
  s4  self-consistency: mean pairwise content-token Jaccard of k samples at temp 0.8
      (~kx decode cost -- measured for science, pre-flagged as over the 25 tok/s budget)

Per question we run arm A (no retrieval) AND arm B (1-call RAG) in cycle77's exact format, log
signals + correctness, then report: AUC(signal -> A-correct), per-signal threshold sweeps of the
gate "answer parametrically iff signal says the model knows, else retrieve", and oracle.

GO/NO-GO: any free signal AUC >= 0.75 on hard -> build the gate into the Mouth/CEO dispatch.
Else plan B = linear probe on hidden state (entity-level splits). Else publish the negative.

Usage:
  python cycles/cycle80_uncertainty.py --selftest                 # CPU math checks
  python cycles/cycle80_uncertainty.py --ckpt checkpoints/rion-500m-rag-mt2/best.pt --qset both
"""
import os
import re
import sys
import json
import time
import argparse

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)

STOPWORDS = {"the", "a", "an", "is", "was", "in", "of", "for", "and", "by", "it", "to", "at"}


# ---------------------------------------------------------------------------
# Pure math (CPU-testable)
# ---------------------------------------------------------------------------
def auc(scores, labels):
    """Rank AUC of score -> label (1=positive). Ties get half credit. None if degenerate."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n_) + 0.5 * (p == n_) for p in pos for n_ in neg)
    return wins / (len(pos) * len(neg))


def content_tokens(text):
    return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower())
            if w not in STOPWORDS and len(w) > 2}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def consistency(answers):
    toks = [content_tokens(a) for a in answers]
    pairs = [(i, j) for i in range(len(toks)) for j in range(i + 1, len(toks))]
    return sum(jaccard(toks[i], toks[j]) for i, j in pairs) / max(len(pairs), 1)


def gate_sweep(rows, signal_key):
    """Gate: answer parametrically (arm A) iff signal >= t, else retrieve (arm B).
    Sweeps t over observed values; returns (best_t, best_acc, acc_at_B, oracle)."""
    n = len(rows)
    b_acc = sum(r["B_hit"] for r in rows) / n
    oracle = sum(1 for r in rows if r["A_hit"] or r["B_hit"]) / n
    vals = sorted({r[signal_key] for r in rows if r[signal_key] is not None})
    best_t, best_acc = None, b_acc          # t=None == always retrieve (the status quo)
    for t in vals:
        acc = sum((r["A_hit"] if (r[signal_key] is not None and r[signal_key] >= t) else r["B_hit"])
                  for r in rows) / n
        if acc > best_acc:
            best_t, best_acc = t, acc
    return best_t, best_acc, b_acc, oracle


def selftest():
    assert auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert abs(auc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) - 0.5) < 1e-9
    assert consistency(["Apple was founded by Jobs"] * 3) == 1.0
    assert consistency(["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]) == 0.0
    rows = [  # perfect signal: high s -> A right; low s -> A wrong, B right
        dict(A_hit=True,  B_hit=False, s=0.9),
        dict(A_hit=True,  B_hit=True,  s=0.8),
        dict(A_hit=False, B_hit=True,  s=0.1),
        dict(A_hit=False, B_hit=True,  s=0.2),
    ]
    t, acc, b, orc = gate_sweep(rows, "s")
    assert acc == 1.0 and b == 0.75 and orc == 1.0 and t == 0.8, (t, acc, b, orc)
    print("selftest: auc / consistency / gate_sweep pass")


# ---------------------------------------------------------------------------
# GPU measurement
# ---------------------------------------------------------------------------
def gen_with_logprobs(model, sp, prompt, device, max_new=120, temp=0.1, stop=()):
    """Low-temp decode that also returns (mean chosen-token logprob, first-step entropy)."""
    import torch
    import torch.nn.functional as F
    EOS = 2
    ids = sp.Encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _, past = model(x, return_cache=True)
    pos, out, lps, first_entropy = x.shape[1], [], [], None
    for step in range(max_new):
        lg = logits[:, -1, :].float()
        logp = F.log_softmax(lg / max(temp, 1e-6) if temp > 0 else lg, dim=-1)
        if first_entropy is None:
            p = F.softmax(lg, dim=-1)          # entropy of the RAW distribution (temp-free)
            first_entropy = float(-(p * (p.clamp_min(1e-12)).log()).sum())
        tok = int(lg.argmax()) if temp <= 0 else int(torch.multinomial(logp.exp(), 1))
        if tok == EOS:
            break
        raw_lp = F.log_softmax(lg, dim=-1)[0, tok]   # score the CHOICE under the raw distribution
        lps.append(float(raw_lp))
        out.append(tok)
        text = sp.Decode(out)
        if any(s in text for s in stop):
            cut = min(text.find(s) for s in stop if s in text)
            # trim trailing tokens conservatively: recompute logprob mean over kept text length share
            text = text[:cut]
            break
        logits, _, past = model(torch.tensor([[tok]], device=device),
                                past_key_values=past, start_pos=pos, return_cache=True)
        pos += 1
    text = sp.Decode(out)
    for s in stop:
        if s in text:
            text = text[:text.find(s)]
    mean_lp = sum(lps) / len(lps) if lps else -1e9
    return text.strip(), mean_lp, first_entropy


def run_measure(args):
    import torch
    import sentencepiece as spm
    import cycle77_tst_ablation as c77
    import cycle76_think_search_think as tst
    from src.rion_transformer import RionTransformer, RionConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = spm.SentencePieceProcessor(); sp.Load(args.tokenizer)
    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    model = RionTransformer(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval().to(device)
    retriever = tst.VaultRetriever(args.index, device)

    qbank = []
    if args.qset in ("facts", "both"):
        qbank += c77.build_qbank(args.companies, args.n_companies)
    if args.qset in ("hard", "both"):
        qbank += c77.build_hard_qbank(args.companies, args.n_companies, seed=0)
    print(f"Question bank: {len(qbank)} ({args.qset}) | ckpt: {args.ckpt}\n")

    rows = []
    for i, item in enumerate(qbank, 1):
        q = item["q"]
        # --- arm A with signals (one decode; s1/s2 are free) ---
        t0 = time.time()
        a_prompt = tst.build_answer_prompt(q, "", "")
        a_ans, s1, s2 = gen_with_logprobs(model, sp, a_prompt, device,
                                          max_new=args.max_new, temp=0.1, stop=c77.STOP)
        a_dt = time.time() - t0
        # --- s3: retriever top-1 cosine (free at serve time) ---
        hits = retriever.search(q, k=1)
        s3 = float(hits[0][2]) if hits else 0.0
        # --- s4: self-consistency (k extra decodes; measure-only) ---
        s4 = None
        if args.consistency_k > 1:
            samples = [a_ans]
            for _ in range(args.consistency_k - 1):
                sa, _, _ = gen_with_logprobs(model, sp, a_prompt, device,
                                             max_new=args.max_new, temp=0.8, stop=c77.STOP)
                samples.append(sa)
            s4 = consistency(samples)
        # --- arm B via cycle77's exact plumbing ---
        b = c77.run_arm("B", item, model, sp, cfg, device, retriever, args)
        rows.append(dict(q=q, gold=item["gold"], kind=item.get("kind"),
                         A_hit=c77.scored(a_ans, item["gold"]), B_hit=b["hit"],
                         A_answer=a_ans, B_answer=b["answer"],
                         s1=s1, s2=s2, s3=s3, s4=s4, a_sec=a_dt, b_sec=b["dt"]))
        r = rows[-1]
        print(f"[{i:>2}/{len(qbank)}] {q:<44} A:{'Y' if r['A_hit'] else '.'} B:{'Y' if r['B_hit'] else '.'} "
              f"s1={s1:6.2f} s2={s2:5.2f} s3={s3:.2f}" + (f" s4={s4:.2f}" if s4 is not None else ""))

    # --- report ---
    labels = [r["A_hit"] for r in rows]
    print(f"\n== AUC(signal -> parametric correctness), n={len(rows)} ==")
    aucs = {}
    for key, name, flip in (("s1", "mean logprob", False), ("s2", "first entropy", True),
                            ("s3", "vault top-1 cos", True), ("s4", f"consistency@{args.consistency_k}", False)):
        vals = [r[key] for r in rows]
        if any(v is None for v in vals):
            continue
        a = auc([-v for v in vals] if flip else vals, labels)   # flip: LOW entropy/cos = knows
        aucs[key] = a
        print(f"  {key} {name:<18} AUC={a:.3f}" + ("  (flipped: low=knows)" if flip else ""))

    print("\n== retrieve-or-not gate sweeps (answer parametrically iff signal >= t) ==")
    gates = {}
    for key, flip in (("s1", False), ("s2", True), ("s3", True), ("s4", False)):
        if any(r[key] is None for r in rows):
            continue
        rws = [dict(r, **{key: (-r[key] if flip else r[key])}) for r in rows]
        t, acc, b_acc, orc = gate_sweep(rws, key)
        gates[key] = dict(t=(-t if (flip and t is not None) else t), acc=acc)
        t_disp = "never (keep B)" if t is None else f"{gates[key]['t']:.3f}"
        print(f"  {key}: best gated acc {acc:.1%}  (B always-retrieve {b_acc:.1%}, oracle {orc:.1%}, t={t_disp})")

    a_sec = sum(r["a_sec"] for r in rows) / len(rows)
    b_sec = sum(r["b_sec"] for r in rows) / len(rows)
    print(f"\nlatency: A {a_sec:.2f}s/turn, B {b_sec:.2f}s/turn (gate cost ~= A's prefill when it fires)")

    go = any(v is not None and v >= 0.75 for v in aucs.values())
    print(f"\nGO/NO-GO (any free-signal AUC >= 0.75): {'GO -> build the Mouth gate' if go else 'NO-GO -> plan B (hidden-state probe, entity-split)'}")

    ckname = os.path.basename(os.path.dirname(args.ckpt)) or "ckpt"
    out = args.out or f"results/cycle80_uncertainty_{args.qset}_{ckname}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"n": len(rows), "aucs": aucs, "gates": gates, "go": go, "rows": rows},
              open(out, "w", encoding="utf-8"), indent=2)
    print(f"Saved -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Cycle 80: uncertainty signals for the retrieve-or-not gate")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--model", default="500m", choices=["125m", "350m", "500m", "1b"])
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=12)
    ap.add_argument("--qset", default="both", choices=["facts", "hard", "both"])
    ap.add_argument("--consistency-k", type=int, default=3, help="0/1 disables s4")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        run_measure(args)


if __name__ == "__main__":
    main()
