"""Cycle 108, gems #19 (Cartridges) and #32 (AtlasKV / KBLaM: knowledge triples inside attention),
on the 500M (rion-500m-rag-mt2, frozen), against what Rion does now.

Questions: three fields the fact store holds for every company (founded, founders, headquarters).
Training uses two phrasings per field; scoring uses a THIRD phrasing never trained on:
  founded       train "When was X founded?" / "What year was X founded?"     score "In what year did X start?"
  founders      train "Who founded X?" / "Who are the founders of X?"        score "Who started X?"
  headquarters  train "Where is X headquartered?" / "Where are X's headquarters?"  score "In which city is X based?"
Set A = 10 companies (the cartridge's corpus), set B = 10 others. Grading: the year / first founder's
surname / HQ city appears in the answer.

Arms
  closed book    the 500M with no notes (floor)
  note in ctx    the company's note in the prompt: today's search-the-notes path with a perfect retrieval
                 (the real one finds the right note 99.4% of the time, Cycle 104)
  fact store     src/fact_lookup.py, deterministic (what answers these in the app today; None = declined)
  cartridge      #19: a trainable 256-position KV prefix, initialised from set A's notes (~10x longer than
                 the prefix), trained on set A's QA; prompt carries no notes. Scored on set A.
  kb-in-attn     #32: every company's 3 triples (285 KB tokens) encoded by MiniLM and mapped into each
                 layer's keys/values by trained linear adapters (KBLaM-style, injected as an attention
                 prefix). Adapters trained on the 75 companies NOT in A or B, so A and B test whether it
                 handles facts it never trained on -- its whole promise ("add facts without retraining").

  nice python cycles/cycle108_kv_knowledge.py        (CPU, ~1-2 h; writes data/cycle108/kv_knowledge.json)
"""
import argparse
import json
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import sentencepiece as spm  # noqa: E402

from src.fact_lookup import FactStore  # noqa: E402
from src.rag_prompt import STOP_STRINGS, build_prompt  # noqa: E402
from src.rion_text import sanitize  # noqa: E402
from src.rion_transformer import RionConfig, load_for_inference  # noqa: E402

EOS = 2
FIELDS = ("founded", "founders", "headquarters")
TRAIN_Q = {"founded": ["When was {X} founded?", "What year was {X} founded?"],
           "founders": ["Who founded {X}?", "Who are the founders of {X}?"],
           "headquarters": ["Where is {X} headquartered?", "Where are {X}'s headquarters?"]}
EVAL_Q = {"founded": "In what year did {X} start?", "founders": "Who started {X}?",
          "headquarters": "In which city is {X} based?"}
ANSWER = {"founded": "{X} was founded in {v}.", "founders": "{X} was founded by {v}.",
          "headquarters": "{X} is headquartered in {v}."}
SET_A = ["ford-motor-company", "nvidia", "ferrari", "spotify", "anthropic", "toyota", "starbucks", "boeing",
         "netflix", "hyundai"]


def key_of(field, v):
    v = str(v)
    if field == "founded":
        m = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", v)
        return m.group(1) if m else None
    if field == "founders":
        first = re.split(r",| and |&|;", v)[0].strip()
        words = [w for w in re.findall(r"[A-Za-zÀ-ÿ'-]+", first) if w.lower() not in ("others", "the", "and")]
        return words[-1].lower() if words else None
    city = v.split(",")[0].split("&")[0].strip()
    return city.lower() or None


def graded(store, ent, field, ans):
    k = key_of(field, store.facts[ent][field])
    return bool(k) and k.lower() in (ans or "").lower()


class Rion:
    def __init__(self, ckpt):
        self.sp = spm.SentencePieceProcessor(); self.sp.Load(os.path.join(ROOT, "data/tokenizer_v2/tokenizer.model"))
        self.cfg = RionConfig.rion_500m(vocab_size=self.sp.GetPieceSize())
        self.m = load_for_inference(self.cfg, os.path.join(ROOT, ckpt), torch.float32, torch.device("cpu"))
        self.m.eval()
        for p in self.m.parameters():
            p.requires_grad_(False)

    def enc(self, s):
        return self.sp.Encode(s)

    @torch.no_grad()
    def generate(self, prompt, past=None, start=0, max_new=28):
        ids = torch.tensor([self.enc(prompt)])
        lg, _, past = self.m(ids, past_key_values=past, start_pos=start, return_cache=True)
        pos, out = start + ids.shape[1], []
        for _ in range(max_new):
            t = int(lg[0, -1].argmax())
            if t == EOS:
                break
            out.append(t)
            text = self.sp.Decode(out)
            if any(s in text for s in STOP_STRINGS):
                break
            lg, _, past = self.m(torch.tensor([[t]]), past_key_values=past, start_pos=pos, return_cache=True)
            pos += 1
        text = self.sp.Decode(out)
        for s in STOP_STRINGS:
            text = text.split(s)[0]
        return text.strip()

    def answer_loss(self, question, answer, past, start):
        """Mean NLL of the answer tokens given (past) + prompt(question)."""
        p = self.enc(build_prompt(question))
        a = self.enc(answer) + [EOS]
        ids = torch.tensor([p + a])
        lg, _, _ = self.m(ids[:, :-1], past_key_values=past, start_pos=start, return_cache=True)
        tgt = ids[0, 1:]
        return F.cross_entropy(lg[0, len(p) - 1:], tgt[len(p) - 1:])


def note_text(store, ent):
    name = store.display.get(ent, ent)
    d = os.path.join(ROOT, "rion_memory/03-Knowledge/companies")
    for cand in (name.replace(" ", "-"), name.replace(" ", "-").replace("'", "-"), ent):
        f = os.path.join(d, cand + ".md")
        if os.path.exists(f):
            t = open(f, encoding="utf-8").read()
            t = re.sub(r"^---.*?---\s*", "", t, flags=re.S)
            return sanitize(t)
    return sanitize("\n".join(f"- {k}: {v}" for k, v in store.facts[ent].items()))


def score(store, ents, fn):
    rows = []
    for e in ents:
        X = store.display.get(e, e)
        for f in FIELDS:
            q = EVAL_Q[f].format(X=X)
            a = fn(e, q)
            rows.append({"ent": e, "field": f, "q": q, "a": a, "ok": graded(store, e, f, a) if a is not None else False,
                         "declined": a is None})
    return rows


def summary(rows):
    return {"right": sum(r["ok"] for r in rows), "n": len(rows), "declined": sum(r["declined"] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--cart-len", type=int, default=256)
    ap.add_argument("--cart-steps", type=int, default=300)
    ap.add_argument("--kb-steps", type=int, default=600)
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--out", default="data/cycle108/kv_knowledge.json")
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    random.seed(0); torch.manual_seed(0)
    t0 = time.time()
    store = FactStore()
    ok = [e for e in sorted(store.facts) if all(key_of(f, store.facts[e].get(f, "")) for f in FIELDS)]
    A = [e for e in SET_A if e in ok]
    rest = [e for e in ok if e not in A]
    random.Random(1).shuffle(rest)
    B, TRAIN = rest[:10], rest[10:]
    if a.quick:
        A, B, TRAIN = A[:2], B[:2], TRAIN[:6]
        a.cart_steps, a.kb_steps = 4, 4
    print(f"A={len(A)} B={len(B)} kb-train={len(TRAIN)} companies", flush=True)
    rion = Rion(a.ckpt)
    L, H, hd = rion.cfg.n_layers, rion.cfg.n_heads, rion.cfg.d_model // rion.cfg.n_heads
    res = {"sets": {"A": A, "B": B}, "arms": {}}

    def log(name, rows):
        res["arms"][name] = {"summary": summary(rows), "rows": rows}
        print(f"  {name:28s} {summary(rows)}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- what we have now
    for tag, ents in (("A", A), ("B", B)):
        log(f"closed book / {tag}", score(store, ents, lambda e, q: rion.generate(build_prompt(q))))
        log(f"note in ctx / {tag}", score(store, ents,
                                          lambda e, q: rion.generate(build_prompt(q, context=note_text(store, e)))))
        log(f"fact store / {tag}", score(store, ents, lambda e, q: (store.answer(q) or {}).get("answer")))

    # ---- #19 cartridge on set A
    corpus = "\n\n".join(note_text(store, e) for e in A)
    cids = rion.enc(corpus)
    print(f"cartridge corpus {len(cids)} tokens -> {a.cart_len} positions", flush=True)
    with torch.no_grad():
        _, _, past0 = rion.m(torch.tensor([cids[:a.cart_len]]), return_cache=True)
    cart = nn.ParameterList([nn.Parameter(t.clone()) for kv in past0 for t in kv])
    opt = torch.optim.Adam(cart, lr=3e-3)
    train_a = [(q.format(X=store.display.get(e, e)), ANSWER[f].format(X=store.display.get(e, e), v=store.facts[e][f]))
               for e in A for f in FIELDS for q in TRAIN_Q[f]]
    t1 = time.time()
    for step in range(a.cart_steps):
        q, ans = random.choice(train_a)
        loss = rion.answer_loss(q, ans, [(cart[2 * i], cart[2 * i + 1]) for i in range(L)], a.cart_len)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"    cart step {step} loss {loss.item():.3f}", flush=True)
    cart_train_s = time.time() - t1
    past_c = [(cart[2 * i].detach(), cart[2 * i + 1].detach()) for i in range(L)]
    log("cartridge / A", score(store, A, lambda e, q: rion.generate(
        build_prompt(q), past=[(k.clone(), v.clone()) for k, v in past_c], start=a.cart_len)))
    res["cartridge"] = {"corpus_tokens": len(cids), "positions": a.cart_len, "train_s": round(cart_train_s),
                        "params_m": round(sum(p.numel() for p in cart) / 1e6, 2), "steps": a.cart_steps}
    del cart, opt, past0, past_c

    # ---- #32 knowledge triples in attention (KBLaM-style)
    from src.encoders import load_encoder
    enc = load_encoder()
    kb = [(e, f) for e in ok for f in FIELDS]
    with torch.no_grad():
        kemb = torch.tensor(enc.encode([f"{store.display.get(e, e)} {f}" for e, f in kb]))
        vemb = torch.tensor(enc.encode([f"{store.display.get(e, e)} {f}: {store.facts[e][f]}" for e, f in kb]))
    dE = kemb.shape[1]
    ad_k = nn.ModuleList(nn.Linear(dE, H * hd) for _ in range(L))
    ad_v = nn.ModuleList(nn.Linear(dE, H * hd) for _ in range(L))
    for m in list(ad_k) + list(ad_v):
        nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)

    def kb_past():
        n = len(kb)
        return [(ad_k[i](kemb).view(n, H, hd).transpose(0, 1)[None],
                 ad_v[i](vemb).view(n, H, hd).transpose(0, 1)[None]) for i in range(L)]

    opt = torch.optim.Adam(list(ad_k.parameters()) + list(ad_v.parameters()), lr=1e-3)
    train_kb = [(q.format(X=store.display.get(e, e)), ANSWER[f].format(X=store.display.get(e, e), v=store.facts[e][f]))
                for e in TRAIN for f in FIELDS for q in TRAIN_Q[f]]
    t1 = time.time()
    for step in range(a.kb_steps):
        q, ans = random.choice(train_kb)
        loss = rion.answer_loss(q, ans, kb_past(), len(kb))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"    kb step {step} loss {loss.item():.3f}", flush=True)
    kb_train_s = time.time() - t1
    with torch.no_grad():
        pk = kb_past()

        def kb_answer(e, q):
            return rion.generate(build_prompt(q), past=[(k.clone(), v.clone()) for k, v in pk], start=len(kb))
        for tag, ents in (("A", A), ("B", B)):
            log(f"kb-in-attn / {tag} (unseen)", score(store, ents, kb_answer))
        log("kb-in-attn / trained-on", score(store, TRAIN[:10], kb_answer))   # memorised vs generalised
    res["kb"] = {"kb_tokens": len(kb), "train_s": round(kb_train_s), "steps": a.kb_steps,
                 "params_m": round(sum(p.numel() for p in list(ad_k.parameters()) + list(ad_v.parameters())) / 1e6, 2)}

    out = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print("\n" + "\n".join(f"{k:34s} {v['summary']['right']}/{v['summary']['n']} right"
                           f"{' (' + str(v['summary']['declined']) + ' declined)' if v['summary']['declined'] else ''}"
                           for k, v in res["arms"].items()))
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
