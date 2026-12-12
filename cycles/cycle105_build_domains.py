"""
cycle105_build_domains.py  --  Per-domain token shards for the data-mix sweep (Cycle 105).

Streams a sample of each candidate pretraining source, tokenizes it with the v2 tokenizer
(the one every Rion model uses) and writes one memmap pair per domain:

    data/mix_domains/<domain>/train.bin   uint16 tokens, docs EOS-terminated
    data/mix_domains/<domain>/val.bin     held-out docs (never trained on)
    data/mix_domains/<domain>/meta.json

Nothing is fully downloaded: each source is streamed until the token target is met.
The mix sweep (cycle105_mix_sweep.py) samples training batches from these by weight.

Usage:
  python cycles/cycle105_build_domains.py --domain wiki            # one domain
  python cycles/cycle105_build_domains.py --domain all             # every domain, one after another
"""

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

EOS_ID = 2
OUT = "data/mix_domains"


def squad_docs():
    """SQuAD grouped by passage: the passage, then every question on it with its answer."""
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="train", streaming=True)
    cur, qas, title = None, [], ""
    for ex in ds:
        if ex["context"] != cur:
            if cur is not None:
                yield f"{title}\n\n{cur}\n\n" + "\n".join(qas)
            cur, qas, title = ex["context"], [], ex["title"].replace("_", " ")
        a = ex["answers"]["text"][0] if ex["answers"]["text"] else ""
        qas.append(f"Question: {ex['question']}\nAnswer: {a}")
    if cur is not None:
        yield f"{title}\n\n{cur}\n\n" + "\n".join(qas)


def sciq_docs():
    from datasets import load_dataset
    for ex in load_dataset("allenai/sciq", split="train", streaming=True):
        if ex.get("support"):
            yield f"{ex['support']}\n\nQuestion: {ex['question']}\nAnswer: {ex['correct_answer']}"


def boolq_docs():
    from datasets import load_dataset
    for ex in load_dataset("google/boolq", split="train", streaming=True):
        q = ex["question"].strip().capitalize()
        yield f"{ex['passage']}\n\nQuestion: {q}?\nAnswer: {'Yes' if ex['answer'] else 'No'}"


def _safe(gen_fn):
    """A source that fails mid-stream ends quietly instead of sinking the domain."""
    try:
        yield from gen_fn()
    except Exception as e:
        print(f"[qa] {gen_fn.__name__} stopped: {type(e).__name__}: {e}", flush=True)


def qa_docs():
    """Reading comprehension: a passage, then questions answered from it (Rion's actual job)."""
    gens = [_safe(g) for g in (squad_docs, sciq_docs, boolq_docs)]
    for doc in itertools.chain.from_iterable(itertools.zip_longest(*gens)):
        if doc:
            yield doc


def hf_text(repo, cfg=None, field="text", max_chars=None, keep=None):
    def gen():
        from datasets import load_dataset
        ds = load_dataset(repo, cfg, split="train", streaming=True)
        for ex in ds:
            t = ex.get(field) or ""
            if keep and not keep(ex):
                continue
            if max_chars and len(t) > max_chars:
                continue
            if len(t) >= 200:
                yield t
    return gen


DOMAINS = {
    "fineweb_edu": hf_text("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "dclm": hf_text("mlfoundations/dclm-baseline-1.0-parquet"),
    "wiki": hf_text("wikimedia/wikipedia", "20231101.en"),
    "cosmopedia": hf_text("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),
    "math": hf_text("HuggingFaceTB/finemath", "finemath-4plus"),
    "code": hf_text("codeparrot/codeparrot-clean", field="content", max_chars=20_000,
                    keep=lambda ex: ex.get("line_max", 0) <= 200 and ex.get("alpha_frac", 1) >= 0.25),
    "qa": qa_docs,
    "tinystories": hf_text("roneneldan/TinyStories"),
}


def build(name, target, val_tokens, tok_path):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=tok_path)
    gen = DOMAINS[name]
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "meta.json")):
        print(f"[{name}] already built, skipping", flush=True)
        return
    ftr = open(os.path.join(d, "train.bin.part"), "wb")
    fva = open(os.path.join(d, "val.bin.part"), "wb")
    n_tr = n_va = n_docs = 0
    t0 = time.time()
    last = 0.0
    batch = []

    def flush(batch):
        nonlocal n_tr, n_va, n_docs
        for ids in sp.encode(batch, num_threads=4):
            ids.append(EOS_ID)
            arr = np.asarray(ids, dtype=np.uint16)
            n_docs += 1
            # every 50th doc goes to val until it is full, so val spans the stream
            if n_va < val_tokens and n_docs % 50 == 0:
                arr.tofile(fva); n_va += arr.size
            else:
                arr.tofile(ftr); n_tr += arr.size

    for doc in gen():
        batch.append(doc)
        if len(batch) >= 256:
            flush(batch); batch = []
            if time.time() - last > 60:
                last = time.time()
                print(f"[{name}] {n_tr/1e6:.1f}M train / {n_va/1e6:.2f}M val tokens, "
                      f"{n_docs:,} docs, {time.time()-t0:.0f}s", flush=True)
            if n_tr >= target and n_va >= val_tokens:
                break
    if batch:
        flush(batch)
    ftr.close(); fva.close()
    os.replace(os.path.join(d, "train.bin.part"), os.path.join(d, "train.bin"))
    os.replace(os.path.join(d, "val.bin.part"), os.path.join(d, "val.bin"))
    meta = {"domain": name, "train_tokens": n_tr, "val_tokens": n_va, "docs": n_docs,
            "tokenizer": tok_path, "seconds": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print(f"[{name}] done: {meta}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="all")
    ap.add_argument("--train-tokens", type=int, default=60_000_000)
    ap.add_argument("--val-tokens", type=int, default=600_000)
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    a = ap.parse_args()
    names = list(DOMAINS) if a.domain == "all" else a.domain.split(",")
    bad = 0
    for n in names:
        try:
            build(n, a.train_tokens, a.val_tokens, a.tokenizer)
        except Exception as e:
            bad += 1
            print(f"[{n}] FAILED: {type(e).__name__}: {e}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
