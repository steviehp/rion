"""
gen_external_traces.py -- import external SFT sets into rion's own prompt format.

Two sources, each chosen against a MEASURED weakness rather than vibes:

  No_Robots  (HuggingFaceH4/no_robots, ~621 tok/row)
      Human-authored instructions with no AI boilerplate. Targets the thin
      conversational register: asked "Hello, how are you?", mt2 answers
      "I'm Rion." and the 4B "I'm doing well, thank you. How can I help you?"

  HotpotQA   (hotpotqa/hotpot_qa, config `distractor`)
      Multi-hop QA whose paragraphs come pre-mixed with distractors. Targets the
      `distraction` bucket in cycle79 and the comparison failures ("Which company
      was founded first, Ferrari or Ford?" -> wrong on BOTH mt2 and the 4B).
      HotpotQA labels these `type: comparison`, so they can be oversampled.

NOT imported, and why:
  OpenThoughts-114k  ~7,345 tok/row -- 7x rion's entire 1024 context.
  Bespoke-Stratos-17k ~1,910 tok/row -- ~2x over. Truncation would train the
      model to open a reasoning block and never close it. Use rion's own
      cycles/gen_tst_traces.py short-form <think> traces instead.
  Hermes function calling -- JSON schema; rion uses <tool name="x">arg</tool>
      with a runtime that overrides <result>. cycles/gen_tool_traces.py already
      emits the native format.

REFUSAL SAFETY (important): rion's SYSTEM_PROMPT trains "if the answer is not in
the provided notes, say you do not know", and PROJECT_STATUS records out-of-vault
refusal as working-as-designed. Importing ungrounded world-knowledge answers
would erode exactly that. So No_Robots categories that require world facts with
no supplied context ("Open QA") are DROPPED by default -- see DROP_CATEGORIES.
Everything kept is either self-contained (rewrite/summarize/classify/extract,
where the answer derives from the prompt) or already grounded ("Closed QA").

Fetches over the HF datasets-server REST API using only the stdlib, so no
`datasets`/`pyarrow` dependency. Raw rows are cached under --cache so re-runs
and format tweaks cost nothing.

Usage:
  python cycles/gen_external_traces.py --dry-run                 # fetch + report, no write
  python cycles/gen_external_traces.py --out data/rag_sft_v2_ext \
      --merge data/rag_sft_v2_mt16_think3
"""
import os
import sys
import json
import time
import random
import argparse
import urllib.parse
import urllib.request

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rag_prompt import build_prompt, SYSTEM_PROMPT
from src.rion_text import sanitize

EOS_ID = 2
API = "https://datasets-server.huggingface.co/rows"
PAGE = 100  # datasets-server hard cap per request

# No_Robots categories requiring world knowledge with no supplied context.
# Keeping these would teach ungrounded answering and erode the refusal behaviour.
DROP_CATEGORIES = {"Open QA", "Coding"}


def _get(url, retries, throttle):
    """One GET with 429-aware backoff. Returns payload dict, or None if exhausted.

    The datasets-server rate-limits aggressively; a naive 1/2/4s backoff burns
    its retries inside a single cooldown window. Honour Retry-After when the
    server sends it and fall back to a long exponential otherwise.
    """
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                payload = json.load(r)
            time.sleep(throttle)          # be a good citizen between pages
            return payload
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("Retry-After") or 0) or min(60, 5 * 2 ** attempt)
                print(f"\n  [429] rate limited, waiting {wait}s "
                      f"(attempt {attempt+1}/{retries})", flush=True)
                time.sleep(wait)
                continue
            if e.code in (502, 503, 504):
                time.sleep(min(30, 3 * 2 ** attempt))
                continue
            print(f"\n  ! HTTP {e.code}: {e.reason}")
            return None
        except Exception as e:
            if attempt == retries - 1:
                print(f"\n  ! {type(e).__name__}: {e}")
                return None
            time.sleep(min(30, 3 * 2 ** attempt))
    return None


def fetch_rows(dataset, config, split, n, cache_dir, retries=8, throttle=0.4):
    """Get up to `n` rows, preferring the `datasets` library.

    load_dataset pulls the Hub's parquet conversion in bulk -- no per-page rate
    limiting, and far faster than the REST API (which 429s after ~60 pages).
    Falls back to the paged REST path when `datasets` isn't installed.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print(f"  (datasets not installed -- falling back to REST for {dataset})")
        return _fetch_rows_rest(dataset, config, split, n, cache_dir, retries, throttle)

    print(f"  loading {dataset} [{config}] via datasets ...", flush=True)
    ds = load_dataset(dataset, config, split=split, streaming=True)
    rows = []
    for row in ds:
        rows.append(row)
        if len(rows) >= n:
            break
        if len(rows) % 2000 == 0:
            print(f"\r    {len(rows)}/{n}", end="", flush=True)
    print(f"\r    {len(rows)} rows")
    return rows


def _fetch_rows_rest(dataset, config, split, n, cache_dir, retries=8, throttle=0.4):
    """Page the datasets-server /rows API (fallback).

    The cache records how many rows were REQUESTED, so a run cut short by rate
    limiting is never silently reused as if it were complete.
    """
    key = f"{dataset}__{config}__{split}".replace("/", "_")
    cache = os.path.join(cache_dir, key + ".json")
    rows = []
    if os.path.exists(cache):
        blob = json.load(open(cache, encoding="utf-8"))
        rows = blob.get("rows", [])
        if len(rows) >= n or blob.get("exhausted"):
            print(f"  [cache] {dataset} {split}: {len(rows)} rows")
            return rows[:n] if len(rows) >= n else rows
        print(f"  [cache] {dataset} {split}: resuming from {len(rows)} rows")

    os.makedirs(cache_dir, exist_ok=True)
    offset, exhausted = len(rows), False
    while len(rows) < n:
        q = urllib.parse.urlencode({
            "dataset": dataset, "config": config, "split": split,
            "offset": offset, "length": min(PAGE, n - len(rows)),
        })
        payload = _get(f"{API}?{q}", retries, throttle)
        if payload is None:
            break                                  # hard failure -- keep what we have
        batch = [x["row"] for x in payload.get("rows", [])]
        if not batch:
            exhausted = True                       # genuinely ran out of data
            break
        rows.extend(batch)
        offset += len(batch)
        print(f"\r  fetching {dataset} {split}: {len(rows)}/{n}", end="", flush=True)
        if len(rows) % 1000 < PAGE:                # checkpoint so a crash resumes
            json.dump({"rows": rows, "exhausted": False},
                      open(cache, "w", encoding="utf-8"))
    print()
    json.dump({"rows": rows, "exhausted": exhausted},
              open(cache, "w", encoding="utf-8"))
    return rows


def norobots_records(rows, keep_categories=None):
    """(question, context=None, answer) from the first user/assistant exchange."""
    out, dropped = [], 0
    for r in rows:
        cat = r.get("category", "")
        if cat in DROP_CATEGORIES or (keep_categories and cat not in keep_categories):
            dropped += 1
            continue
        msgs = r.get("messages")
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except Exception:
                continue
        if not isinstance(msgs, list):
            continue
        user = next((m["content"] for m in msgs if m.get("role") == "user"), None)
        asst = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
        if not user or not asst:
            continue
        out.append({"q": sanitize(user.strip()), "ctx": None,
                    "a": sanitize(asst.strip()), "src": "no_robots", "kind": cat})
    return out, dropped


def hotpot_records(rows, n_distract=1, rng=None):
    """Build a rion-shaped context from the gold paragraphs plus a distractor.

    Mirrors serving: run_rag's fit_context joins top-k chunks with '\\n\\n', so
    the imported context uses the same separator and a comparable chunk count.
    """
    rng = rng or random.Random(0)
    out = []
    for r in rows:
        ctx, sup = r.get("context"), r.get("supporting_facts")
        if isinstance(ctx, str):
            ctx = json.loads(ctx)
        if isinstance(sup, str):
            sup = json.loads(sup)
        if not ctx or not sup:
            continue
        titles, sents = ctx.get("title", []), ctx.get("sentences", [])
        gold = set(sup.get("title", []))
        paras = {t: "".join(s) for t, s in zip(titles, sents)}
        chunks = [f"{t}. {paras[t]}" for t in titles if t in gold and t in paras]
        if not chunks:
            continue
        pool = [t for t in titles if t not in gold and t in paras]
        rng.shuffle(pool)
        chunks += [f"{t}. {paras[t]}" for t in pool[:n_distract]]
        rng.shuffle(chunks)   # gold must not always land first
        out.append({
            "q": sanitize(r["question"].strip()),
            "ctx": sanitize("\n\n".join(chunks)),
            "a": sanitize(str(r["answer"]).strip()),
            "src": "hotpotqa", "kind": r.get("type", "?"),
        })
    return out


def pack(examples):
    """Compact tensor format -- identical to cycles/prepare_rag_data.py:pack."""
    offsets, label_starts, flat = [0], [], []
    for ids, ls in examples:
        flat.extend(ids)
        offsets.append(len(flat))
        label_starts.append(ls)
    return {
        "tokens": torch.tensor(flat, dtype=torch.int32),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "label_start": torch.tensor(label_starts, dtype=torch.int64),
    }


def concat_packed(p1, p2):
    off2 = p2["offsets"][1:] + int(p1["tokens"].numel())
    return {"tokens": torch.cat([p1["tokens"], p2["tokens"]]),
            "offsets": torch.cat([p1["offsets"], off2]),
            "label_start": torch.cat([p1["label_start"], p2["label_start"]])}


def main():
    ap = argparse.ArgumentParser(description="Import external SFT sets into rion format")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--out", default="data/rag_sft_v2_ext")
    ap.add_argument("--merge", default=None,
                    help="existing packed dataset dir to prepend (e.g. data/rag_sft_v2_mt16_think3)")
    ap.add_argument("--cache", default="data/_external_cache")
    ap.add_argument("--n-norobots", type=int, default=9500)
    ap.add_argument("--n-hotpot", type=int, default=8000)
    ap.add_argument("--n-distract", type=int, default=1,
                    help="distractor paragraphs added beside the gold ones")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--val-size", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--throttle", type=float, default=0.4,
                    help="seconds between API pages; raise if you hit HTTP 429")
    ap.add_argument("--allow-partial", action="store_true",
                    help="write even if a source yielded nothing (default: refuse)")
    ap.add_argument("--dry-run", action="store_true",
                    help="fetch, format and report composition without writing")
    args = ap.parse_args()

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)
    rng = random.Random(args.seed)

    print("Fetching...")
    records, shortfall = [], []
    if args.n_norobots:
        rows = fetch_rows("HuggingFaceH4/no_robots", "default", "train",
                          args.n_norobots, args.cache, throttle=args.throttle)
        recs, dropped = norobots_records(rows)
        print(f"  no_robots: {len(recs)} usable from {len(rows)} rows "
              f"({dropped} dropped: {sorted(DROP_CATEGORIES)})")
        if not recs:
            shortfall.append("no_robots produced 0 records")
        records += recs
    if args.n_hotpot:
        rows = fetch_rows("hotpotqa/hotpot_qa", "distractor", "train",
                          args.n_hotpot, args.cache, throttle=args.throttle)
        recs = hotpot_records(rows, args.n_distract, rng)
        n_cmp = sum(1 for r in recs if r["kind"] == "comparison")
        print(f"  hotpotqa:  {len(recs)} usable from {len(rows)} rows "
              f"({n_cmp} comparison, {len(recs)-n_cmp} bridge)")
        if not recs:
            shortfall.append("hotpotqa produced 0 records")
        records += recs

    # A rate-limited run must not quietly ship a one-sided dataset: the whole
    # point of the blend is that each source targets a different weakness.
    if shortfall and not args.allow_partial:
        sys.exit("REFUSING to write a partial dataset:\n  - "
                 + "\n  - ".join(shortfall)
                 + "\nRows already fetched are cached, so re-running resumes "
                   "rather than restarting. Pass --allow-partial to override.")
    if not records:
        sys.exit("no records fetched -- check network / dataset availability")

    # ---- encode into rion's prompt format -----------------------------
    examples, skipped, by_src = [], {"no_robots": 0, "hotpotqa": 0}, {}
    for r in records:
        prompt = build_prompt(r["q"], context=r["ctx"], system=SYSTEM_PROMPT)
        pids = sp.Encode(prompt)
        lids = sp.Encode(r["a"]) + [EOS_ID]
        if len(pids) + len(lids) > args.max_len:
            skipped[r["src"]] += 1
            continue
        examples.append((pids + lids, len(pids)))
        by_src[r["src"]] = by_src.get(r["src"], 0) + 1

    total = len(examples)
    print(f"\nEncoded {total:,} examples "
          f"(dropped over {args.max_len} tok: no_robots {skipped['no_robots']}, "
          f"hotpotqa {skipped['hotpotqa']})")
    for s, c in sorted(by_src.items()):
        print(f"  {s:10} {c:6,}  ({100*c/total:.1f}%)")
    lens = [len(ids) for ids, _ in examples]
    lens.sort()
    print(f"  seq len: mean {sum(lens)//len(lens)}  median {lens[len(lens)//2]}  "
          f"p95 {lens[int(len(lens)*0.95)]}  max {lens[-1]}")

    if args.dry_run:
        print("\n--- sample (no_robots) ---")
        for r in records:
            if r["src"] == "no_robots":
                print(build_prompt(r["q"], context=r["ctx"])[-400:] + r["a"][:200]); break
        print("\n--- sample (hotpotqa) ---")
        for r in records:
            if r["src"] == "hotpotqa":
                print(build_prompt(r["q"], context=r["ctx"])[-600:] + r["a"][:100]); break
        print("\n*** DRY RUN -- nothing written ***")
        return

    rng.shuffle(examples)
    val_size = min(args.val_size, len(examples) // 10)
    val, train = examples[:val_size], examples[val_size:]
    train_packed, val_packed = pack(train), pack(val)
    print(f"\nSplit: {len(train):,} train / {len(val):,} val")

    if args.merge:
        for split in ("train", "val"):
            base = torch.load(os.path.join(args.merge, f"{split}.pt"), weights_only=True)
            new = train_packed if split == "train" else val_packed
            merged = concat_packed(base, new)
            n_base = len(base["label_start"])
            print(f"  merged {split}: {n_base:,} + {len(new['label_start']):,} "
                  f"= {len(merged['label_start']):,}")
            if split == "train":
                train_packed = merged
            else:
                val_packed = merged

    os.makedirs(args.out, exist_ok=True)
    torch.save(train_packed, os.path.join(args.out, "train.pt"))
    torch.save(val_packed, os.path.join(args.out, "val.pt"))
    json.dump({"sources": by_src, "skipped": skipped, "merge": args.merge,
               "n_distract": args.n_distract, "seed": args.seed,
               "dropped_categories": sorted(DROP_CATEGORIES)},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"Saved -> {args.out}/train.pt, val.pt, meta.json")


if __name__ == "__main__":
    main()
