"""
run_rag.py  --  Multi-turn RAG chat CLI for the fine-tuned Rion-125M.

Each turn:
  1. Embeds the user question (sentence-transformers MiniLM) and retrieves the
     top-k chunks from the vault index built by run_vault_indexer.py
  2. Builds the chat-template prompt (src/rag_prompt.py) with the retrieved
     context + conversation history
  3. Generates with KV-cached streaming decoding, stopping at EOS or when the
     model starts a new turn marker

Conversation memory (Cycle 78, src/memory.py): Hot verbatim turns feed the prompt history; on a
topic shift the old topic is DEMOTED to a Warm one-liner (compress-not-clear) instead of wiped;
follow-ups that name no entity retrieve on the current Hot topic ("when was IT founded?" resolves
to the entity, not the bare pronoun); the session archives to rion_sessions/ (Cold) on exit.

Usage:
  python run_vault_indexer.py --vault rion_memory --output data/vault_index.pt
  python run_rag.py                                  # interactive chat
  python run_rag.py --query "What is project X?"     # one-shot
  python run_rag.py --no-retrieval                   # chat without the vault

In-chat commands:  /clear (reset memory)   /k N (set top-k)   /set {json} (live settings)   exit
"""

import os
import sys
import time
import json
import argparse
import re

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for src/
from src.rion_transformer import RionTransformer, RionConfig
from src.rag_prompt import build_prompt, STOP_STRINGS, SYSTEM_PROMPT, THINK_HINT
from src.rion_text import sanitize
from src.sampling import SamplerConfig, sample_next
from src.mouth import Mouth
from src.memory import ConversationMemory, is_followup
from src.fact_lookup import FactStore as _FactStore
from src import date_tool, lookup_gate, self_knowledge, usage_log, web_search

try:
    _FACT_STORE = _FactStore()
except Exception:
    _FACT_STORE = None
# "how old is Ford?": the founding year from the company note, the age from the clock
_FOUNDED = date_tool.founded_from(_FACT_STORE) if _FACT_STORE is not None else None

EOS_ID = 2

# An answer that is (only) a thought -- the think2 failure where the model parrots the template
# instead of answering. Matches the trained thought openers.
THOUGHT_PARROT_RE = __import__("re").compile(
    r"^(the user is asking|this is a follow-up|i should\b)", __import__("re").I)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

NAMED_BONUS = 0.5     # rank boost for chunks whose note name holds every keyword of the question (Cycle 103b)
TITLE_WEIGHT = 1.0    # note-name matches count as much as body keywords (Cycle 103b: note@1 71% -> 98%)
BM25_WEIGHT = 0.3     # hybrid retrieval default (Cycle 103: other-note hits@3 72.8% -> 91.2%, company 98.9 -> 99.4)


class VaultRetriever:
    """Cosine-similarity retrieval over the vault index (torch, CPU/GPU)."""

    # Note types that are speculation, not fact — excluded from retrieval by default so the model
    # never grounds an answer in someone's musings (the "separate facts from thinking" rule).
    DEFAULT_EXCLUDE_TYPES = ("thinking", "scratch")

    def __init__(self, index_path: str, device: torch.device, exclude_types=DEFAULT_EXCLUDE_TYPES):
        from sentence_transformers import SentenceTransformer
        index = torch.load(index_path, map_location="cpu", weights_only=False)
        self.index_path = index_path
        emb = index["embeddings"].float()
        self.metadata = index["metadata"]
        for m in self.metadata:  # indexes built on Windows store '\' paths; basename() on Linux won't split them
            m["file"] = m["file"].replace("\\", "/")
        emb = emb / emb.norm(dim=1, keepdim=True).clamp_min(1e-12)
        self.embeddings = emb.to(device)
        self.device = device
        self.exclude_types = set(t.lower() for t in (exclude_types or ()))
        print(f"Vault index: {emb.shape[0]} chunks (dim={emb.shape[1]})")
        from src.encoders import load_encoder, index_encoder
        self.encoder_name = index_encoder(index)
        self.encoder = load_encoder(self.encoder_name, device)

    def search(self, query: str, k: int = 3, types=None, exclude_types=None):
        """Cosine retrieval, optionally filtered by frontmatter `type`.
        types: allowlist (only these types); exclude_types: denylist (overrides the default).
        Chunks from an older index without a `type` field are always kept (backward compatible)."""
        asked = query
        gl = getattr(self, "glossary", None)
        if gl is not None:                   # gem #30: "What is SFT?" also searches "Supervised Fine-Tuning"
            query = gl.expand(query)
        q = self.encoder.encode([query], convert_to_numpy=True)
        q = torch.from_numpy(q).float().to(self.device)
        q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
        scores = (q @ self.embeddings.T)[0]

        inc = set(t.lower() for t in types) if types else None
        exc = set(t.lower() for t in exclude_types) if exclude_types is not None else self.exclude_types
        if getattr(self, "no_memory", False):
            exc = exc | {"remembered"}
        from src.dreams import asks_many
        if not asks_many(asked):             # gem #20: dream cards answer rankings and rosters, nothing else
            exc = exc | {"dreamed"}
        hidden = ("superseded", "forgotten")             # memory cards you replaced or forgot
        # gem #27: "where did I use to live?" brings replaced cards back, labelled as past (forgotten stay hidden)
        from src.memory_cards import asks_past, past_label
        past = self._has_hidden and asks_past(asked)
        # ...and the active card that replaced it steps aside: a 500M shown both "I live in Austin" and "I live
        # in Denver" picked either one for "where did I use to live?" (live check, v0.21.0)
        replaced = {m.get("key") for m in self.metadata if past and m.get("type") == "remembered"
                    and m.get("status") == "superseded" and m.get("key")}
        if inc is not None or exc or self._has_hidden:
            mask = torch.tensor(
                [((inc is None) or (m.get("type", "") in inc)) and (m.get("type", "") not in exc)
                 and not (m.get("type") == "remembered" and m.get("status") in hidden
                          and not (past and m.get("status") == "superseded"))
                 and not (m.get("type") == "remembered" and m.get("status", "active") == "active"
                          and m.get("key") in replaced)
                 for m in self.metadata],
                dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(~mask, float("-inf"))

        k = min(k, int((scores > float("-inf")).sum().item()))
        if k <= 0:
            return []
        rank = scores
        if getattr(self, "bm25_w", 0) > 0:
            # hybrid (Cycle 103, gem #25 / txtai idea): add a keyword score so exact names and rare words the
            # 384-d encoder blurs still win. Ranking only -- the reported score stays raw cosine.
            kw = self._kw(query).to(scores.device)
            if float(kw.max()) > 0:
                rank = scores + self.bm25_w * kw + NAMED_BONUS * self.named(asked).float().to(scores.device)
        graph = getattr(self, "graph", None)
        rank = graph.boost(rank, **self.ppr_kw) if graph is not None else rank
        top = torch.topk(rank, k)
        # rank by the PPR-boosted score, but report raw cosine so --min-score keeps its meaning
        def shown(m):
            if m.get("type") == "remembered" and m.get("status") == "superseded":
                return past_label(m) + m["text"]
            return m["text"]
        return [(shown(self.metadata[i]), self.metadata[i]["file"], s)
                for i, s in zip(top.indices.tolist(), scores[top.indices].tolist())]

    def _kw(self, query: str) -> torch.Tensor:
        """Keyword strength per chunk, 0..1: BM25 (normalised to this query's best) plus, with title_w, the share
        of the query's words found in the chunk's NOTE NAME (Cycle 103b: "What was Decision 003 about?" --
        the 05-Decisions index lists every decision, so on BM25 alone it beat the Decision-003 note itself)."""
        from src.context_pack import terms
        kw = self._bm25(query)
        if float(kw.max()) > 0:
            kw = kw / kw.max()
        if getattr(self, "title_w", 0) > 0:
            hit, nq = self._title_hits(query)
            if nq:
                kw = (kw + self.title_w * hit / nq) / (1 + self.title_w)
        return kw

    def _title_hits(self, query: str):
        """(per-chunk count of the query's keywords found in the chunk's note name, number of keywords)."""
        from src.context_pack import terms
        q = set(terms(query))
        hit = torch.zeros(self._bm25_n)
        for t in q:
            idx = self._title_post.get(t)
            if idx is not None:
                hit.index_add_(0, idx, torch.ones(len(idx)))
        return hit, len(q)

    def named(self, query: str) -> torch.Tensor:
        """Bool per chunk: its note's name contains EVERY keyword of the question ("What was Decision 003
        about?" -> Decision-003-TinyStories-Dataset). Such a question names the note; embeddings can't see
        that (cosine ~0.0 there), so these chunks are ranked in and pass the cutoff (Cycle 103b)."""
        if getattr(self, "bm25_w", 0) <= 0 or not hasattr(self, "_title_post"):
            return torch.zeros(len(self.metadata), dtype=torch.bool)
        hit, nq = self._title_hits(query)
        return (hit >= nq) & (hit > 0)

    def enable_bm25(self, weight=0.2, k1=1.2, b=0.75, title_w=0.0):
        """Keyword (BM25) index over the chunks, each with its note's name, for hybrid ranking. 0 disables."""
        import math
        from collections import Counter, defaultdict
        from src.context_pack import terms, title_of
        self.bm25_w = weight
        if weight <= 0:
            return self
        docs = [terms(title_of(m["file"], []) + " " + m["text"]) for m in self.metadata]
        n = len(docs)
        avg = sum(map(len, docs)) / max(n, 1)
        post = defaultdict(list)
        for i, d in enumerate(docs):
            for t, tf in Counter(d).items():
                post[t].append((i, tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / (avg or 1)))))
        self._bm25_post = {t: (math.log(1 + (n - len(ps) + 0.5) / (len(ps) + 0.5)),
                               torch.tensor([i for i, _ in ps]), torch.tensor([w for _, w in ps]))
                           for t, ps in post.items()}
        self._bm25_n = n
        self._key2idx = {(m["file"], m["text"]): i for i, m in enumerate(self.metadata)}
        self.title_w = title_w
        tpost = defaultdict(list)
        for i, m in enumerate(self.metadata):
            for t in set(terms(title_of(m["file"], []))):
                tpost[t].append(i)
        self._title_post = {t: torch.tensor(ix) for t, ix in tpost.items()}
        return self

    def keep(self, results, query: str, min_score: float, rel_margin: float = 0.0):
        """The min-score cutoff, except for chunks of a note the question names (`named`): "What was Decision
        003 about?" -> the Decision-003 note has cosine ~0.0, so the plain cutoff always dropped it (Cycle 103b).
        A cosine floor for strong keyword hits was measured too and added nothing on top of this.
        rel_margin > 0 (Cycle 111): also drop chunks more than rel_margin below this question's best cosine. One
        fixed number means different things for different questions; how far a chunk trails the best one doesn't.
        0.10 kept the gold answer as often and cut off-topic chunks from 45% of the kept ones to 18%."""
        if rel_margin > 0 and results:
            min_score = max(min_score, max(r[2] for r in results) - rel_margin)
        if getattr(self, "bm25_w", 0) <= 0 or not results:
            return [r for r in results if r[2] >= min_score]
        named = self.named(query)

        def is_named(r):
            i = self._key2idx.get((r[1], r[0]))
            return i is not None and bool(named[i])
        return [r for r in results if r[2] >= min_score or is_named(r)]

    def _bm25(self, query: str) -> torch.Tensor:
        from src.context_pack import terms
        out = torch.zeros(self._bm25_n)
        for t in set(terms(query)):
            hit = self._bm25_post.get(t)
            if hit is not None:
                idf, idx, w = hit
                out.index_add_(0, idx, idf * w)
        return out

    @property
    def _has_hidden(self):
        return any(m.get("type") == "remembered" for m in self.metadata)

    def sync_cards(self, vault="rion_memory", save=True) -> str:
        """Bring the index in line with rion_memory/Remembered/ (src/memory_cards.py): embed new cards, update
        changed statuses, drop deleted ones, then save the index so a restart keeps them. Returns a summary."""
        from src import memory_cards as mc
        from src import dreams
        add, changes, remove = mc.sync_plan(vault, self.metadata)
        d_add, d_stale = dreams.sync_plan(vault, self.metadata)   # gem #20: cards the idle dream pass wrote
        add, remove = add + d_add, set(remove) | d_stale
        dates = mc.card_dates(vault)                 # keep since/until current: past_label() shows them
        for m in self.metadata:
            if m["file"] in dates:
                m["since"], m["until"], m["key"] = dates[m["file"]]
        if not (add or changes or remove):
            return "memory: up to date"
        for m in self.metadata:
            f = m["file"]
            if f in changes:
                m["status"] = changes[f]
        if remove:
            keep = [i for i, m in enumerate(self.metadata) if m["file"] not in remove]
            self.metadata = [self.metadata[i] for i in keep]
            self.embeddings = self.embeddings[torch.tensor(keep, dtype=torch.long, device=self.device)]
        if add:
            e = self.encoder.encode([a["text"] for a in add], convert_to_numpy=True)
            e = torch.from_numpy(e).float().to(self.device)
            e = e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)
            self.embeddings = torch.cat([self.embeddings, e])
            self.metadata += [{"file": a["file"], "chunk_index": 0, "text": a["text"], "type": a["type"],
                               "status": a.get("status", "active"), "since": a.get("since", ""), "until": a.get("until", ""),
                               "key": a.get("key", "")}
                              for a in add]
        if getattr(self, "graph", None) is not None:
            self.enable_ppr(**self.ppr_kw, vault_root=vault)   # new notes change the link graph
        if getattr(self, "bm25_w", 0) > 0:                     # and new words (keep the note-name weight: it was
            self.enable_bm25(self.bm25_w, title_w=getattr(self, "title_w", 0.0))   # reset to 0 here before v0.23.0)
        if getattr(self, "glossary", None) is not None:
            self.enable_glossary(vault)
        if save:
            tmp = self.index_path + ".tmp"
            torch.save({"embeddings": self.embeddings.cpu(), "metadata": self.metadata,
                        "encoder": self.encoder_name}, tmp)
            os.replace(tmp, self.index_path)
        return (f"memory: +{len(add) - len(d_add)} cards, {len(changes)} changed, -{len(remove - d_stale)}"
                + (f"; dreams: +{len(d_add)} -{len(d_stale)}" if d_add or d_stale else ""))

    def enable_glossary(self, vault_root="rion_memory"):
        """Other names for notes (src/glossary.py, gem #30), used to widen the search query."""
        from src.glossary import Glossary
        self.glossary = Glossary(vault_root)
        return self

    def enable_ppr(self, weight=0.1, seeds=5, damping=0.5, vault_root="rion_memory"):
        """Personalized PageRank over [[wikilinks]] (src/vault_graph.py). weight 0 disables."""
        from src.vault_graph import VaultGraph
        if weight <= 0:
            self.graph = None
            return self
        self.graph = VaultGraph.from_index(self.metadata, vault_root).to(self.device)
        self.ppr_kw = dict(weight=weight, seeds=seeds, damping=damping)
        return self


def fit_context(sp, results, token_budget: int, pack: str = "chunks", question: str = "",
                entities=(), order: str = "best_first", focus: bool = False) -> str:
    """Join retrieved chunks (sanitized), keeping within the token budget.

    pack="chunks": whole chunks in retrieval order (the original). pack="sentences": src/context_pack picks
    the sentences that match the question, drops the chunks' overlap, one "# Title" block per note
    (Cycle 100)."""
    if pack == "sentences":
        from src.context_pack import pack as _pack
        return _pack(question, [(sanitize(t), f, s) for t, f, s in results], token_budget,
                     lambda x: len(sp.Encode(x)), entities=entities, order=order, focus=focus)
    parts, used = [], 0
    for text, _file, _score in results:
        text = sanitize(text)  # vault markdown is full of tokenizer-OOV chars
        n = len(sp.Encode(text))
        if used + n > token_budget:
            if not parts:  # always include at least a truncated first chunk
                ids = sp.Encode(text)[:token_budget]
                parts.append(sp.Decode(ids))
            break
        parts.append(text)
        used += n
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _prefill(model, x, device):
    """Read the whole prompt once (the KV cache every later token reuses), timed for the prompt log."""
    t = time.time()
    logits, _, past = model(x, return_cache=True)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()          # GPU work is async: wait, or the time is only the launch
    return logits, past, (time.time() - t) * 1000


@torch.no_grad()
def generate_stream(model, sp, prompt: str, device, max_new=200,
                    temp=0.3, top_k=40, repetition_penalty=1.15,
                    require_think_close=False, min_p=0.0, dry=0.0, pld=0, stats=None):
    """KV-cached streaming generation with EOS + turn-marker stopping.

    require_think_close: the prompt was prefilled with '<thinking>' -- ban EOS until the model
    has emitted '</thinking>' AND >=4 answer tokens after it (think2 chat bug: the model thought,
    then stopped without answering).
    pld: prompt-lookup decoding draft length (src/prompt_lookup.py); 0 = off. Exact: same output
    distribution as plain decoding. Not used on think-close turns (EOS ban is per-token state).
    stats: optional dict, filled with forward passes / drafted / accepted token counts.

    Returns (text, gen_tokens, decode_seconds).
    """
    ids = sp.Encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    cfg = SamplerConfig(temp=temp, top_k=top_k, repetition_penalty=repetition_penalty,
                        min_p=min_p, dry_multiplier=dry)

    def sample(logits, generated_tokens, ban_eos=False):
        return sample_next(logits, generated_tokens, cfg, ban_ids=(EOS_ID,) if ban_eos else ())

    logits, past, prefill_ms = _prefill(model, x, device)
    pos = x.shape[1]
    out_ids = []
    st = {"closed": not require_think_close, "since_close": 0, "printed": ""}
    nxt = sample(logits, out_ids, ban_eos=not st["closed"])
    use_pld = pld > 0 and not require_think_close
    if use_pld:
        from src.prompt_lookup import find_draft, pld_verify
    counts = {"passes": 1, "drafted": 0, "accepted": 0}

    def emit(tok):
        """Append one token, stream it, update think state. True = stop generating."""
        if tok == EOS_ID:
            return True
        out_ids.append(tok)
        text = sp.Decode(out_ids)

        # stop if the model starts a new turn
        cut = min((text.find(s) for s in STOP_STRINGS if s in text), default=-1)
        if cut != -1:
            text = text[:cut]
            print(text[len(st["printed"]):], end="", flush=True)
            st["printed"] = text
            return True

        # stream only the stable prefix (last token's text may still change)
        stable = text[: max(len(st["printed"]), len(text) - 16)]
        if len(stable) > len(st["printed"]):
            print(stable[len(st["printed"]):], end="", flush=True)
            st["printed"] = stable

        if not st["closed"] and "</thinking>" in text:
            st["closed"] = True
        elif st["closed"] and require_think_close:
            st["since_close"] += 1
        return False

    t0 = time.time()
    while len(out_ids) < max_new:
        if emit(nxt.item()):
            break
        draft = find_draft(ids + out_ids, k=pld)[:max_new - len(out_ids)] if use_pld else []
        counts["passes"] += 1
        if draft:
            accepted, nxt, past, pos = pld_verify(model, nxt, draft, past, pos, out_ids, cfg)
            counts["drafted"] += len(draft)
            counts["accepted"] += len(accepted)
            if any(emit(t) for t in accepted):
                break
            continue
        logits, _, past = model(nxt, past_key_values=past, start_pos=pos,
                                return_cache=True)
        pos += 1
        nxt = sample(logits, out_ids,
                     ban_eos=require_think_close and (not st["closed"] or st["since_close"] < 4))
    printed = st["printed"]
    if stats is not None:
        stats.update(counts, tokens=len(ids), prefill_ms=prefill_ms)

    final = sp.Decode(out_ids)
    cut = min((final.find(s) for s in STOP_STRINGS if s in final), default=-1)
    if cut != -1:
        final = final[:cut]
    print(final[len(printed):], end="", flush=True)
    print()
    return final.strip(), len(out_ids), time.time() - t0


@torch.no_grad()
def generate_stream_tools(model, sp, prompt, device, max_new=200, temp=0.3, top_k=40, repetition_penalty=1.15, calc_query=None,
                          min_p=0.0, dry=0.0, pld=0, stats=None):
    """Tool-aware variant of generate_stream: routes <tool ...> calls through src.tool_dispatch and
    injects <result> back (markup suppressed). Stops at chat turn markers (STOP_STRINGS). Returns
    (text, gen_tokens, decode_seconds) like generate_stream. calc_query (the raw user question) lets
    the calc tool compute from the question itself, bypassing the model's unreliable operand copy."""
    from src.tool_dispatch import run_tool_loop, TurnBudget
    ids = sp.Encode(prompt)
    cfg = SamplerConfig(temp=temp, top_k=top_k, repetition_penalty=repetition_penalty,
                        min_p=min_p, dry_multiplier=dry)

    class _Engine:
        def __init__(self):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, self.past, self.prefill_ms = _prefill(model, x, device)
            self.start_pos = x.shape[1]
            self.eos = EOS_ID
            self.count = 0
            self.generated_tokens = []
            self.queue = []          # PLD: accepted draft tokens already in the cache, not yet handed out
            self.counts = {"passes": 1, "drafted": 0, "accepted": 0}
            self.pending = self._sample(logits)

        def _sample(self, logits):
            return sample_next(logits, self.generated_tokens, cfg)

        def next_token(self):
            if self.queue:
                tid = self.queue.pop(0)
                if tid == self.eos:
                    return tid
                self.count += 1
                return tid
            tid = self.pending.item()
            if tid == self.eos:
                return tid
            self.count += 1
            self.generated_tokens.append(tid)
            self.counts["passes"] += 1
            draft = (find_draft(ids + self.generated_tokens, k=pld)[:max(0, max_new - self.count)]
                     if pld > 0 else [])
            if draft:
                acc, self.pending, self.past, self.start_pos = pld_verify(
                    model, self.pending, draft, self.past, self.start_pos, self.generated_tokens, cfg)
                self.generated_tokens.extend(acc)
                self.queue = list(acc)
                self.counts["drafted"] += len(draft)
                self.counts["accepted"] += len(acc)
                return tid
            logits, _, self.past = model(self.pending, past_key_values=self.past,
                                         start_pos=self.start_pos, return_cache=True)
            self.start_pos += 1
            self.pending = self._sample(logits)
            return tid

        def feed(self, tok_ids):
            if self.queue:
                # drafts accepted past the tool call are in the cache but were never shown: drop
                # them so the injected result follows exactly what the loop consumed
                n = len(self.queue)
                self.start_pos -= n
                from src.prompt_lookup import _truncate
                self.past = _truncate(self.past, self.start_pos)   # no-op on the --fast-decode static cache
                del self.generated_tokens[-n:]
                self.queue = []
            if not tok_ids:
                return
            self.generated_tokens.extend(tok_ids)
            x = torch.tensor([tok_ids], dtype=torch.long, device=device)
            logits, _, self.past = model(x, past_key_values=self.past,
                                         start_pos=self.start_pos, return_cache=True)
            self.start_pos += len(tok_ids)
            self.pending = self._sample(logits)   # resample AFTER the injected result

    if pld > 0:
        from src.prompt_lookup import find_draft, pld_verify
    t0 = time.time()
    eng = _Engine()
    budget = TurnBudget()
    text = run_tool_loop(eng, sp.Encode, sp.Decode, max_new, budget=budget,
                         on_delta=lambda d: print(d, end="", flush=True),
                         stop_strings=STOP_STRINGS, calc_query=calc_query)
    print()
    if stats is not None:
        stats.update(eng.counts, tokens=len(ids), prefill_ms=eng.prefill_ms, tool_calls=budget.calls,
                     tool_ms=budget.tool_s * 1000)
    return text.strip(), eng.count, time.time() - t0


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Rion RAG chat over the vault")
    parser.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    parser.add_argument("--model", default="500m",
                        choices=["125m", "350m", "500m", "1b", "4b"],
                        help="RionConfig size preset (must match --ckpt)")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                        help="bf16 halves resident weights; required for 4b on a 16 GB card")
    parser.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    parser.add_argument("--index", default="data/vault_index.pt")
    parser.add_argument("--no-glossary", action="store_true",
                        help="don't widen vault queries with other names for notes (src/glossary.py, gem #30)")
    parser.add_argument("--title-weight", type=float, default=TITLE_WEIGHT,
                        help="share of keyword strength from words in the note's NAME (Cycle 103b); 0 = body only")
    parser.add_argument("--bm25-weight", type=float, default=BM25_WEIGHT,
                        help="hybrid retrieval: weight of the keyword (BM25) score added to cosine when ranking "
                             "chunks (Cycle 103); 0 = embeddings only")
    parser.add_argument("--k", type=int, default=3, help="chunks to retrieve")
    parser.add_argument("--min-score", type=float, default=0.30,
                        help="drop chunks below this cosine similarity; if "
                             "none pass, answer without context (chat mode)")
    parser.add_argument("--rel-margin", type=float, default=0.10,
                        help="also drop chunks more than this below the question's best cosine (Cycle 111); 0 = off")
    parser.add_argument("--max-new", type=int, default=200)
    parser.add_argument("--temp", type=float, default=0.3, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.15,
                        help="repetition penalty (1.0 = no penalty)")
    parser.add_argument("--min-p", type=float, default=0.0,
                        help="min-p truncation (e.g. 0.05); 0 = off. Applied after top-k.")
    parser.add_argument("--dry", type=float, default=0.8,
                        help="DRY repetition multiplier over generated tokens; 0 = off. Default 0.8: "
                             "repeated 4-grams 1.2%% -> 0.3%% on open questions, cycle79 accuracy "
                             "unchanged, ~2%% tok/s cost (2026-12-08)")
    parser.add_argument("--fast-decode", action=argparse.BooleanOptionalAction, default=False,
                        help="static KV cache + CUDA-graph decode steps (gpt-fast, Gem #22); CUDA only")
    parser.add_argument("--pld", type=int, default=8,
                        help="prompt-lookup decoding draft length; 0 = off. Exact (same output distribution; "
                             "token-identical when greedy). 500M on the PRO 2000: plain path 34 -> 63 tok/s, "
                             "tool path 30 -> 47 tok/s (2026-12-08)")
    parser.add_argument("--query", type=str, default=None, help="one-shot mode")
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--no-entity-budget", action="store_true",
                        help="disable the Cycle-89 per-entity retrieval budget and use "
                             "flat top-k for multi-entity questions too")
    parser.add_argument("--no-web-lookup", action="store_true",
                        help="never search the web: no vault-then-web lookup (src/lookup_gate.py) and the "
                             "web route says it is off")
    parser.add_argument("--no-fallback-context", action="store_true",
                        help="when nothing clears --min-score, answer with NO context "
                             "block (the old behaviour, which hallucinates because "
                             "SYSTEM_PROMPT's refusal clause is conditional on context)")
    parser.add_argument("--pack", choices=["chunks", "sentences"], default="sentences",
                        help="how retrieved notes fill the context: the sentences that match the question "
                             "(src/context_pack.py), or whole chunks (the old way). Cycle 100: answer on screen "
                             "92.6%% -> 98.9%%, 500M accuracy 85.1%% -> 88.6%% (19 fixed, 7 broken, p=0.03)")
    parser.add_argument("--pack-focus", action=argparse.BooleanOptionalAction, default=False,
                        help="with --pack sentences: when the question names some retrieved notes, leave the "
                             "others out (they're distractors the 500M sometimes answers from)")
    parser.add_argument("--pack-order", choices=["best_first", "best_last"], default="best_first",
                        help="with --pack sentences: strongest note first, or last (nearest the question)")
    parser.add_argument("--no-memory", action="store_true",
                        help="leave your memory cards (rion_memory/Remembered/) out of retrieval")
    parser.add_argument("--no-facts", action="store_true",
                        help="disable the deterministic fact lookup (Cycle 85) and "
                             "let the model answer every grounded question")
    parser.add_argument("--no-tools", action="store_true",
                        help="Disable tool dispatch (calc/skill/code) during generation")
    parser.add_argument("--show-sources", action="store_true",
                        help="print retrieved files/scores each turn")
    parser.add_argument("--compare-gate", action="store_true",
                        help="enable the comparison->parametric gate (off by default: 3 live "
                             "serving failures on 2026-07-05; see TRAINING_LOG)")
    parser.add_argument("--think", action="store_true",
                        help="prefill '<thinking>' after the assistant marker on vault turns so a "
                             "thinking-tuned ckpt ALWAYS thinks (it emits tags on only ~5%% of its "
                             "training mix, so unforced thinking is a coin flip)")
    parser.add_argument("--think-mode", default="model", choices=["model", "scaffold"],
                        help="model = the ckpt writes its own thought (prefill the tag only); "
                             "scaffold = the MOUTH writes the whole thought from ticket metadata "
                             "(deterministic, can't be wrong; needs a thinking-tuned ckpt). "
                             "Runtime switch — same checkpoint, no retraining.")
    parser.add_argument("--sessions", default="rion_sessions",
                        help="Cold-tier session archive dir (separate from the vault; never indexed)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    if not os.path.exists(args.ckpt):
        sys.exit(f"Checkpoint not found: {args.ckpt}\n"
                 f"Run cycles/finetune_rag.py first.")
    print(f"Loading model: {args.ckpt}")
    # meta-device build + mmap'd checkpoint: the old path held random fp32 weights AND the
    # checkpoint in RAM (~20 GB for 4b) and got OOM-killed on a 23 GB machine
    from src.rion_transformer import load_for_inference
    model = load_for_inference(cfg, args.ckpt,
                               torch.bfloat16 if args.dtype == "bf16" else torch.float32, device)
    _N_PARAMS = sum(p.numel() for p in model.parameters())     # for "how big are you?" (self_knowledge)
    if args.fast_decode and device.type == "cuda":
        from src.fast_decode import FastDecoder
        model = FastDecoder(model)   # static KV cache + CUDA-graph single-token steps (Gem #22)

    retriever = None
    if not args.no_retrieval:
        if os.path.exists(args.index):
            retriever = VaultRetriever(args.index, device)
            if args.bm25_weight > 0:
                retriever.enable_bm25(args.bm25_weight, title_w=args.title_weight)
            if not args.no_glossary:
                retriever.enable_glossary()
                print(retriever.glossary.stats())
            retriever.no_memory = args.no_memory
            try:                                  # cards saved while the model was down
                print(retriever.sync_cards())
            except Exception as e:                # noqa: BLE001 -- memory must never stop chat
                print(f"memory sync failed: {e}")
        else:
            print(f"WARNING: no vault index at {args.index} — running without "
                  f"retrieval. Build one with run_vault_indexer.py")
    mouth = Mouth("rion_memory")   # the Mouth: routes every turn; entity/keyword extraction lives inside it
    if os.environ.get("RION_MCP_URL") and not args.no_tools:
        # rion_web sets this: register the MCP tools it is connected to into src.tool_dispatch,
        # so a model-emitted <tool name="server_tool">...</tool> call reaches the real MCP server.
        try:
            from src import tool_mcp_bridge
            print(f"MCP bridge: {tool_mcp_bridge.register_all()} tools")
        except Exception as e:     # never let the bridge break chat
            print(f"MCP bridge unavailable: {e}")

    from pathlib import Path
    known_companies = set()
    known_models = set()
    model_to_company = {}
    
    TRIM_WORDS = {
        "premium", "limited", "platinum", "base", "sport", "touring", "type", "r", "gt", "sel", "se", "ev",
        "core", "recharge", "hybrid", "phev", "crossover", "sedan", "coupe", "suv"
    }
    
    PARENT_MAP = {
        "chevrolet": "general-motors",
        "gmc": "general-motors",
        "lexus": "toyota",
        "audi": "volkswagen",
        "kia": "hyundai",
        "jeep": "stellantis"
    }
    
    # 1. Load companies from companies/ directory first
    companies_path = Path("rion_memory/03-Knowledge/companies")
    if companies_path.exists():
        for p in companies_path.glob("*.md"):
            known_companies.add(p.stem.lower())
            
    # 2. Process car files with parent mapping and deduplication
    cars_path = Path("rion_memory/03-Knowledge/cars")
    if cars_path.exists():
        for p in cars_path.glob("*.md"):
            parts = p.stem.split("-")
            co_name = parts[0].lower()
            
            if co_name in PARENT_MAP:
                co_name = PARENT_MAP[co_name]
                
            # Find if there is an existing company that matches co_name (e.g. "ford" in "ford-motor-company")
            matched_co = None
            for c in known_companies:
                if co_name == c or co_name in c.split("-"):
                    matched_co = c
                    break
                    
            if matched_co:
                resolved_co = matched_co
            else:
                known_companies.add(co_name)
                resolved_co = co_name
                
            if len(parts) > 1:
                for part in parts[1:-1]:
                    part_lower = part.lower()
                    if len(part_lower) > 2 and part_lower not in TRIM_WORDS and part_lower not in {"motor", "company", "systems"}:
                        known_models.add(part_lower)
                        model_to_company[part_lower] = resolved_co

    ctx_len = cfg.context_length
    mem = ConversationMemory(hot_max=6)   # Hot/Warm compress-not-clear (Cycle 78, src/memory.py)
    cold_log = []                         # Cold tier: archived to --sessions on exit, never indexed
    k = args.k

    def get_mentioned_entities(text: str) -> tuple[set, set]:
        STOP_PARTS = {
            "the", "company", "systems", "motor", "corporation", "corp", 
            "inc", "co", "limited", "ltd", "group", "association", 
            "industries", "technologies", "platforms", "solutions", "services", "ai", "labs"
        }
        words = re.findall(r'\b\w+\b', text.lower())
        cos = set()
        models = set()
        
        # 1. Match companies
        for co in known_companies:
            co_parts = co.split("-")
            sig_parts = [p.lower() for p in co_parts if len(p) > 2 and p.lower() not in STOP_PARTS]
            if not sig_parts:
                sig_parts = [p.lower() for p in co_parts if len(p) > 2]
            for part in sig_parts:
                if any(part in w for w in words):
                    cos.add(co)
                    break
                        
        # 2. Match models & map to parent company
        for m in known_models:
            if any(m in w for w in words):
                models.add(m)
                parent_co = model_to_company.get(m)
                if parent_co:
                    matched_co = None
                    for c in known_companies:
                        if parent_co in c.split("-"):
                            matched_co = c
                            break
                    if matched_co:
                        cos.add(matched_co)
                    else:
                        cos.add(parent_co)
                
        return cos, models

    NO_CONSENSUS = "\x00no-consensus"      # web_lookup: results found, but they don't back each other up
    def not_found_msg(q: str) -> str:
        terms = lookup_gate.key_terms(q)
        what = " ".join(terms[:3]).title() if terms else "that"
        return f"I couldn't find anything about {what} in your notes or on the web, so I don't know."

    NO_CONSENSUS_MSG = ("I searched the web, but the sources I found don't agree on an answer, so I won't "
                        "guess. The links are above if you want to look.")

    NOT_FOUND = "\x00not-found"            # web_lookup: no result mentions what was asked about
    NOT_ANSWERED = "\x00not-answered"      # web_lookup: results mention it, but none says what was asked

    def refusal(ctx: str, q: str) -> str:
        if ctx == NO_CONSENSUS:
            return NO_CONSENSUS_MSG
        if ctx == NOT_ANSWERED:
            return ("I searched the web, but nothing I found answers that, so I don't know. "
                    "The links are above if you want to look.")
        return not_found_msg(q)
    question_now = ""                        # set per turn: what the coverage check compares against

    def web_lookup(query: str, why: str, quiet_fail: bool = False) -> str | None:
        """Search SearXNG and return note-shaped Context text, or None. Prints "  [web] url | title"
        per result (rion_web shows them as web source chips). quiet_fail: on no results / no
        SearXNG, return None silently so the caller can fall back to the vault."""
        print(f"  [web-lookup] {why}")
        try:
            res = web_search.search(query, n=4)
        except RuntimeError as e:
            print(f"  [web-lookup failed] {e}")
            if not quiet_fail:
                print("I couldn't search the web just now (is the rion-searxng container running?).")
            return None
        if not res:
            print("  [web-lookup] no results")
            if not quiet_fail:
                print("I searched the web but found nothing about that.")
            return None
        for r in res:
            print(f"  [web] {r['url']} | {r['title'][:90]}")
        not_found = lookup_gate.missing_terms(question_now, [r["title"] + " " + r["content"] for r in res])
        if not_found:
            # nothing on the web mentions it (a made-up company): say so rather than answer about something else
            print(f"  [web-lookup] no result mentions {', '.join(not_found[:3])}")
            return NOT_FOUND
        not_said = lookup_gate.unanswered(question_now, [r["title"] + " " + r["content"] for r in res])
        if not_said:
            # the results are about the thing, but none says what was asked ("capital of Mars")
            print(f"  [web-lookup] no result says {', '.join(not_said[:3])}")
            return NOT_ANSWERED
        agree = web_search.agreement(res)
        if agree < web_search.MIN_AGREEMENT:
            # one site's word isn't enough (a subreddit's "capital of Mars"): say so rather than guess
            print(f"  [web-lookup] sources don't agree (best support {agree:.2f})")
            return NO_CONSENSUS
        budget = max((ctx_len - args.max_new - 192) // 2, 128)     # tokens, as for vault context
        from src.tool_dispatch import sanitize_external   # web text can't spoof a tool call (gem #26)
        return sanitize_external(web_search.to_context(res, max_chars=budget * 3))

    def answer(question: str, extra_context: str | None = None, context_label: str = "Tool result"):
        """extra_context: an attached tool result (rion_web `/ctx` turns, e.g. an MCP call). When set,
        the question is answered FROM it -- the shortcut routes (calc, fact lookup, recall) and
        vault retrieval are skipped, and the result rides in the Context block the model was
        trained on. None (every CLI turn) leaves behaviour exactly as before."""
        question = sanitize(question)
        nonlocal question_now
        question_now = question
        
        # --- Mouth digests the turn; the CEO routes it ---
        ticket = mouth.parse(question, compare_gate=args.compare_gate)
        route = ticket["route"]
        if extra_context:
            route = "rag"
            ticket = dict(ticket, route="rag", retrieve=False)

        # about Rion itself, exact facts (version, size, maker, can-you-X): answered straight, like calc
        if ticket.get("about_me") and not extra_context:
            from src import speech as _speech
            _ans = self_knowledge.direct(question, args.ckpt, _N_PARAMS, web=not args.no_web_lookup,
                                         speech=_speech.available())
            if _ans is not None:
                if args.show_sources:
                    print("  [about-me] direct answer")
                print(_ans)
                mem.add_turn(question, _ans, route=route)
                return

        # date and time: answered from the clock (src/date_tool.py, v0.28.0), like calc. Before this,
        # "what's the date?" went to the web and "how many days until Christmas?" to the notes, and the
        # 500M guessed. None = not a clock question; the turn goes on as before.
        if not extra_context and not args.no_facts:
            _d = date_tool.answer(question, founded=_FOUNDED)
            if _d is not None:
                if args.show_sources:
                    print("  [fact-tool] field=date entities=clock")
                print(_d)
                mem.add_turn(question, _d, route=route)
                cold_log.append({"q": question, "a": _d, "route": "date"})
                return

        # calc: the tool computes straight from the question; the Stomach isn't needed
        if route == "calc":
            from src.tool_dispatch import dispatch as _calc, TurnBudget
            res = _calc("calc", ticket.get("expression", question), TurnBudget())
            mm = re.match(r"<result>(.*)</result>", res)
            print(mm.group(1) if mm else "I could not compute that.")
            return
        # facts: same contract as calc -- a deterministic lookup answers straight
        # from the vault's structured frontmatter, and the Stomach isn't needed.
        # Cycle 85: every remaining cycle79 error retrieves the RIGHT entity and
        # emits the WRONG FIELD ("When was BMW founded?" -> "in Munich, Germany").
        # The lookup returns None whenever it is not confident, so anything it
        # declines still goes to the model exactly as before.
        if (_FACT_STORE is not None and not args.no_facts and not extra_context and route in ("rag", "create")
                and not ticket.get("about_me")):
            _hit = _FACT_STORE.answer(question)
            if _hit is not None:
                if args.show_sources:
                    print(f"  [fact-tool] field={_hit['field']} "
                          f"entities={_hit['entities']}")
                print(_hit["answer"])
                mem.add_turn(question, _hit["answer"], route)
                cold_log.append({"q": question, "a": _hit["answer"], "route": "fact"})
                return

        web_ctx = None                      # set when this turn answers from a web search
        if route == "web":
            if args.no_web_lookup:
                print("(web lookup is turned off.)")
                return
            web_ctx = web_lookup(ticket.get("query") or question, "asked to search")
            if web_ctx is None:
                return
            if web_ctx in (NO_CONSENSUS, NOT_FOUND, NOT_ANSWERED):
                print(refusal(web_ctx, question))
                return
        if route == "shell":
            print("(file/vault commands are not wired in yet.)")
            return
        if route == "recall":
            # conversation-meta questions: a deterministic lookup over Warm+Hot -- the 500M never
            # sees these (mt2 answered "what was the first company I asked about" with a repeated
            # fact; the memory tier ALWAYS knows). Also keeps the resolver from entity-rewriting them.
            topics = list(mem.warm)
            for hq, _ha in mem.hot:                      # chronological: Warm topics, then Hot
                h_cos, h_mods = get_mentioned_entities(hq)
                if h_cos or h_mods:
                    t = sorted(h_cos or h_mods)[0].replace("-", " ")
                    if t not in topics:
                        topics.append(t)
            which = ticket.get("which", "all")
            if not topics:
                print("We haven't discussed anything yet.")
            elif which == "first":
                print(f"The first topic you asked about was {topics[0]}.")
            elif which == "last" and len(topics) > 1:
                print(f"Before this, you asked about {topics[-2]}.")
            else:
                print("So far you've asked about: " + ", ".join(topics) + ".")
            return

        # Only questions / note-creation ground in the vault. Greetings, chat, and code skip retrieval
        # entirely -- which structurally prevents the greeting-echo and context-contamination bugs.
        ground = retriever is not None and route in ("rag", "create") and ticket.get("retrieve", True)
        if not ticket.get("retrieve", True) and args.show_sources and not extra_context:
            print("  [gate: comparison question -> parametric (retrieval skipped)]")

        context = None
        if route in ("rag", "create"):
            # topic-shift guard (Cycle 78): DEMOTE the old topic to Warm instead of wiping history --
            # the model keeps the recall ("earlier: ford") without the detail that contaminates.
            # Runs for gated (retrieve:False) turns too, else demotion silently stops firing.
            if mem.hot and (known_companies or known_models):
                curr_cos, curr_mods = get_mentioned_entities(question)
                if curr_cos or curr_mods:
                    hist_cos, hist_mods = set(), set()
                    for hq, _ha in mem.hot:
                        h_cos, h_mods = get_mentioned_entities(hq)
                        hist_cos |= h_cos
                        hist_mods |= h_mods
                    shift = False
                    if curr_cos and hist_cos and not (curr_cos & hist_cos):
                        shift = True
                    if not shift and curr_mods and hist_mods and not (curr_mods & hist_mods):
                        shift = True
                    if shift:
                        demoted = sorted(hist_cos | hist_mods)
                        mem.demote([n.replace("-", " ") for n in demoted])
                        print(f"  [Topic shift: demoted {demoted} to Warm]")

        if ground:
            # Cycle 104: retrieve (and search the web) on the question itself, not the Mouth's search_query.
            # That query keeps only the vault names it finds and drops the words that say what is asked:
            # "Who founded the maker of the Model T?" -> "Model", "What is the C-Suite architecture?" ->
            # "Suite Architecture". Company gold answers in the top 3: 97.4% on it, 99.4% on the question.
            # About-me tickets keep the Mouth's explicit "Rion" (raw "What is Rion?" misses the Rion note).
            search_query = (ticket.get("search_query") if ticket.get("about_me") else None) or ticket.get("clean") or question
            # reference resolution (Cycle 78's validated win): a follow-up that names no entity
            # retrieves on the current Hot topic, not the bare pronoun ("When was it founded?"
            # on its own retrieves a random 1886 company; "ford motor company When was it
            # founded?" retrieves Ford).
            # Cycle 82: ALSO require an actual anaphor/ellipsis. "no entity
            # matched" alone conflates a genuine pronoun follow-up with a
            # self-contained question about an entity the matcher does not know
            # ("Who founded the maker of the iPhone?"), and prepending the Hot
            # topic to the latter is what made a Ferrari conversation answer the
            # iPhone question with "Ferrari was founded by Enzo Ferrari."
            q_cos, q_mods = get_mentioned_entities(question)
            if not q_cos and not q_mods and is_followup(question):
                topic = None
                for hq, _ha in reversed(mem.hot):
                    h_cos, h_mods = get_mentioned_entities(hq)
                    if h_cos or h_mods:
                        topic = sorted(h_cos or h_mods)[0].replace("-", " ")
                        break
                if topic is None and mem.warm:
                    topic = mem.warm[-1]
                if topic:
                    search_query = f"{topic} {search_query}"
                    if args.show_sources:
                        print(f"  [resolved retrieval query -> \"{search_query}\"]")

            # Cycle 85: exclude person/place notes from company-fact questions
            # so promoted entity notes enrich the mesh without crowding the top-k.
            from src.fact_lookup import (route_types as _route_types,
                                         per_entity_search as _per_entity,
                                         FactStore as _FS)
            _inc, _exc = _route_types(question, _FACT_STORE)

            # Cycle 89: when a question names 2+ entities, give EACH one its own
            # budget. Flat top-k lets one monopolise every slot -- "founded
            # first, Aston Martin or Amazon?" returned Aston-Martin x3 with
            # Amazon absent, so the year needed was never on screen. Applied
            # only at 2+ entities: the single-entity path already works, and
            # k=12 (the flat route to the same recall) is ~1,600 tokens against
            # a 1024 window. Falls back to flat whenever it yields nothing.
            _ents = _FACT_STORE.entities_in(question) if _FACT_STORE else []
            results = []
            if len(_ents) >= 2 and not args.no_entity_budget:
                results = [r for r in _per_entity(
                    retriever, _ents, _FS.intent(question) or "",
                    per=2, k_cap=max(k, 2 * len(_ents)),
                    types=_inc, exclude_types=_exc) if r[2] >= args.min_score]
                if results and args.show_sources:
                    print(f"  [entity-budget] {len(_ents)} entities -> "
                          f"{len(results)} chunks ({', '.join(_ents)})")
            if not results:
                results = retriever.keep(retriever.search(search_query, k=k, types=_inc, exclude_types=_exc),
                                         search_query, args.min_score, args.rel_margin)
            if args.show_sources:
                if results:
                    for _t, f, s in results:
                        print(f"  [retrieved] {f}  (score {s:.3f})")
                else:
                    print(f"  [retrieved] nothing above min-score "
                          f"{args.min_score} -- chat mode")
            # Cycle 86: when NOTHING clears min-score, do not drop the Context
            # block. SYSTEM_PROMPT makes refusal conditional -- "when notes ...
            # are provided as context ... say you do not know" -- so with no
            # block at all the model has no instruction to refuse and invents an
            # answer ("The capital of Mars is Mars.", "The president of Atlantis
            # is John D Rockerfeller."). Supplying the low-scoring chunks
            # restores the refusal ("I do not know. The context does not contain
            # that information."), and uses only a prompt shape the model was
            # trained on. Amending SYSTEM_PROMPT instead was measured and
            # changed NOTHING -- a model this size follows its training, not its
            # instructions. Smalltalk never reaches here (it skips retrieval).
            # vault first, then the web (Cycle 102): decided BEFORE the model speaks, from whether the
            # retrieved notes mention what was asked about -- the model can't tell when it doesn't know.
            if ticket.get("about_me") and not extra_context:
                # about Rion itself: answer from live facts (version, model, what's switched on), never the web
                from src import speech as _speech
                web_ctx = self_knowledge.context(args.ckpt, _N_PARAMS, web=not args.no_web_lookup,
                                                 speech=_speech.available())
                if args.show_sources:
                    print("  [about-me] answering from the About Rion block")
            elif not args.no_web_lookup and not extra_context:
                _where, _why = lookup_gate.decide(question, [t + " " + f for t, f, _s in results])
                if _where == "web":
                    web_ctx = web_lookup(search_query, _why, quiet_fail=True)
                    if web_ctx is None:
                        # the vault doesn't cover it AND search failed: the notes on hand are about something
                        # else ("Who founded Rolex?" -> SpaceX), so answering from them would be a guess
                        msg = ("My notes don't cover that, and web search isn't responding right now, "
                               "so I don't know. Try again in a minute.")
                        print(msg)
                        mem.add_turn(question, msg, route=route)
                        return
                    if web_ctx in (NO_CONSENSUS, NOT_FOUND, NOT_ANSWERED):
                        msg = refusal(web_ctx, question)
                        print(msg)
                        mem.add_turn(question, msg, route=route)
                        return
            fallback = False
            if web_ctx is None and not results and not args.no_fallback_context:
                results = retriever.search(search_query, k=k,
                                           types=_inc, exclude_types=_exc)
                fallback = bool(results)
                if fallback and args.show_sources:
                    print(f"  [fallback] no chunk cleared {args.min_score}; "
                          f"supplying top-{len(results)} anyway so the refusal "
                          f"instruction applies")
            if results and web_ctx is None:
                # budget: leave room for generation + prompt/history overhead
                budget = ctx_len - args.max_new - 192
                context = fit_context(sp, results, max(budget // 2, 128), pack=args.pack, question=question,
                                      entities=[_FACT_STORE.display.get(e) or e for e in _ents],
                                      order=args.pack_order, focus=args.pack_focus)
            # Warm recall rides in the context block (the history slots stay verbatim-Hot only)
            warm = mem.warm_note()
            if warm:
                context = f"{warm}\n\n{context}" if context else warm

        if web_ctx is not None:
            context = web_ctx                  # the vault didn't have it: answer from the search only

        if extra_context:
            _ids = sp.Encode(extra_context)
            _cap = max((ctx_len - args.max_new - 192) // 2, 128)
            if len(_ids) > _cap:
                extra_context = sp.Decode(_ids[:_cap]) + " ..."
                if args.show_sources:
                    print(f"  [tool result truncated to {_cap} tokens]")
            context = f"{context_label}:\n{extra_context}" + (f"\n\n{context}" if context else "")

        # trim a local copy of Hot until the prompt fits (mem keeps its own hot_max cap).
        # Gated parametric turns are self-contained ("which was founded first, X or Y?") and get
        # NO history: Hot facts about other entities leak into the answer (observed: Ford's 1903).
        hot = list(mem.hot) if ticket.get("retrieve", True) else []
        hot_all = len(hot)                   # the prompt log reports how many were dropped to fit
        sysmsg = SYSTEM_PROMPT + THINK_HINT if args.think else SYSTEM_PROMPT
        while True:
            prompt = build_prompt(question, context=context, history=hot, system=sysmsg)
            if args.think and route in ("rag", "create"):
                if args.think_mode == "scaffold":
                    # Mouth-written thought from ticket metadata: SAME templates the thinking
                    # traces were trained on (one source of truth: gen_multiturn_traces._thought)
                    from cycles.gen_multiturn_traces import _thought
                    ent = None
                    q_cos2, q_mods2 = get_mentioned_entities(question)
                    if q_cos2 or q_mods2:
                        ent, kind2 = sorted(q_cos2 or q_mods2)[0].replace("-", " "), "topic"
                    else:
                        for hq2, _ha2 in reversed(mem.hot):
                            h_cos2, h_mods2 = get_mentioned_entities(hq2)
                            if h_cos2 or h_mods2:
                                ent, kind2 = sorted(h_cos2 or h_mods2)[0].replace("-", " "), "followup"
                                break
                    if ent:
                        thought = _thought(dict(entity=ent, q=question, kind=kind2))
                        prompt += f"<thinking>{thought}</thinking> "
                    else:
                        prompt += "<thinking>"   # unknown entity: let the model think
                else:
                    prompt += "<thinking>"       # force the thought; the model only fills it in
            if len(sp.Encode(prompt)) + args.max_new <= ctx_len or not hot:
                break
            hot = hot[1:]

        if args.think and args.think_mode == "model" and route in ("rag", "create"):
            print("<thinking>", end="", flush=True)      # the tag lives in the prompt; echo it
        thinking_turn = args.think and route in ("rag", "create")
        gstats = {}
        if args.no_tools or thinking_turn:
            text, n, dt = generate_stream(model, sp, prompt, device,
                                          max_new=args.max_new,
                                          temp=args.temp, top_k=args.top_k,
                                          repetition_penalty=args.repetition_penalty, min_p=args.min_p, dry=args.dry, pld=args.pld,
                                          require_think_close=(thinking_turn and
                                                               args.think_mode == "model"), stats=gstats)
        else:
            # pass the raw question so the calc tool computes from it, not the model's transcription
            text, n, dt = generate_stream_tools(model, sp, prompt, device,
                                                max_new=args.max_new,
                                                temp=args.temp, top_k=args.top_k,
                                                repetition_penalty=args.repetition_penalty, min_p=args.min_p, dry=args.dry,
                                                pld=args.pld, calc_query=question, stats=gstats)
        if n and dt > 0:
            print(f"  ({n} tokens, {n / dt:.1f} tok/s)")
        if "tokens" in gstats:
            print(usage_log.prompt_line(dict(gstats, ctx=ctx_len, dropped=hot_all - len(hot))))
        # filler-turn pruning lives in add_turn: factual turns enter Hot; greetings/chat never do
        # (they cause echo loops)
        # thinking tags (Cycle 81 A/B ckpts): the thought streams live for debuggability but must
        # never persist -- Hot history and traces are trained on CLEAN answers.
        if args.think and args.think_mode == "model" and route in ("rag", "create"):
            text = "<thinking>" + text          # re-attach the prefilled tag so the strip matches
        clean = re.sub(r"<thinking>.*?</thinking>\s*", "", text, flags=re.S).strip()
        if thinking_turn and (not clean or THOUGHT_PARROT_RE.match(clean)):
            # the thought leaked as the whole answer (think2 chat bug) -> one retry, plain prompt
            print("  [thought-only answer -> plain retry]")
            prompt = build_prompt(question, context=context, history=hot)
            text, n, dt = generate_stream(model, sp, prompt, device,
                                          max_new=args.max_new, temp=args.temp,
                                          top_k=args.top_k,
                                          repetition_penalty=args.repetition_penalty, min_p=args.min_p, dry=args.dry, pld=args.pld)
            clean = re.sub(r"<thinking>.*?</thinking>\s*", "", text, flags=re.S).strip()
            if THOUGHT_PARROT_RE.match(clean):
                clean = ""                       # still a thought: treat as no-answer
        # safety net (Cycle 102): answered from the vault but said "I don't know" -> search and answer again.
        # "[web-retry]" tells rion_web to clear the streamed refusal before the new answer.
        if (clean and web_ctx is None and ground and not extra_context and not args.no_web_lookup
                and lookup_gate.is_refusal(clean)):
            retry_ctx = web_lookup(question, "the vault answer was \"I don't know\"", quiet_fail=True)
            if retry_ctx is not None and retry_ctx not in (NO_CONSENSUS, NOT_FOUND, NOT_ANSWERED):     # no agreement: the refusal stands
                print("\n  [web-retry]")
                prompt = build_prompt(question, context=retry_ctx, history=hot)
                text, n, dt = generate_stream(model, sp, prompt, device, max_new=args.max_new, temp=args.temp,
                                              top_k=args.top_k, repetition_penalty=args.repetition_penalty,
                                              min_p=args.min_p, dry=args.dry, pld=args.pld)
                if n and dt > 0:
                    print(f"  ({n} tokens, {n / dt:.1f} tok/s)")
                clean = re.sub(r"<thinking>.*?</thinking>\s*", "", text, flags=re.S).strip() or clean
        if clean:
            mem.add_turn(question, clean, route=route)
            cold_log.append({"q": question, "answer": clean, "route": route})
        else:
            # Empty answer (model emitted EOS / a turn-marker first). Do NOT append an empty
            # assistant turn: that pattern cues the model to keep returning empties (a death
            # spiral that blanks every later turn). Dropping it lets the next turn recover.
            print("  [no answer returned — try rephrasing, or /clear to reset]")

    if args.query:
        answer(args.query)
        return

    print("\nRion RAG chat. Commands: /clear, /k N, exit\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        if q == "/clear":
            mem.clear()
            print("(memory cleared)")
            continue
        if q.startswith("/ctx "):
            # rion_web tool turn: one JSON line {"q": question, "context": tool result}
            try:
                _p = json.loads(q[5:])
                _q, _ctx = str(_p["q"]).strip(), str(_p.get("context", ""))
                _label = " ".join(str(_p.get("label") or "Tool result").split())[:80]
            except (ValueError, KeyError, TypeError):
                print('usage: /ctx {"q": "...", "context": "..."}')
                continue
            print("rion> ", end="", flush=True)
            answer(_q or "Summarize this.", extra_context=_ctx or None, context_label=_label)
            continue
        if q.startswith("/regen "):
            # rion_web "Regenerate": forget the last answer to this same question (else the model
            # just copies it out of Hot history), then answer again
            _q = q[7:].strip()
            if mem.hot and mem.hot[-1][0] == _q:
                mem.hot.pop()
            if cold_log and cold_log[-1].get("q") == _q:
                cold_log.pop()
            print("rion> ", end="", flush=True)
            _t = args.temp
            args.temp = max(_t, 0.8)          # same prompt at 0.3 gives the same text: loosen it once
            try:
                answer(_q)
            finally:
                args.temp = _t
            continue
        if q == "/memsync":
            # rion_web: a memory card was saved, replaced or forgotten -- re-read rion_memory/Remembered/
            try:
                print(f"  [memory] {retriever.sync_cards() if retriever else 'no retriever'}")
            except Exception as e:                # noqa: BLE001
                print(f"  [memory] sync failed: {e}")
            continue
        if q.startswith("/set "):
            # rion_web Settings: live-tune generation/retrieval without reloading the model.
            # One JSON object; unknown keys are ignored, values are clamped to sane ranges.
            _live = {"temp": (float, 0.0, 2.0), "top_k": (int, 1, 200), "max_new": (int, 16, 1024),
                     "repetition_penalty": (float, 1.0, 2.0), "min_p": (float, 0.0, 0.5),
                     "dry": (float, 0.0, 3.0), "k": (int, 1, 10), "min_score": (float, 0.0, 1.0),
                     "no_facts": (bool, None, None), "no_tools": (bool, None, None),
                     "pack": (str, ("chunks", "sentences"), None), "no_memory": (bool, None, None),
                     "pack_order": (str, ("best_first", "best_last"), None)}
            try:
                _p = json.loads(q[5:])
                if not isinstance(_p, dict):
                    raise ValueError("not an object")
            except ValueError:
                print('usage: /set {"temp": 0.3, ...}')
                continue
            _done = []
            for _key, _val in _p.items():
                if _key not in _live:
                    continue
                _ty, _lo, _hi = _live[_key]
                try:
                    if _ty is str:                          # a choice: only the listed values
                        if _val not in _lo:
                            continue
                        _v = _val
                    else:
                        _v = bool(_val) if _ty is bool else min(max(_ty(_val), _lo), _hi)
                except (TypeError, ValueError):
                    continue
                setattr(args, _key, _v)
                if _key == "k":
                    k = _v
                if _key == "no_memory" and retriever is not None:
                    retriever.no_memory = _v
                _done.append(f"{_key}={_v}")
            print(f"(settings: {', '.join(_done) or 'nothing changed'})")
            continue
        if q.startswith("/gen "):
            # rion_web Documents/Research: one stateless generation -- no Hot/Cold memory, no tools.
            # {"q": instruction, "text": optional context, "retrieve": bool, "k": N, "max_new": N, "temp": t}
            try:
                _p = json.loads(q[5:])
                _q = str(_p["q"]).strip()
                _mn = min(max(int(_p.get("max_new", args.max_new)), 16), 1024)
                _tp = min(max(float(_p.get("temp", args.temp)), 0.0), 2.0)
                _kk = min(max(int(_p.get("k", k)), 1), 10)
            except (ValueError, KeyError, TypeError):
                print('usage: /gen {"q": "...", "text": "...", "retrieve": false}')
                continue
            _budget = max((ctx_len - _mn - 192) // 2, 128)
            _parts = []
            if _p.get("retrieve") and retriever is not None:
                _res = [r for r in retriever.search(_q, k=_kk) if r[2] >= args.min_score] \
                    or retriever.search(_q, k=_kk)
                for _t, _f, _s in _res:
                    print(f"  [retrieved] {_f}  (score {_s:.3f})")
                if _res:
                    _parts.append(fit_context(sp, _res, _budget))
            if _p.get("text"):
                _ids = sp.Encode(str(_p["text"]))
                _parts.append(sp.Decode(_ids[:_budget]) + (" ..." if len(_ids) > _budget else ""))
            _ctx = "\n\n".join(_parts) or None
            if _p.get("echo_ctx") and _ctx:     # rion_web saves (question, context, answer) traces
                print("  [context] " + json.dumps(_ctx))
            _prompt = build_prompt(_q, context=_ctx, history=[])
            print("rion> ", end="", flush=True)
            _text, _n, _dt = generate_stream(model, sp, _prompt, device, max_new=_mn, temp=_tp,
                                             top_k=args.top_k, repetition_penalty=args.repetition_penalty,
                                             min_p=args.min_p, dry=args.dry, pld=args.pld)
            if _n and _dt > 0:
                print(f"  ({_n} tokens, {_n / _dt:.1f} tok/s)")
            continue
        if q.startswith("/plan "):
            # rion_web Research: which known entities and which notes a question touches. One JSON line.
            try:
                _p = json.loads(q[6:])
                _q = str(_p["q"]).strip()
                _kk = min(max(int(_p.get("k", 8)), 1), 20)
            except (ValueError, KeyError, TypeError):
                print('usage: /plan {"q": "...", "k": 8}')
                continue
            # display names ("Mercedes-Benz", "Ford Motor Company"), in question order
            _ents = [_FACT_STORE.display.get(_e) or _e for _e in _FACT_STORE.entities_in(_q)] if _FACT_STORE else []
            _notes, _seen = [], set()
            if retriever is not None:
                for _t, _f, _s in retriever.search(_q, k=_kk * 3):
                    if _f not in _seen:
                        _seen.add(_f)
                        _notes.append({"file": _f, "score": round(float(_s), 4)})
                    if len(_notes) >= _kk:
                        break
            print("rion> " + json.dumps({"entities": _ents, "notes": _notes}))
            continue
        if q.startswith("/k "):
            try:
                k = max(1, int(q.split()[1]))
                print(f"(top-k set to {k})")
            except (IndexError, ValueError):
                print("usage: /k N")
            continue
        print("rion> ", end="", flush=True)
        answer(q)

    # Cold tier: archive the session to its own store (separate from rion_memory, never indexed)
    if cold_log:
        os.makedirs(args.sessions, exist_ok=True)
        path = os.path.join(args.sessions, f"session_{int(time.time())}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for i, row in enumerate(cold_log, 1):
                f.write(json.dumps({"turn": i, **row}) + "\n")
        print(f"(session archived -> {path})")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # paths are repo-root relative
    main()
