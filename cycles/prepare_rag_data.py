"""
prepare_rag_data.py  --  Build the RAG/chat SFT dataset for Rion.

Mix:
  - SQuAD v1.1 train (~87k, --squad-frac to downsample): context-grounded QA ->
    teaches answering from retrieved context (extractive grounding).
  - databricks-dolly-15k:    instruction following; its closed_qa /
    information_extraction / summarization categories also carry a context block.
  - OASST1 English best-reply pairs (--oasst-max, default 20k): real open-ended
    conversation, which SQuAD/Dolly lack. This is what teaches actual chat vs.
    terse extractive answers.
  - Smalltalk / persona pack: short greetings, acknowledgements, and reactions.
  - TinyStories replay (~10% of tokens, loss on all tokens) -> prevents
    catastrophic forgetting of base language ability.

Each example is rendered with the chat template in src/rag_prompt.py and
tokenized with the existing TinyStories SentencePiece model. Loss is masked
to the assistant answer (+ EOS); replay examples train on every token.

Output (compact packed format):
  data/rag_sft/train.pt and val.pt, each:
    {"tokens": int32 1-D tensor, "offsets": int64 (N+1), "label_start": int64 (N)}
  where example i = tokens[offsets[i]:offsets[i+1]] and loss starts at
  label_start[i] (position index within the example).

Usage:
  python cycles/prepare_rag_data.py
"""

import os
import sys
import argparse
import random

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rag_prompt import build_prompt
from src.rion_text import sanitize

EOS_ID = 2
MIN_CTX_TOKENS = 32   # skip example if context must shrink below this

REFUSAL = "I do not know. The context does not contain that information."

# Chitchat/persona pack: teaches the model to handle non-QA turns without
# context. Each pair is repeated SMALLTALK_REPEAT times in the train set.
SMALLTALK = [
    ("good morning", "Good morning! How can I help you today?"),
    ("good evening", "Good evening! What can I do for you?"),
    ("hello", "Hello! How can I help?"),
    ("hi", "Hi there! What would you like to know?"),
    ("hey", "Hey! How can I help you?"),
    ("how are you", "I am doing well, thank you. How can I help you?"),
    ("how are you doing", "I am doing fine. What can I do for you?"),
    ("what's up", "Not much! I am ready to help. What do you need?"),
    ("good night", "Good night! Talk to you later."),
    ("thanks", "You are welcome!"),
    ("thank you", "You are welcome! Happy to help."),
    ("ok", "Alright. Let me know if you need anything else."),
    ("okay", "Okay. Is there anything else you would like to know?"),
    ("uh huh", "Let me know if you have a question."),
    ("sure", "Great. What would you like to do next?"),
    ("nice", "Glad to hear it! Anything else?"),
    ("cool", "Anything else you would like to know?"),
    ("bye", "Goodbye! Talk to you soon."),
    ("goodbye", "Goodbye! Have a great day."),
    ("who are you", "I am Rion, a small local assistant. I answer questions "
                    "using notes from your vault."),
    ("what are you", "I am Rion, a small language model that runs locally on "
                     "your machine and answers questions from your notes."),
    ("what can you do", "I can answer questions using the notes in your "
                        "vault. Ask me about anything stored there."),
    ("what is your name", "My name is Rion."),
    ("help", "Ask me a question and I will look it up in your notes."),
    ("are you there", "Yes, I am here. What do you need?"),
    ("can you help me", "Of course. What would you like to know?"),
    # short reactions / acknowledgements — the turns where the model used to
    # parrot the previous answer ("awesome" -> "yo! The answer is 9.0.")
    ("awesome", "Glad you think so! What would you like to do next?"),
    ("nice one", "Thanks! Anything else I can help with?"),
    ("got it", "Great. Let me know if you need anything else."),
    ("makes sense", "Glad that helps. Anything else?"),
    ("yo", "Hey! What can I do for you?"),
    ("yep", "Alright. What would you like to do next?"),
    ("interesting", "Want me to go into more detail on that?"),
    ("hmm", "Take your time. What would you like to know?"),
    ("never mind", "No problem. Let me know if anything else comes up."),
    ("good job", "Thank you! What else can I help with?"),
]
SMALLTALK_REPEAT = 40

# Identity / persona pack — heavily weighted so the model reliably knows it is Rion. Without strong
# weight here the conversational data (OASST etc., full of "my name is <random>") wins and the model
# invents a name ("My name is Tom..."). Covers the phrasings people actually use, not just one key.
PERSONA = [
    ("what is your name", "My name is Rion."),
    ("what's your name", "My name is Rion."),
    ("whats your name", "My name is Rion."),
    ("your name?", "My name is Rion."),
    ("do you have a name", "Yes, my name is Rion."),
    ("what should I call you", "You can call me Rion."),
    ("who are you", "I am Rion, a small assistant that runs locally on your machine and answers "
                    "questions using your notes."),
    ("what are you", "I am Rion, a small language model that runs locally on your machine."),
    ("tell me about yourself", "I am Rion, a small local assistant. I run on your machine and "
                               "answer questions using the notes in your vault."),
    ("introduce yourself", "Hi, I am Rion, a small assistant that runs locally and answers "
                           "questions from your notes."),
    ("are you Tom", "No, my name is Rion."),
    ("what is your name again", "My name is Rion."),
]
PERSONA_REPEAT = 100


def encode_example(sp, question, answer, context, max_len, clean=True):
    """Tokenize one example; returns (ids, label_start) or None if it can't fit.

    Truncates the context (token-level) once if the sequence is too long.
    Text is sanitized for the TinyStories tokenizer (OOV chars -> UNK otherwise).
    """
    if clean:
        question = sanitize(question)
        answer = sanitize(answer or "")
        context = sanitize(context) if context else context
    answer = answer.strip()
    if not answer:
        return None

    for _ in range(2):
        prompt_ids = sp.Encode(build_prompt(question, context=context))
        ans_ids = sp.Encode(answer) + [EOS_ID]
        total = len(prompt_ids) + len(ans_ids)
        if total <= max_len:
            return prompt_ids + ans_ids, len(prompt_ids)
        if not context:
            return None
        # Trim context tokens by the overflow (+ small margin) and rebuild.
        ctx_ids = sp.Encode(context)
        keep = len(ctx_ids) - (total - max_len) - 8
        if keep < MIN_CTX_TOKENS:
            return None
        context = sp.Decode(ctx_ids[:keep])
    return None


def _oasst_pairs(messages):
    """Pure: OASST1 message dicts -> [(prompter_text, best_assistant_reply), ...].

    Keeps English assistant replies that are the top-ranked answer to their prompt (rank 0, or None
    when unranked), paired with their English prompter parent. Pure/testable -- no `datasets` needed."""
    by_id = {m["message_id"]: m for m in messages}
    pairs = []
    for m in messages:
        if m.get("role") != "assistant" or m.get("lang") != "en":
            continue
        if m.get("rank") not in (0, None):        # only the best reply per prompt -> less duplication
            continue
        parent = by_id.get(m.get("parent_id"))
        if parent and parent.get("role") == "prompter" and parent.get("lang") == "en":
            q, a = (parent.get("text") or "").strip(), (m.get("text") or "").strip()
            if q and a:
                pairs.append((q, a))
    return pairs


def load_oasst(sp, max_len, limit=0, seed=1337):
    """Single-turn English (prompt -> best assistant reply) pairs from OASST1: real open-ended
    conversation, which the SQuAD/Dolly mix lacks. Returns encoded (ids, label_start) examples."""
    from datasets import load_dataset
    try:
        oa = load_dataset("OpenAssistant/oasst1", split="train")
    except Exception as e:
        print(f"WARNING: could not load OASST1 ({e}); skipping conversational pack.")
        return []
    pairs = _oasst_pairs(oa)
    random.Random(seed).shuffle(pairs)
    if limit and limit > 0:
        pairs = pairs[:limit]
    out = []
    for q, a in pairs:
        enc = encode_example(sp, q, a, None, max_len)
        if enc is not None:
            out.append(enc)
    print(f"OASST conversational pairs kept: {len(out):,} (of {len(pairs):,} candidates)")
    return out


def pack(examples):
    """Pack list of (ids, label_start) into the compact tensor format."""
    offsets = [0]
    label_starts = []
    flat = []
    for ids, ls in examples:
        flat.extend(ids)
        offsets.append(len(flat))
        label_starts.append(ls)
    return {
        "tokens": torch.tensor(flat, dtype=torch.int32),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "label_start": torch.tensor(label_starts, dtype=torch.int64),
    }


def main():
    parser = argparse.ArgumentParser(description="Build Rion RAG SFT dataset")
    parser.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    parser.add_argument("--tinystories", default="data/tinystories/train_tokens.pt",
                        help="Pre-tokenized TinyStories tensor for replay")
    parser.add_argument("--out", default="data/rag_sft")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--replay-frac", type=float, default=0.10,
                        help="Fraction of final examples that are TinyStories replay")
    parser.add_argument("--replay-len", type=int, default=512)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--refusal-frac", type=float, default=0.08,
                        help="Fraction of SQuAD examples turned into "
                             "mismatched-context refusal negatives")
    parser.add_argument("--squad-frac", type=float, default=1.0,
                        help="Fraction of SQuAD to keep; lower it (e.g. 0.5) to shift the "
                             "mix away from extractive QA toward conversation")
    parser.add_argument("--no-oasst", dest="oasst", action="store_false",
                        help="Skip the OASST conversational pack")
    parser.add_argument("--oasst-max", type=int, default=20000,
                        help="Cap on OASST conversational pairs (0 = all)")
    parser.set_defaults(oasst=True)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    random.seed(args.seed)

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    from datasets import load_dataset

    train_examples = []
    skipped = 0

    # ---- SQuAD v1.1 -------------------------------------------------------
    print("Loading SQuAD v1.1 ...")
    squad = load_dataset("squad", split="train")
    print(f"SQuAD train examples: {len(squad):,}")
    n_squad = len(squad)
    for i, ex in enumerate(squad):
        if args.squad_frac < 1.0 and random.random() >= args.squad_frac:
            continue                                  # downsample SQuAD to rebalance toward chat
        if random.random() < args.refusal_frac:
            # Refusal negative: question paired with a random WRONG context.
            # Teaches "say you do not know" instead of hallucinating
            # (todo_list.md section 2: warning mechanism).
            wrong = squad[random.randrange(n_squad)]["context"]
            enc = encode_example(sp, ex["question"], REFUSAL, wrong, args.max_len)
        else:
            enc = encode_example(sp, ex["question"], ex["answers"]["text"][0],
                                 ex["context"], args.max_len)
        if enc is None:
            skipped += 1
        else:
            train_examples.append(enc)
        if (i + 1) % 10000 == 0:
            print(f"  SQuAD {i + 1:,}/{len(squad):,}")

    # ---- Dolly-15k ---------------------------------------------------------
    print("Loading databricks-dolly-15k ...")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    print(f"Dolly examples: {len(dolly):,}")
    for ex in dolly:
        ctx = ex.get("context") or None
        enc = encode_example(sp, ex["instruction"], ex["response"], ctx, args.max_len)
        if enc is None:
            skipped += 1
        else:
            train_examples.append(enc)

    # ---- OASST conversational pack -----------------------------------------
    if args.oasst:
        print("Loading OASST1 conversational pairs ...")
        train_examples.extend(load_oasst(sp, args.max_len, limit=args.oasst_max, seed=args.seed))

    # ---- Smalltalk / persona pack ------------------------------------------
    print(f"Adding {len(SMALLTALK)} smalltalk pairs x{SMALLTALK_REPEAT} ...")
    for q, a in SMALLTALK:
        enc = encode_example(sp, q, a, None, args.max_len)
        if enc is not None:
            train_examples.extend([enc] * SMALLTALK_REPEAT)

    print(f"Adding {len(PERSONA)} persona/identity pairs x{PERSONA_REPEAT} ...")
    for q, a in PERSONA:
        enc = encode_example(sp, q, a, None, args.max_len)
        if enc is not None:
            train_examples.extend([enc] * PERSONA_REPEAT)

    print(f"SFT examples kept: {len(train_examples):,}  (skipped {skipped:,} too-long/empty)")

    # ---- TinyStories replay ------------------------------------------------
    if args.replay_frac > 0 and os.path.exists(args.tinystories):
        n_sft = len(train_examples)
        n_replay = int(args.replay_frac * n_sft / (1.0 - args.replay_frac))
        print(f"Adding {n_replay:,} TinyStories replay windows ({args.replay_len} tokens each)...")
        tokens = torch.load(args.tinystories, weights_only=True)
        max_start = len(tokens) - args.replay_len - 1
        for _ in range(n_replay):
            s = random.randint(0, max_start)
            window = tokens[s: s + args.replay_len].tolist()
            train_examples.append((window, 0))  # loss on all tokens
    elif args.replay_frac > 0:
        print(f"WARNING: {args.tinystories} not found — skipping replay mix.")

    random.shuffle(train_examples)

    # ---- Validation set (SQuAD validation split) ---------------------------
    print("Building validation set from SQuAD validation split ...")
    squad_val = load_dataset("squad", split="validation")
    val_examples = []
    for ex in squad_val:
        if len(val_examples) >= args.val_size:
            break
        enc = encode_example(sp, ex["question"], ex["answers"]["text"][0],
                             ex["context"], args.max_len)
        if enc is not None:
            val_examples.append(enc)

    # ---- Save ---------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    train_path = os.path.join(args.out, "train.pt")
    val_path = os.path.join(args.out, "val.pt")
    torch.save(pack(train_examples), train_path)
    torch.save(pack(val_examples), val_path)

    n_tokens = sum(len(ids) for ids, _ in train_examples)
    print(f"\nSaved {len(train_examples):,} train examples ({n_tokens:,} tokens) -> {train_path}")
    print(f"Saved {len(val_examples):,} val examples -> {val_path}")


if __name__ == "__main__":
    main()
