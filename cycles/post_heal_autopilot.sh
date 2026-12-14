#!/usr/bin/env bash
# Post-heal autopilot for the Cycle 92 healing run (rion-heal-c92). Armed 2026-12-09.
# Waits until the heal unit has stopped AND train.log shows the trainer's clean "Done." line (a crash
# never triggers it -- the watchdog handles crashes), then runs, each step independent:
#   1. soup the last 3 step_*.pt                      (src/ckpt_soup.py, Gem #24)
#   2. val-eval final.pt / soup / best.pt, same windows (cycles/eval_ckpt_val.py) -> winner.txt
#   3. gpt-fast decode benchmark in bf16                (cycles/cycle93_fast_decode.py)
#   4. GGUF export of the winner + q8_0 + llama-bench  (src/export_gguf.py, Gem #23)
#   5. autoresearch gem queue on the PRO 2000           (autoresearch/queue_pro2000.json, Gem #13)
# Every heavy step runs under a MemoryMax scope so it cannot take the desktop down.
set -u
R=/home/_homeos/Projects/rion
cd "$R" || exit 1
HEAL=checkpoints/rion-4b-heal-c92
OUT=scratch/post_heal
PY=.venv/bin/python
mkdir -p "$OUT" scratch/gguf scratch/autoresearch
export CUDA_DEVICE_ORDER=PCI_BUS_ID
log() { echo "[$(date -Is)] $*" | tee -a "$OUT/autopilot.log"; }
cap() { local mem=$1; shift; systemd-run --user --scope -q -p MemoryMax="$mem" "$@"; }

log "armed; waiting for rion-heal-c92 to finish cleanly"
while true; do
  if ! systemctl --user is-active -q rion-heal-c92 && grep -q "^Done. Best val loss" "$HEAL/train.log"; then
    break
  fi
  sleep 600
done
sleep 60   # let the final save settle
log "healing finished: $(grep '^Done. Best val loss' "$HEAL/train.log" | tail -1)"

# 1. soup
mapfile -t LAST < <(ls -v "$HEAL"/step_*.pt | tail -3)
log "step 1: soup of ${LAST[*]}"
if cap 16G "$PY" -m src.ckpt_soup "${LAST[@]}" --out "$HEAL/soup_last3.pt" >> "$OUT/autopilot.log" 2>&1; then
  log "step 1: ok"
else
  log "step 1: FAILED rc=$?"
fi

# 2. paired val eval on the PRO 2000
for c in "$HEAL/final.pt" "$HEAL/soup_last3.pt" "$HEAL/best.pt"; do
  [ -f "$c" ] || { log "step 2: skip missing $c"; continue; }
  log "step 2: eval $c"
  CUDA_VISIBLE_DEVICES=1 cap 12G "$PY" cycles/eval_ckpt_val.py --ckpt "$c" --model 4b --eval-steps 256 \
    --json "$OUT/val.jsonl" >> "$OUT/autopilot.log" 2>&1 || log "step 2: FAILED on $c rc=$?"
done
WIN=$("$PY" -c "
import json,sys
rs=[json.loads(l) for l in open('$OUT/val.jsonl')] if __import__('os').path.exists('$OUT/val.jsonl') else []
print(min(rs,key=lambda r:r['val_loss'])['ckpt'] if rs else '$HEAL/final.pt')")
echo "$WIN" > "$OUT/winner.txt"
log "step 2: winner = $WIN"

# 3. decode benchmark (500m RAG model, bf16 on the PRO 2000)
log "step 3: cycle93 fast decode bf16"
CUDA_VISIBLE_DEVICES=1 cap 8G "$PY" cycles/cycle93_fast_decode.py --model 4b --ckpt "$WIN" --dtype bf16 --json "$OUT/cycle93_bf16.json" \
  >> "$OUT/autopilot.log" 2>&1 && log "step 3: ok" || log "step 3: FAILED rc=$?"

# 4. GGUF of the winner
G=scratch/gguf/rion-4b-heal
log "step 4: GGUF export of $WIN"
if cap 20G "$PY" -m src.export_gguf --ckpt "$WIN" --model 4b --out "$G-f16.gguf" --name rion-4b-heal \
     >> "$OUT/autopilot.log" 2>&1 \
   && cap 8G llama-quantize "$G-f16.gguf" "$G-q8_0.gguf" q8_0 >> "$OUT/autopilot.log" 2>&1; then
  CUDA_VISIBLE_DEVICES=1 llama-bench -m "$G-q8_0.gguf" -ngl 99 -o json > "$OUT/bench_4b.json" 2>>"$OUT/autopilot.log" \
    && log "step 4: ok" || log "step 4: bench FAILED rc=$?"
else
  log "step 4: FAILED rc=$?"
fi

# 5. gem queue on the PRO 2000 (~10 h: 9 configs x 3 seeds x 16 min)
log "step 5: autoresearch queue on pro2000"
"$PY" autoresearch/harness.py queue autoresearch/queue_pro2000.json --gpu pro2000 --seeds 0 1 2 \
  > scratch/autoresearch/queue_pro2000.log 2>&1 && log "step 5: ok" || log "step 5: FAILED rc=$?"

log "all steps done"
touch "$OUT/DONE"
