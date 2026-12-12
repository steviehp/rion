#!/bin/bash
# Cycle 106 code ablation, queued behind Cycle 105 on the Quadro T2000 ONLY (the PRO 2000 is healing).
#   1. wait for Cycle 105 phase C to finish, then stop the c105 unit as phase D starts
#      (phase D, 100M on the random mixes, was the least useful part now that 25M -> 100M ranks hold)
#   2. 25M: 10 mixes x 3 seeds, 12M tokens, 1200 RAG examples, 160 windows/domain   (~17 h)
#   3. 100M: knowledge base at 0/10/20% code x 2 seeds, 12M tokens                   (~15 h)
#   4. resume Cycle 105 phase D (finished runs are skipped)
# Report: data/mix_domains/report_c106.md; phone ping after each step.
#
#   systemd-run --user --unit=rion-c106-code -p MemoryMax=5G -p WorkingDirectory=$PWD bash cycles/cycle106_run.sh
cd "$(dirname "$0")/.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
LOG=data/mix_domains/sweep.log
TOPIC=${RION_NTFY_TOPIC:-$(cat "$HOME/.config/rion/ntfy_topic" 2>/dev/null)}
ping() {
  [ -n "$TOPIC" ] && curl -fsS -m 15 -H "Title: $1" -H "Tags: rion" -d "$2" "https://ntfy.sh/$TOPIC" >/dev/null 2>&1
}
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

# 1. wait for phase C, then stop c105 before phase D trains anything worth keeping
while systemctl --user is-active --quiet rion-c105-sweep && ! grep -q "phase D start" "$LOG"; do sleep 30; done
if systemctl --user is-active --quiet rion-c105-sweep; then
  systemctl --user stop rion-c105-sweep
  log "c106: paused c105 before phase D (resumes after c106)"
fi
sleep 10

STRICT=(--mixes data/mix_domains/mixes_c106.json --results data/mix_domains/results_c106.jsonl
        --tokens 12000000 --rag-n 1200 --dom-n 160)

log "c106 start: 25m code ablation, 3 seeds"
for s in 0 1 2; do
  $PY -u cycles/cycle105_mix_sweep.py --run --size 25m --seed $s "${STRICT[@]}" >> "$LOG" 2>&1
done
$PY cycles/cycle106_code.py --analyze > /dev/null 2>> "$LOG"
log "c106 25m done"
ping "Rion c106: 25M code test done" "30 runs, 3 seeds. Report: data/mix_domains/report_c106.md"

log "c106 start: 100m code ablation, 2 seeds"
for s in 0 1; do
  $PY -u cycles/cycle105_mix_sweep.py --run --size 100m --seed $s --only knowledge_c00,knowledge_c10,knowledge_c20 \
    "${STRICT[@]}" >> "$LOG" 2>&1
done
$PY cycles/cycle106_code.py --analyze > /dev/null 2>> "$LOG"
log "c106 done"
ping "Rion c106: code test finished" "25M and 100M done. Report: data/mix_domains/report_c106.md. Resuming c105 phase D."

# 4. resume Cycle 105 phase D
log "phase D start (100m, resumed after c106)"
$PY -u cycles/cycle105_mix_sweep.py --run --size 100m >> "$LOG" 2>&1
$PY cycles/cycle105_analyze.py > /dev/null 2>> "$LOG"
log "sweep finished"
ping "Rion mix sweep finished" "Cycle 105 phase D done too. Report: data/mix_domains/report.md"
