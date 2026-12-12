#!/bin/bash
# Cycle 105 data-mix sweep, run on the Quadro T2000 ONLY (the PRO 2000 is healing the 4B).
# Phases, each resumable (finished runs are skipped):
#   A. 25M on the 8 designed mixes + the first 16 random ones      (~6 h)
#   B. 100M on the 8 designed mixes: does the ranking hold?         (~9 h)
#   C. 25M on the remaining random mixes                            (~6 h)
#   D. 100M on the random mixes                                     (~2 days on the T2000)
# After each phase: rewrite data/mix_domains/report.md and ping the phone (ntfy, like heal_notify.sh).
#
#   systemd-run --user --unit=rion-c105-sweep -p MemoryMax=5G -p WorkingDirectory=$PWD bash cycles/cycle105_run.sh
cd "$(dirname "$0")/.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
LOG=data/mix_domains/sweep.log
TOPIC=${RION_NTFY_TOPIC:-$(cat "$HOME/.config/rion/ntfy_topic" 2>/dev/null)}

ping() {
  [ -n "$TOPIC" ] && curl -fsS -m 15 -H "Title: $1" -H "Tags: rion" -d "$2" "https://ntfy.sh/$TOPIC" >/dev/null 2>&1
}
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

DESIGNED=$($PY -c "import json;print(','.join(m['id'] for m in json.load(open('data/mix_domains/mixes.json')) if m['kind']=='designed'))")
FIRST_R=$($PY -c "import json;print(','.join([m['id'] for m in json.load(open('data/mix_domains/mixes.json')) if m['kind']=='random'][:16]))")

phase() {  # phase <name> <size> <only-list or ''>
  log "phase $1 start ($2)"
  if [ -n "$3" ]; then $PY -u cycles/cycle105_mix_sweep.py --run --size "$2" --only "$3" >> "$LOG" 2>&1
  else $PY -u cycles/cycle105_mix_sweep.py --run --size "$2" >> "$LOG" 2>&1; fi
  rc=$?
  $PY cycles/cycle105_analyze.py > /dev/null 2>> "$LOG"
  n=$(grep -c "\"size\": \"$2\"" data/mix_domains/results.jsonl 2>/dev/null)
  log "phase $1 done rc=$rc ($n $2 runs so far)"
  ping "Rion mix sweep: phase $1 done" "$n $2 runs finished (rc=$rc). Report: data/mix_domains/report.md"
}

phase A 25m "$DESIGNED,$FIRST_R"
phase B 100m "$DESIGNED"
phase C 25m ""
phase D 100m ""
log "sweep finished"
ping "Rion mix sweep finished" "All 25M and 100M runs are done. Report: data/mix_domains/report.md"
