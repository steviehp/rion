#!/usr/bin/env bash
# Phone pings for the 4B healing run and the post-heal autopilot, through ntfy (gem #28).
# Reads only; sends one short message per event. Messages carry step/loss numbers, nothing personal.
#
#   topic: ~/.config/rion/ntfy_topic (one line, a long random name -- anyone who knows it can read it)
#   phone: install the ntfy app, subscribe to that topic on ntfy.sh
#   run:   systemctl --user start rion-heal-notify      (unit file: see docs/plans/HANDOFF.md)
#   test:  scripts/heal_notify.sh --test
#
# Events: healing finished / stopped, log stalled 25 min, NaN loss, every 25k steps (val loss),
# a post-heal step FAILED, post-heal all done (then it exits). State in ~/.local/state/rion/ so a
# restart never repeats a ping.
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
UNIT=${RION_HEAL_UNIT:-rion-heal-c92}
LOG=${RION_HEAL_LOG:-$R/checkpoints/rion-4b-heal-c92/train.log}
AUTO=$R/scratch/post_heal
SERVER=${RION_NTFY_SERVER:-https://ntfy.sh}
TOPIC=${RION_NTFY_TOPIC:-$(cat "$HOME/.config/rion/ntfy_topic" 2>/dev/null)}
STATE=$HOME/.local/state/rion/heal_notify
STALL_S=${STALL_S:-1500}
EVERY=${RION_NOTIFY_EVERY:-25000}
mkdir -p "$STATE"

ping() {   # ping <priority> <title> <message>
  [ -n "$TOPIC" ] || { echo "no ntfy topic set" >&2; return 1; }
  curl -fsS -m 15 -H "Title: $2" -H "Priority: $1" -H "Tags: rion" -d "$3" "$SERVER/$TOPIC" >/dev/null \
    && echo "[$(date -Is)] sent: $2 | $3"
}
once() {   # once <key> <priority> <title> <message>: send unless already sent
  [ -e "$STATE/$1" ] && return 0
  ping "$2" "$3" "$4" && touch "$STATE/$1"
}

if [ "${1:-}" = "--test" ]; then
  ping default "Rion test" "Phone pings work. Healing at step $(grep -oE '^Step [0-9]+' "$LOG" | tail -1 | cut -d' ' -f2)."
  exit $?
fi
[ -n "$TOPIC" ] || { echo "no ntfy topic: write one to ~/.config/rion/ntfy_topic" >&2; exit 1; }

while true; do
  step=$(grep -oE '^Step [0-9]+' "$LOG" 2>/dev/null | tail -1 | cut -d' ' -f2)
  val=$(grep -oE '^\[eval\] step [0-9]+ .* val [0-9.]+' "$LOG" 2>/dev/null | tail -1 | grep -oE 'val [0-9.]+$' | cut -d' ' -f2)

  # milestones: one ping per EVERY steps
  if [ -n "$step" ]; then
    m=$(( step / EVERY * EVERY ))
    [ "$m" -gt 0 ] && once "step_$m" low "Rion healing ${m} / 150k" "Step $step, val loss ${val:-?}."
  fi

  if ! systemctl --user is-active -q "$UNIT"; then
    if grep -q "^Done. Best val loss" "$LOG" 2>/dev/null; then
      once heal_done default "Rion healing finished" "$(grep '^Done. Best val loss' "$LOG" | tail -1). Post-heal autopilot takes over."
    else
      res=$(systemctl --user show "$UNIT" -p Result --value)
      once "heal_stopped_${step:-0}" high "Rion healing STOPPED" "Stopped at step ${step:-?} (result: ${res:-?}). Needs a look."
    fi
  else
    age=$(( $(date +%s) - $(stat -c %Y "$LOG" 2>/dev/null || date +%s) ))
    if [ "$age" -gt "$STALL_S" ]; then
      once "stall_${step:-0}" high "Rion healing stalled" "No log output for $((age / 60)) min at step ${step:-?}."
    fi
    if tail -n 30 "$LOG" | grep -qiE "Step [0-9]+ \| Loss: (nan|inf)"; then
      once "nan_${step:-0}" high "Rion healing NaN" "Loss went NaN/inf at step ${step:-?}."
    fi
  fi

  # post-heal autopilot
  if [ -f "$AUTO/autopilot.log" ]; then
    grep -n "FAILED" "$AUTO/autopilot.log" | while IFS=: read -r n line; do
      once "auto_fail_$n" high "Rion post-heal step failed" "$(echo "$line" | cut -c1-200)"
    done
  fi
  if [ -e "$AUTO/DONE" ]; then
    once auto_done default "Rion post-heal done" "All steps finished. Winner: $(cat "$AUTO/winner.txt" 2>/dev/null || echo '?')."
    exit 0
  fi
  sleep 60
done
