#!/usr/bin/env python3
"""morning_digest.py -- one short summary pushed to the phone every morning (gem #33, the digest half).

What it reads (files only; nothing is sent but the summary itself, and it has no note text or questions in it):
  - the 4B heal log: step, val loss, and an ETA from the step rate since the last digest
  - the post-heal autopilot's progress, once healing is done
  - the data-mix tests (Cycle 105/106): runs finished and which phase is running
  - yesterday: memory cards saved, answers logged for rating
  - the dream pass (gem #20): cards, and things in the notes that don't add up

  python scripts/morning_digest.py            # print it
  python scripts/morning_digest.py --send     # print and push to ntfy (topic: ~/.config/rion/ntfy_topic)

Timer (installed in ~/.config/systemd/user/, 08:30 daily; Persistent=true sends a missed one at the next boot):
  rion-morning.service:  ExecStart=<repo>/.venv/bin/python <repo>/scripts/morning_digest.py --send
  rion-morning.timer:    OnCalendar=*-*-* 08:30:00, Persistent=true
  turn off:              systemctl --user disable --now rion-morning.timer
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

R = Path(__file__).resolve().parent.parent
HEAL_UNIT = os.environ.get("RION_HEAL_UNIT", "rion-heal-c92")
HEAL_LOG = Path(os.environ.get("RION_HEAL_LOG", R / "checkpoints/rion-4b-heal-c92/train.log"))
HEAL_STEPS = 150_000
STATE = Path.home() / ".local/state/rion/morning_digest.json"
SERVER = os.environ.get("RION_NTFY_SERVER", "https://ntfy.sh")


def _active(unit: str) -> bool:
    try:
        return subprocess.run(["systemctl", "--user", "is-active", "-q", unit], timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _tail(path: Path, n: int = 400_000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(max(0, path.stat().st_size - n))
            return f.read().decode("utf-8", "ignore")
    except OSError:
        return ""


def heal(state: dict, now: float) -> str | None:
    text = _tail(HEAL_LOG)
    if not text:
        return None
    steps = re.findall(r"^Step (\d+)", text, re.M)
    vals = re.findall(r"^\[eval\] step \d+ .*?\bval ([0-9.]+)", text, re.M)
    best = re.findall(r"new best \(val ([0-9.]+)\)", text)
    done = re.search(r"^Done\. Best val loss.*$", text, re.M)
    if done:
        return f"Healing 4B: finished. {done.group(0)}"
    if not steps:
        return None
    step = int(steps[-1])
    line = f"Healing 4B: step {step:,} of {HEAL_STEPS // 1000}k ({100 * step / HEAL_STEPS:.0f}%)"
    if vals:
        line += f", val {float(vals[-1]):.3f}" + (f" (best {float(best[-1]):.3f})" if best else "")
    prev = state.get("heal")
    if prev and prev["step"] < step and now > prev["t"]:
        rate = (step - prev["step"]) / (now - prev["t"])            # steps per second since the last digest
        eta = datetime.fromtimestamp(now + (HEAL_STEPS - step) / rate)
        line += f". +{step - prev['step']:,} steps since the last digest; done around {eta:%a %b %-d, %-I %p}"
    if not _active(HEAL_UNIT):
        line += ". NOT RUNNING: needs a look"
    state["heal"] = {"step": step, "t": now}
    return line + "."


def post_heal() -> str | None:
    """Only once healing is over: until then the autopilot just waits, and saying so every day is noise."""
    log = R / "scratch/post_heal/autopilot.log"
    if _active(HEAL_UNIT) or not log.exists():
        return None
    last = [l for l in _tail(log, 20_000).splitlines() if l.strip()]
    state = "running" if _active("rion-post-heal") else "stopped"
    return f"Post-heal autopilot: {state}" + (f"; last: {last[-1].strip()[:160]}" if last else "") + "."


def mix_tests() -> str | None:
    d = R / "data/mix_domains"
    if not d.exists():
        return None

    def count(name):
        try:
            return sum(1 for _ in open(d / name))
        except OSError:
            return 0
    c105, c106 = count("results.jsonl"), count("results_c106.jsonl")
    log = _tail(d / "sweep.log", 200_000)
    phases = re.findall(r"^\[[^\]]+\] (phase \w+ start[^\n]*|c106 start[^\n]*|c106 done|sweep finished)", log, re.M)
    running = _active("rion-c106-code") or _active("rion-c105-sweep")
    now = phases[-1] if phases else "?"
    state = "running: " + now if running else "stopped (last: " + now + ")"
    line = f"Mix tests: Cycle 105 {c105} runs, Cycle 106 (code) {c106}/36 runs; {state}"
    if (d / "report_c106.md").exists() and c106:
        verdicts = re.findall(r"\| (\d+)% \| \d+ \|.*\| ([+-][0-9.]+) ± [0-9.]+ \*\*(better|worse)\*\* \|",
                              (d / "report_c106.md").read_text())
        if verdicts:
            line += "; so far: " + ", ".join(f"{c}% code {v}" for c, _d, v in verdicts[:4])
    return line + "."


def yesterday(day: date) -> str | None:
    y = day - timedelta(days=1)
    cards = 0
    folder = R / "rion_memory/Remembered"
    for p in folder.glob("*.md") if folder.exists() else []:
        if re.search(rf"^since: {y.isoformat()}", p.read_text(encoding="utf-8", errors="ignore"), re.M):
            cards += 1
    answers = rated = 0
    tf = R / f"data/traces/{y:%Y-%m}.jsonl"
    if tf.exists():
        for line in open(tf, encoding="utf-8"):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not str(rec.get("ts", "")).startswith(y.isoformat()):
                continue
            if "rating" in rec:
                rated += 1
            else:
                answers += 1
    if not (cards or answers):
        return None
    bits = []
    if cards:
        bits.append(f"{cards} new memory card{'s' if cards != 1 else ''}")
    if answers:
        bits.append(f"{answers} answers logged ({rated} rated)")
    return "Yesterday: " + ", ".join(bits) + "."


def dreams() -> str | None:
    try:
        st = json.loads((R / "data/dreams_state.json").read_text())
    except (OSError, ValueError):
        return None
    line = f"Dreams: {st['cards']} many-note answer cards"
    if st.get("mismatches"):
        # counts only, like lessons(): the push goes through ntfy, so no note text leaves the machine
        n = st["mismatches"]
        line += (f"; {n} thing{'s' if n != 1 else ''} in your notes {'don' if n != 1 else 'doesn'}'t add up "
                 f"(see data/dreams_report.md)")
    return line + "."


def lessons() -> str | None:
    """How many tips Settings -> Data -> Lessons has (gem #31). Counts only: the push goes through
    ntfy, so no question text or topic names leave the machine."""
    try:
        if str(R) not in sys.path:
            sys.path.insert(0, str(R))
        from src import lessons as ls
        r = ls.load(30)
    except Exception:                       # noqa: BLE001  the digest must still go out
        return None
    if r["turns"] < ls.MIN_TURNS or not r["tips"]:
        return None
    n, gaps = len(r["tips"]), len(r["gaps"])
    line = f"Lessons: {n} tip{'s' if n != 1 else ''} from your last {r['turns']} chats"
    if gaps:
        line += f", {gaps} topic{'s' if gaps != 1 else ''} your notes keep missing"
    return line + " (Settings → Data)."


def build(day: date | None = None, now: float | None = None, state: dict | None = None) -> str:
    day, now = day or date.today(), now or time.time()
    state = {} if state is None else state
    parts = [p for p in (heal(state, now), post_heal(), mix_tests(), yesterday(day), dreams(), lessons()) if p]
    return f"{day:%a %b %-d}\n" + ("\n".join(f"• {p}" for p in parts) if parts else "• Nothing to report.")


def send(text: str) -> bool:
    try:
        topic = (os.environ.get("RION_NTFY_TOPIC")
                 or (Path.home() / ".config/rion/ntfy_topic").read_text().strip())
    except OSError:
        print("no ntfy topic: write one to ~/.config/rion/ntfy_topic", file=sys.stderr)
        return False
    req = urllib.request.Request(f"{SERVER}/{topic}", data=text[:3900].encode("utf-8"),
                                 headers={"Title": "Rion morning", "Tags": "rion,sunrise", "Priority": "low"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return 200 <= r.status < 300
    except OSError as e:                      # offline at 08:30: say so, and keep the last state for the ETA
        print(f"couldn't reach {SERVER}: {getattr(e, 'reason', e)}", file=sys.stderr)
        return False


def main() -> int:
    try:
        state = json.loads(STATE.read_text())
    except (OSError, ValueError):
        state = {}
    text = build(state=state)
    print(text)
    if "--send" in sys.argv:
        ok = send(text)
        print("sent" if ok else "send failed")
        if ok:                                    # the ETA compares against the last SENT digest
            STATE.parent.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps(state))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
