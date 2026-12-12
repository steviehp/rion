"""
run.py -- one-command launcher: tokenize + train with a live progress bar.

Wraps cycles/train_1b.py as a subprocess, forwards your flags, and renders a
dependency-free progress bar (step, loss, PPL, tok/s, ETA). Tokenization shows
as a setup phase; the bar kicks in once training starts.

Examples:
    python run.py                       # phase 1 (125M), auto-pins the Blackwell
    python run.py --phase 1 --gpu blackwell
    python run.py --phase 2 --resume checkpoints/rion-125m/ckpt_step5000.pt

All args are passed straight through to cycles/train_1b.py.
"""

import os
import re
import sys
import time
import subprocess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
TRAIN = os.path.join(HERE, "cycles", "train_1b.py")

STEP_RE = re.compile(
    r"Step\s+(\d+)\s+\|\s+Loss:\s+([\d.]+)\s+\|\s+PPL:\s+([\d.]+).*?([\d,]+)\s+tok/s"
)
MAXSTEP_RE = re.compile(r"Max steps:\s+([\d,]+)")


def _fmt_eta(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def _bar(frac, width=28):
    fill = int(frac * width)
    return "[" + "#" * fill + "-" * (width - fill) + "]"


def main():
    args = sys.argv[1:]
    if not any(a == "--phase" or a.startswith("--phase=") for a in args):
        args = ["--phase", "1"] + args

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [sys.executable, "-u", TRAIN, *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env,
    )

    max_steps = None
    start_step = None
    t_start = None
    bar_active = False

    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            m_max = MAXSTEP_RE.search(line)
            if m_max:
                max_steps = int(m_max.group(1).replace(",", ""))

            m = STEP_RE.search(line)
            if m and max_steps:
                step = int(m.group(1))
                loss, ppl, toks = m.group(2), m.group(3), m.group(4)
                if t_start is None:
                    t_start, start_step = time.time(), step
                elapsed = time.time() - t_start
                done = step - start_step
                rate = done / elapsed if elapsed > 0 else 0  # steps/sec
                eta = (max_steps - step) / rate if rate > 0 else 0
                frac = step / max_steps
                sys.stdout.write(
                    f"\r{_bar(frac)} {frac*100:5.1f}%  "
                    f"step {step:,}/{max_steps:,}  "
                    f"loss {loss}  ppl {ppl}  {toks} tok/s  ETA {_fmt_eta(eta)}   "
                )
                sys.stdout.flush()
                bar_active = True
            else:
                # any non-step line (setup, eval, generation samples): print cleanly
                if bar_active:
                    sys.stdout.write("\n")
                    bar_active = False
                print(line)
    except KeyboardInterrupt:
        proc.terminate()
        print("\n[run] interrupted — child terminated.")
        return 130

    proc.wait()
    if bar_active:
        sys.stdout.write("\n")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
