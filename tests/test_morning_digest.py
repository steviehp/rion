"""Morning summary (gem #33): scripts/morning_digest.py reads the heal log and works out an ETA."""
import importlib.util
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "morning_digest", Path(__file__).resolve().parent.parent / "scripts/morning_digest.py")
md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md)


def test_heal_line_and_eta(monkeypatch):
    log = Path(tempfile.mkdtemp()) / "train.log"
    log.write_text("Step 100000 | Loss: 2.6\n[eval] step 100000 | train 2.67 | val 2.7109 | val_ppl 15\n"
                   "[ckpt] new best (val 2.7108) -> best.pt\nStep 110000 | Loss: 2.6\n")
    monkeypatch.setattr(md, "HEAL_LOG", log)
    monkeypatch.setattr(md, "_active", lambda unit: True)
    state = {"heal": {"step": 100000, "t": 1_000_000.0}}
    line = md.heal(state, now=1_000_000.0 + 86400)              # 10k steps in a day -> 4 more days
    assert line.startswith("Healing 4B: step 110,000 of 150k (73%), val 2.711 (best 2.711)")
    assert "+10,000 steps since the last digest; done around" in line
    assert state["heal"]["step"] == 110000


def test_finished_and_stopped(monkeypatch):
    log = Path(tempfile.mkdtemp()) / "train.log"
    log.write_text("Step 5 | Loss: 3\n")
    monkeypatch.setattr(md, "HEAL_LOG", log)
    monkeypatch.setattr(md, "_active", lambda unit: False)
    assert md.heal({}, now=1.0).endswith("NOT RUNNING: needs a look.")
    log.write_text("Step 150000 | Loss: 2\nDone. Best val loss 2.61 at step 149500\n")
    assert md.heal({}, now=1.0) == "Healing 4B: finished. Done. Best val loss 2.61 at step 149500"
