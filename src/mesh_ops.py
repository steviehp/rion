"""
mesh_ops.py -- typed, validated, reversible edits to the vault's context mesh.

The vault is a mesh: 223 scoped notes, 1402 live edges, one connected component.
Letting a 500M model write to it directly is how you corrupt it, because a wrong
edge becomes retrievable context that justifies the next wrong edge -- mesh bugs
are self-reinforcing in a way that a wrong one-off answer is not.

So the model PROPOSES and this module DISPOSES, mirroring the contract rion
already uses for tools (run_tool_loop overrides the model's <result> with the
real one). Four guards, in order of how much they matter:

1. CLOSED RELATION VOCABULARY. A fixed set is far easier for a small model to
   emit than free-form text, and makes validation total rather than heuristic.

2. RETRIEVAL GROUNDING. An edge is only accepted if BOTH endpoints appear in the
   chunks retrieved for that turn -- never from conversation history. This is
   the direct antidote to the Cycle-82 failure, where a Ferrari conversation
   contaminated an unrelated answer: Ferrari is not in the iPhone question's
   retrieval, so a Ferrari->Apple edge is rejected mechanically, with no
   judgement required from the model.

3. EXISTENCE + DUPLICATE CHECKS. Both notes must exist; re-adding an edge is a
   no-op rather than a duplicate line.

4. JOURNALLING. Every applied mutation is appended to a JSONL log, so `undo` is
   a replay of a recorded edit rather than the model reasoning about its own
   past mistakes -- which is the hardest possible version of the task and the
   one most likely to go wrong.

Edges are written as Obsidian/Dataview inline fields under a `## Relations`
heading, so they stay human-readable and remain ordinary [[wikilinks]] to the
existing indexer and to cycles/audit_vault.py's mesh analysis:

    ## Relations
    - founded_by :: [[Enzo-Ferrari]]

Self-contained and unit-testable: no torch, no model.
"""
import os
import re
import json
import datetime

# Deliberately small. Every entry is a relation the vault can actually support
# from note content; add one only alongside traces that teach it.
RELATIONS = {
    "founded_by", "headquartered_in", "competitor_of", "instance_of",
    "part_of", "created_by", "located_in", "succeeded_by", "relates_to",
}

RELATIONS_HEADING = "## Relations"
_EDGE_RE = re.compile(r"^-\s*([a-z_]+)\s*::\s*\[\[([^\]|]+)", re.M)


class MeshError(Exception):
    pass


class MeshOps:
    def __init__(self, vault="rion_memory", journal=None, skip_dirs=(".obsidian",)):
        self.vault = vault
        self.journal_path = journal or os.path.join(vault, "_mesh_journal.jsonl")
        self.skip_dirs = set(skip_dirs)
        self._index = None

    # -- note resolution -------------------------------------------------
    def _build_index(self):
        idx = {}
        for root, dirs, files in os.walk(self.vault):
            dirs[:] = [d for d in dirs if d not in self.skip_dirs]
            for fn in files:
                if fn.endswith(".md"):
                    idx.setdefault(fn[:-3].lower(), os.path.join(root, fn))
        return idx

    def resolve(self, name):
        """Note path for a wikilink target, or None. Case/dash tolerant."""
        if self._index is None:
            self._index = self._build_index()
        key = (name or "").strip().lower()
        return (self._index.get(key)
                or self._index.get(key.replace(" ", "-"))
                or self._index.get(key.replace("-", " ")))

    def invalidate(self):
        self._index = None

    # -- reading ---------------------------------------------------------
    def edges(self, note):
        """[(relation, target)] declared in a note's Relations block."""
        path = self.resolve(note)
        if not path:
            return []
        return _EDGE_RE.findall(open(path, encoding="utf-8", errors="ignore").read())

    # -- grounding -------------------------------------------------------
    @staticmethod
    def is_grounded(source, target, context):
        """Both endpoints must appear in the retrieved context for this turn.

        Conversation history is deliberately NOT accepted: co-occurring in a
        chat window is exactly the false signal that produced the Ferrari/iPhone
        contamination.
        """
        if not context:
            return False
        c = context.lower()
        def present(n):
            n = (n or "").lower()
            parts = [p for p in re.split(r"[-_\s]+", n) if len(p) > 3]
            return n in c or (bool(parts) and all(p in c for p in parts))
        return present(source) and present(target)

    # -- mutation --------------------------------------------------------
    def link(self, source, target, relation, context=None, require_grounding=True,
             dry_run=False):
        """Add `relation :: [[target]]` to source. Returns a result dict; never raises
        for ordinary rejections, so a dispatcher can report them back to the model."""
        rel = (relation or "").strip().lower()
        if rel not in RELATIONS:
            return self._reject("unknown_relation",
                                f"{rel!r} not in {sorted(RELATIONS)}")
        src_path = self.resolve(source)
        if not src_path:
            return self._reject("no_such_source", f"no note named {source!r}")
        if not self.resolve(target):
            return self._reject("no_such_target", f"no note named {target!r}")
        if require_grounding and not self.is_grounded(source, target, context):
            return self._reject("ungrounded",
                                "both endpoints must appear in the retrieved context")

        text = open(src_path, encoding="utf-8").read()
        if any(r == rel and t.strip().lower() == target.strip().lower()
               for r, t in _EDGE_RE.findall(text)):
            return {"ok": True, "applied": False, "reason": "already_linked",
                    "source": source, "target": target, "relation": rel}

        line = f"- {rel} :: [[{target}]]"
        if RELATIONS_HEADING in text:
            new = text.replace(RELATIONS_HEADING, RELATIONS_HEADING + "\n" + line, 1)
        else:
            new = text.rstrip("\n") + f"\n\n{RELATIONS_HEADING}\n{line}\n"
        if not dry_run:
            self._write(src_path, new)
            self._append_journal({"op": "link", "source": source, "target": target,
                                  "relation": rel, "path": src_path, "line": line})
        return {"ok": True, "applied": not dry_run, "source": source,
                "target": target, "relation": rel, "path": src_path}

    def unlink(self, source, target, relation, dry_run=False):
        rel = (relation or "").strip().lower()
        src_path = self.resolve(source)
        if not src_path:
            return self._reject("no_such_source", f"no note named {source!r}")
        text = open(src_path, encoding="utf-8").read()
        line_re = re.compile(
            rf"^-\s*{re.escape(rel)}\s*::\s*\[\[{re.escape(target)}(\|[^\]]*)?\]\]\s*$\n?",
            re.M | re.I)
        new, n = line_re.subn("", text)
        if not n:
            return self._reject("not_linked",
                                f"{source} has no {rel} edge to {target}")
        if not dry_run:
            self._write(src_path, new)
            self._append_journal({"op": "unlink", "source": source, "target": target,
                                  "relation": rel, "path": src_path})
        return {"ok": True, "applied": not dry_run, "removed": n,
                "source": source, "target": target, "relation": rel}

    def undo(self, n=1):
        """Revert the last n journalled mutations, newest first."""
        entries = self.read_journal()
        done = []
        for e in reversed(entries[-n:] if n else []):
            if e["op"] == "link":
                r = self.unlink(e["source"], e["target"], e["relation"])
            else:
                r = self.link(e["source"], e["target"], e["relation"],
                              require_grounding=False)
            done.append({"undid": e["op"], "result": r})
        if done:
            self._truncate_journal(len(done))
        return done

    # -- journal ---------------------------------------------------------
    def read_journal(self):
        if not os.path.exists(self.journal_path):
            return []
        out = []
        for line in open(self.journal_path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    def _append_journal(self, entry):
        entry["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
        os.makedirs(os.path.dirname(self.journal_path) or ".", exist_ok=True)
        with open(self.journal_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry) + "\n")

    def _truncate_journal(self, n):
        entries = self.read_journal()[:-n] if n else self.read_journal()
        with open(self.journal_path, "w", encoding="utf-8", newline="\n") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _write(path, text):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    @staticmethod
    def _reject(reason, detail):
        return {"ok": False, "applied": False, "reason": reason, "detail": detail}


# -- tool-call surface, matching rion's <tool name="x">arg</tool> convention ----

_CALL_RE = re.compile(r'<tool name="(link|unlink)">([^<]*)</tool>')


def parse_calls(text):
    """[(op, source, relation, target)] from model output. Arg form:
    source|relation|target -- pipe-separated, mirroring the calc tool's plain arg."""
    out = []
    for op, arg in _CALL_RE.findall(text or ""):
        parts = [p.strip() for p in arg.split("|")]
        if len(parts) == 3 and all(parts):
            out.append((op, parts[0], parts[1], parts[2]))
    return out


def dispatch(text, mesh, context=None, require_grounding=True, dry_run=False):
    """Run every mesh call found in `text`. Returns one result per call."""
    results = []
    for op, source, relation, target in parse_calls(text):
        if op == "link":
            r = mesh.link(source, target, relation, context=context,
                          require_grounding=require_grounding, dry_run=dry_run)
        else:
            r = mesh.unlink(source, target, relation, dry_run=dry_run)
        r["call"] = f"{op}({source}, {relation}, {target})"
        results.append(r)
    return results
