"""
cycle42_dynamic_dependency_graphs.py  --  Cycle 42: Dynamic Dependency Graphs on the C-Suite Board

Compares serial (hardcoded pipeline) vs. parallel (DAG-driven polling) multi-agent
coordination on a shared JSON blackboard. Measures execution latency and validates
correctness of concurrent task completion ordering.
"""

import os
import sys
import json
import time
import threading
import copy
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

# Force printing to flush immediately
import builtins
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)
sys.stdout.reconfigure(line_buffering=True)

# ---------------------------------------------------------------------------
# Simulated Task Durations (seconds) — representing real LLM inference latency
# ---------------------------------------------------------------------------
TASK_DURATIONS = {
    "task_cfo_search":   0.8,   # CFO: Memory retrieval from cold storage
    "task_cto_code":     1.5,   # CTO: Code generation (depends on CFO)
    "task_cmo_outline":  1.0,   # CMO: Draft outline (depends on CFO, parallel with CTO)
    "task_ceo_verify":   0.6,   # CEO: Layer A subprocess verification (depends on CTO)
    "task_cmo_final":    0.7,   # CMO: Final documentation (depends on outline + verify)
    "task_ceo_final":    0.3,   # CEO: Final wrap-up (depends on verify + cmo_final)
}

TASK_ROLES = {
    "task_cfo_search":   "CFO",
    "task_cto_code":     "CTO",
    "task_cmo_outline":  "CMO",
    "task_ceo_verify":   "CEO",
    "task_cmo_final":    "CMO",
    "task_ceo_final":    "CEO",
}

# DAG: task_id -> list of dependency task_ids
TASK_DEPENDENCIES = {
    "task_cfo_search":   [],
    "task_cto_code":     ["task_cfo_search"],
    "task_cmo_outline":  ["task_cfo_search"],
    "task_ceo_verify":   ["task_cto_code"],
    "task_cmo_final":    ["task_cmo_outline", "task_ceo_verify"],
    "task_ceo_final":    ["task_ceo_verify", "task_cmo_final"],
}

TASK_OUTPUTS = {
    "task_cfo_search":   "Cold memory: iterative Fibonacci recommended. O(N) complexity.",
    "task_cto_code":     "def fibonacci(n): seq=[0,1]; [seq.append(seq[-1]+seq[-2]) for _ in range(2,n+1)]; return seq",
    "task_cmo_outline":  "Doc Outline: 1.Overview 2.API Usage 3.Complexity Analysis 4.Examples",
    "task_ceo_verify":   "Layer A: PASSED. Output matches expected Fibonacci sequence.",
    "task_cmo_final":    "# Fibonacci Library\n## API: fibonacci(n)\n## Complexity: O(N) time, O(N) space",
    "task_ceo_final":    "STATUS: COMPLETED. All deliverables verified and documented.",
}

# ---------------------------------------------------------------------------
# Thread-Safe JSON Board with file locking
# ---------------------------------------------------------------------------
class ThreadSafeBoard:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {
            "project_goal": "Implement Fibonacci sequence, verify, document.",
            "board_state": "RUNNING",
            "tasks": {},
            "shared_variables": {},
            "execution_log": [],
        }
        # Initialize tasks
        for task_id in TASK_DEPENDENCIES:
            self.state["tasks"][task_id] = {
                "role": TASK_ROLES[task_id],
                "status": "PENDING",
                "dependencies": TASK_DEPENDENCIES[task_id],
                "output": None,
            }

    def get_task_status(self, task_id: str) -> str:
        with self.lock:
            return self.state["tasks"][task_id]["status"]

    def get_all_task_statuses(self) -> Dict[str, str]:
        with self.lock:
            return {tid: t["status"] for tid, t in self.state["tasks"].items()}

    def are_dependencies_met(self, task_id: str) -> bool:
        with self.lock:
            deps = self.state["tasks"][task_id]["dependencies"]
            return all(self.state["tasks"][d]["status"] == "COMPLETED" for d in deps)

    def try_claim_task(self, task_id: str) -> bool:
        """Atomically claim a PENDING task -> RUNNING. Returns True if successful."""
        with self.lock:
            if self.state["tasks"][task_id]["status"] == "PENDING":
                self.state["tasks"][task_id]["status"] = "RUNNING"
                return True
            return False

    def complete_task(self, task_id: str, output: str, timestamp: float):
        with self.lock:
            self.state["tasks"][task_id]["status"] = "COMPLETED"
            self.state["tasks"][task_id]["output"] = output
            self.state["shared_variables"][task_id] = output
            self.state["execution_log"].append({
                "task": task_id,
                "role": TASK_ROLES[task_id],
                "completed_at": timestamp,
            })

    def all_completed(self) -> bool:
        with self.lock:
            return all(t["status"] == "COMPLETED" for t in self.state["tasks"].values())

    def get_execution_log(self):
        with self.lock:
            return copy.deepcopy(self.state["execution_log"])

# ---------------------------------------------------------------------------
# Serial Execution (baseline)
# ---------------------------------------------------------------------------
def run_serial():
    """Execute tasks in topological order, one at a time."""
    # Topological order
    order = ["task_cfo_search", "task_cto_code", "task_cmo_outline",
             "task_ceo_verify", "task_cmo_final", "task_ceo_final"]

    timeline = []
    t0 = time.perf_counter()

    for task_id in order:
        start = time.perf_counter() - t0
        time.sleep(TASK_DURATIONS[task_id])
        end = time.perf_counter() - t0
        timeline.append({
            "task": task_id,
            "role": TASK_ROLES[task_id],
            "start": start,
            "end": end,
        })
        print(f"  [Serial] {TASK_ROLES[task_id]:>3} | {task_id:<20} | {start:.2f}s -> {end:.2f}s")

    total = time.perf_counter() - t0
    return total, timeline

# ---------------------------------------------------------------------------
# Parallel DAG Execution
# ---------------------------------------------------------------------------
def run_parallel():
    """Execute tasks using concurrent worker threads polling a shared board."""
    board = ThreadSafeBoard()
    timeline = []
    timeline_lock = threading.Lock()
    t0 = time.perf_counter()

    roles = ["CEO", "CFO", "CTO", "CMO"]
    stop_event = threading.Event()

    def worker(role: str):
        while not stop_event.is_set():
            # Find a task for this role that is PENDING and has all deps met
            claimed = False
            statuses = board.get_all_task_statuses()

            for task_id, status in statuses.items():
                if status != "PENDING":
                    continue
                if TASK_ROLES[task_id] != role:
                    continue
                if not board.are_dependencies_met(task_id):
                    continue
                # Try to atomically claim it
                if board.try_claim_task(task_id):
                    start = time.perf_counter() - t0
                    time.sleep(TASK_DURATIONS[task_id])
                    end = time.perf_counter() - t0
                    board.complete_task(task_id, TASK_OUTPUTS[task_id], end)
                    with timeline_lock:
                        timeline.append({
                            "task": task_id,
                            "role": role,
                            "start": start,
                            "end": end,
                        })
                    print(f"  [Parallel] {role:>3} | {task_id:<20} | {start:.2f}s -> {end:.2f}s")
                    claimed = True
                    break

            if not claimed:
                # Check if all done
                if board.all_completed():
                    break
                time.sleep(0.02)  # Poll interval

    threads = []
    for role in roles:
        t = threading.Thread(target=worker, args=(role,), daemon=True)
        threads.append(t)
        t.start()

    for t in threads:
        t.join(timeout=15)

    stop_event.set()
    total = time.perf_counter() - t0
    return total, timeline

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_timeline(serial_timeline, parallel_timeline, serial_total, parallel_total):
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'

    role_colors = {
        "CEO": "#29b6f6",
        "CFO": "#ffa726",
        "CTO": "#66bb6a",
        "CMO": "#ab47bc",
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    # --- Serial ---
    ax1.set_title(f"Serial Execution (Total: {serial_total:.2f}s)", fontsize=11, fontweight="bold", pad=8)
    ax1.grid(color='#2c2d38', linestyle='--', linewidth=0.5, axis='x')
    for i, entry in enumerate(serial_timeline):
        color = role_colors[entry["role"]]
        ax1.barh(i, entry["end"] - entry["start"], left=entry["start"],
                 color=color, edgecolor='#0d0e12', height=0.6)
        ax1.text(entry["start"] + 0.05, i, f'{entry["role"]}: {entry["task"].replace("task_", "")}',
                 va='center', fontsize=8, color='white', fontweight='bold')
    ax1.set_yticks([])
    ax1.set_ylabel("Tasks", fontsize=10)
    ax1.invert_yaxis()

    # --- Parallel ---
    ax2.set_title(f"Parallel DAG Execution (Total: {parallel_total:.2f}s)", fontsize=11, fontweight="bold", pad=8)
    ax2.grid(color='#2c2d38', linestyle='--', linewidth=0.5, axis='x')
    # Sort by start time
    parallel_sorted = sorted(parallel_timeline, key=lambda x: x["start"])
    for i, entry in enumerate(parallel_sorted):
        color = role_colors[entry["role"]]
        ax2.barh(i, entry["end"] - entry["start"], left=entry["start"],
                 color=color, edgecolor='#0d0e12', height=0.6)
        ax2.text(entry["start"] + 0.05, i, f'{entry["role"]}: {entry["task"].replace("task_", "")}',
                 va='center', fontsize=8, color='white', fontweight='bold')
    ax2.set_yticks([])
    ax2.set_ylabel("Tasks", fontsize=10)
    ax2.set_xlabel("Time (seconds)", fontsize=10, labelpad=8)
    ax2.invert_yaxis()

    speedup = serial_total / parallel_total if parallel_total > 0 else 0
    plt.suptitle(f"Cycle 42: Serial vs. Parallel DAG Coordination — {speedup:.2f}x Speedup",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()

    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle42_timeline.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    return plot_path, speedup

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  Cycle 42: Dynamic Dependency Graphs on the C-Suite Board")
    print("=" * 70)

    # 1. Serial baseline
    print("\n--- Serial Execution ---")
    serial_total, serial_timeline = run_serial()
    print(f"\n  Serial Total: {serial_total:.3f}s")

    # 2. Parallel DAG
    print("\n--- Parallel DAG Execution ---")
    parallel_total, parallel_timeline = run_parallel()
    print(f"\n  Parallel Total: {parallel_total:.3f}s")

    # 3. Validation: check that all tasks completed and ordering is correct
    parallel_sorted = sorted(parallel_timeline, key=lambda x: x["end"])
    task_end_times = {e["task"]: e["end"] for e in parallel_sorted}

    print("\n--- Dependency Ordering Validation ---")
    all_valid = True
    for task_id, deps in TASK_DEPENDENCIES.items():
        for dep in deps:
            if task_end_times.get(dep, 0) > task_end_times.get(task_id, float('inf')):
                print(f"  [FAIL] {task_id} completed before dependency {dep}!")
                all_valid = False
    if all_valid:
        print("  [PASS] All dependency orderings are correct.")

    # 4. Check for concurrency: did CTO and CMO run in parallel?
    cto_entry = next((e for e in parallel_timeline if e["task"] == "task_cto_code"), None)
    cmo_entry = next((e for e in parallel_timeline if e["task"] == "task_cmo_outline"), None)
    if cto_entry and cmo_entry:
        overlap = min(cto_entry["end"], cmo_entry["end"]) - max(cto_entry["start"], cmo_entry["start"])
        if overlap > 0:
            print(f"  [PASS] CTO and CMO ran concurrently with {overlap:.2f}s overlap.")
        else:
            print(f"  [WARN] CTO and CMO did NOT overlap (gap: {-overlap:.2f}s).")

    # 5. Plot
    plot_path, speedup = plot_timeline(serial_timeline, parallel_timeline, serial_total, parallel_total)

    # 6. Summary
    print(f"\n{'='*70}")
    print(f"  Cycle 42 Results:")
    print(f"  Serial Total:   {serial_total:.3f}s")
    print(f"  Parallel Total: {parallel_total:.3f}s")
    print(f"  Speedup:        {speedup:.2f}x")
    print(f"  Plot saved to:  {plot_path}")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
