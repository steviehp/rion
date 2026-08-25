"""
cycle52_coordinator_stress.py  --  Cycle 52: Coordinator Bottleneck at 12 Agents (Q3.1)

Question (Q3.1): As we scale from 4 to 12 agents, how do we prevent the parent
CEO model from becoming a communication bottleneck?

Extends the Cycle 42 DAG blackboard simulation and compares two coordination
topologies at 4 / 8 / 12 agents:

  A) CEO-ROUTED  : every completed task must be reviewed by the CEO before its
                   dependents unlock (CEO in the hot path -- the naive design).
  B) BLACKBOARD  : workers self-claim tasks whose dependencies are complete
                   (Cycle 42 design); the CEO only plans once and verifies the
                   final artifact.

Workload: layered random DAG, 3 layers x n_agents tasks, each task depends on
1-2 tasks from the previous layer. Task duration ~ U(50, 120) ms; CEO review
40 ms each (simulated LLM latencies, scaled down -- ratios are what matter).

Metrics per config: makespan, CEO busy fraction, mean dependent unlock delay.

Run:  python cycles/cycle52_coordinator_stress.py
Outputs: data/cycle52_coordinator_stress_results.json
"""

import os
import json
import time
import threading
import random

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LAYERS = 3
TASK_MIN, TASK_MAX = 0.05, 0.12
CEO_REVIEW = 0.04
POLL = 0.005


def make_dag(n_agents, rng):
    """Layered DAG: tasks[layer][i] depends on 1-2 tasks of layer-1."""
    tasks = {}
    for layer in range(LAYERS):
        for i in range(n_agents):
            tid = f"L{layer}T{i}"
            if layer == 0:
                deps = []
            else:
                prev = [f"L{layer-1}T{j}" for j in range(n_agents)]
                deps = rng.sample(prev, k=rng.randint(1, 2))
            tasks[tid] = {"deps": deps, "dur": rng.uniform(TASK_MIN, TASK_MAX)}
    return tasks


def simulate(tasks, n_agents, ceo_routed):
    lock = threading.Lock()
    done = set()          # completed (and reviewed, in routed mode) task ids
    finished = set()      # completed by worker, pending review (routed mode)
    claimed = set()
    review_q = []
    ceo_busy = [0.0]
    unlock_delay = []     # completion -> dependents-unlockable delay
    complete_time = {}
    t0 = time.time()
    n_tasks = len(tasks)

    def deps_met(tid):
        return all(d in done for d in tasks[tid]["deps"])

    def worker():
        while True:
            with lock:
                if len(done) == n_tasks:
                    return
                ready = [t for t in tasks
                         if t not in claimed and t not in done and deps_met(t)]
                tid = ready[0] if ready else None
                if tid:
                    claimed.add(tid)
            if tid is None:
                time.sleep(POLL)
                continue
            time.sleep(tasks[tid]["dur"])  # simulated inference
            with lock:
                complete_time[tid] = time.time()
                if ceo_routed:
                    finished.add(tid)
                    review_q.append(tid)
                else:
                    done.add(tid)
                    unlock_delay.append(0.0)

    def ceo():
        """Routed mode: sequential reviewer. Blackboard mode: final check only."""
        while True:
            with lock:
                if len(done) == n_tasks:
                    return
                tid = review_q.pop(0) if review_q else None
            if tid is None:
                time.sleep(POLL)
                continue
            time.sleep(CEO_REVIEW)         # simulated CEO review inference
            ceo_busy[0] += CEO_REVIEW
            with lock:
                done.add(tid)
                unlock_delay.append(time.time() - complete_time[tid])

    threads = [threading.Thread(target=worker) for _ in range(n_agents)]
    if ceo_routed:
        threads.append(threading.Thread(target=ceo))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    makespan = time.time() - t0
    if not ceo_routed:
        ceo_busy[0] = CEO_REVIEW  # single final verification
    return {
        "makespan_s": round(makespan, 3),
        "ceo_busy_s": round(ceo_busy[0], 3),
        "ceo_busy_frac": round(ceo_busy[0] / makespan, 3),
        "mean_unlock_delay_s": round(sum(unlock_delay) / len(unlock_delay), 4)
        if unlock_delay else 0.0,
    }


def main():
    results = {}
    for n_agents in (4, 8, 12):
        rng = random.Random(42)
        tasks = make_dag(n_agents, rng)
        for mode, routed in (("ceo_routed", True), ("blackboard", False)):
            r = simulate(tasks, n_agents, routed)
            results[f"{n_agents}agents|{mode}"] = r
            print(f"{n_agents:>2} agents | {mode:<10} | makespan {r['makespan_s']:.3f}s"
                  f" | CEO busy {r['ceo_busy_frac']*100:4.1f} percent"
                  f" | unlock delay {r['mean_unlock_delay_s']*1000:6.1f} ms",
                  flush=True)

    out = os.path.join(HERE, "data", "cycle52_coordinator_stress_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out}")

    print("\nSpeedup of blackboard over CEO-routed:")
    for n in (4, 8, 12):
        a = results[f"{n}agents|ceo_routed"]["makespan_s"]
        b = results[f"{n}agents|blackboard"]["makespan_s"]
        print(f"  {n} agents: {a/b:.2f}x")


if __name__ == "__main__":
    main()
