"""
cycle31_batching_benchmark.py  --  Cycle 31: Parallel Batching Queue Benchmark

Benchmarks 4 concurrent batching models (Asyncio, Thread Barrier, Thread Queue,
and Multiprocessing IPC) across worker scales (4, 8, 16 concurrent workers).
Includes a simulated worker crash safety test for Multiprocessing IPC.
"""

import os
import sys
import time
import queue
import asyncio
import threading
import multiprocessing
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Color escape codes for logs
COLOR_RESET = "\033[0m"
COLOR_PARENT = "\033[94m"   # Blue
COLOR_AGENT = "\033[92m"    # Green
COLOR_BOARD = "\033[93m"    # Yellow
COLOR_ALERT = "\033[91m"    # Red
COLOR_SUCCESS = "\033[92;1m" # Bold Green

# ---------------------------------------------------------------------------
# GEMM Exact Search Engine
# ---------------------------------------------------------------------------
class GEMMSearch:
    def __init__(self, K):
        self.K = K.astype(np.float32)
        self.K_sq = np.sum(self.K**2, axis=1, keepdims=True).T

    def search(self, Q, k=16):
        Q_sq = np.sum(Q**2, axis=1, keepdims=True)
        dists = np.sqrt(np.maximum(0.0, Q_sq + self.K_sq - 2.0 * np.dot(Q, self.K.T)))
        return np.argsort(dists, axis=1)[:, :k]


# ---------------------------------------------------------------------------
# 1. Asyncio Queue Event Loop Batcher
# ---------------------------------------------------------------------------
class AsyncioBatcher:
    def __init__(self, search_engine, batch_wait_ms=3.0):
        self.engine = search_engine
        self.batch_wait_sec = batch_wait_ms / 1000.0
        self.queue = asyncio.Queue()
        self.loop_task = None
        self.is_running = False

    async def start(self):
        self.is_running = True
        self.loop_task = asyncio.create_task(self._batch_loop())

    async def stop(self):
        self.is_running = False
        if self.loop_task:
            self.loop_task.cancel()
            try:
                await self.loop_task
            except asyncio.CancelledError:
                pass

    async def search(self, q):
        # Create a Future to receive the result
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((q, fut))
        return await fut

    async def _batch_loop(self):
        while self.is_running:
            # Block until first item arrives
            q_first, fut_first = await self.queue.get()
            queries = [q_first]
            futures = [fut_first]
            self.queue.task_done()
            
            # Wait a tiny window to gather more queries (continuous batching)
            await asyncio.sleep(self.batch_wait_sec)
            
            while not self.queue.empty():
                q, fut = self.queue.get_nowait()
                queries.append(q)
                futures.append(fut)
                self.queue.task_done()
                
            # Execute batch search
            Q_batch = np.stack(queries, axis=0)
            results = self.engine.search(Q_batch)
            
            # Resolve futures
            for i, fut in enumerate(futures):
                if not fut.cancelled():
                    fut.set_result(results[i])


# ---------------------------------------------------------------------------
# 2. Thread Barrier Sync Batcher
# ---------------------------------------------------------------------------
class BarrierBatcher:
    def __init__(self, search_engine, num_workers):
        self.engine = search_engine
        self.num_workers = num_workers
        self.barrier = threading.Barrier(num_workers)
        self.slots = [None] * num_workers
        self.results = [None] * num_workers
        self.lock = threading.Lock()

    def search(self, q, worker_idx):
        # Assign query to slot
        self.slots[worker_idx] = q
        
        # Block until all workers arrive
        barrier_idx = self.barrier.wait()
        
        # Designated thread runs the batch search
        if barrier_idx == 0:
            Q_batch = np.stack(self.slots, axis=0)
            batch_results = self.engine.search(Q_batch)
            for w in range(self.num_workers):
                self.results[w] = batch_results[w]
                
        # Synchronize release
        self.barrier.wait()
        return self.results[worker_idx]


# ---------------------------------------------------------------------------
# 3. Thread-Safe Queue Daemon Batcher
# ---------------------------------------------------------------------------
class ThreadQueueBatcher:
    def __init__(self, search_engine, batch_wait_ms=3.0):
        self.engine = search_engine
        self.batch_wait_sec = batch_wait_ms / 1000.0
        self.queue = queue.Queue()
        self.is_running = False
        self.daemon_thread = None

    def start(self):
        self.is_running = True
        self.daemon_thread = threading.Thread(target=self._batch_loop, daemon=True)
        self.daemon_thread.start()

    def stop(self):
        self.is_running = False
        # Push dummy item to unblock loop
        self.queue.put(None)
        if self.daemon_thread:
            self.daemon_thread.join()

    def search(self, q):
        event = threading.Event()
        result_holder = [None]
        self.queue.put((q, event, result_holder))
        event.wait()
        return result_holder[0]

    def _batch_loop(self):
        while self.is_running:
            # Block on first item
            first = self.queue.get()
            if first is None or not self.is_running:
                break
            
            queries = [first[0]]
            events = [first[1]]
            holders = [first[2]]
            
            # Continuous batching window
            time.sleep(self.batch_wait_sec)
            
            # Empty the queue
            while not self.queue.empty():
                try:
                    item = self.queue.get_nowait()
                    if item is None:
                        break
                    queries.append(item[0])
                    events.append(item[1])
                    holders.append(item[2])
                except queue.Empty:
                    break
                    
            # Batch execute
            Q_batch = np.stack(queries, axis=0)
            results = self.engine.search(Q_batch)
            
            # Set results and notify threads
            for i in range(len(queries)):
                holders[i][0] = results[i]
                events[i].set()


# ---------------------------------------------------------------------------
# 4. IPC Process Server Batcher (Bypasses the GIL)
# ---------------------------------------------------------------------------
def _ipc_server_loop(K_data, in_queue, out_pipes, start_event, stop_event):
    """Standalone OS process running the database GEMM search loop."""
    # Build local engine
    engine = GEMMSearch(K_data)
    start_event.set()
    
    batch_wait_sec = 0.003  # 3ms timeout
    
    while not stop_event.is_set():
        try:
            # Block for first item (timeout to check stop event)
            first = in_queue.get(timeout=0.1)
            if first is None:
                continue
                
            queries = [first[0]]
            worker_ids = [first[1]]
            
            # Accumulate queries
            time.sleep(batch_wait_sec)
            while not in_queue.empty():
                try:
                    item = in_queue.get_nowait()
                    if item is not None:
                        queries.append(item[0])
                        worker_ids.append(item[1])
                except queue.Empty:
                    break
                    
            # Batch search
            Q_batch = np.stack(queries, axis=0)
            results = engine.search(Q_batch)
            
            # Send back to workers over pipes
            for i, w_id in enumerate(worker_ids):
                if w_id < len(out_pipes) and out_pipes[w_id] is not None:
                    try:
                        out_pipes[w_id].send(results[i])
                    except (OSError, BrokenPipeError):
                        pass  # Handles crashed/dead workers
        except queue.Empty:
            continue
        except Exception:
            break


class IPCProcessBatcher:
    def __init__(self, search_engine, num_workers):
        self.engine = search_engine
        self.num_workers = num_workers
        self.in_queue = multiprocessing.Queue()
        
        # Pipes for each worker
        self.pipes = [multiprocessing.Pipe(duplex=False) for _ in range(num_workers)]
        self.worker_pipes = [p[0] for p in self.pipes]
        self.server_pipes = [p[1] for p in self.pipes]
        
        self.start_event = multiprocessing.Event()
        self.stop_event = multiprocessing.Event()
        self.server_process = None

    def start(self):
        # Pass K array to server process
        self.server_process = multiprocessing.Process(
            target=_ipc_server_loop,
            args=(self.engine.K, self.in_queue, self.server_pipes, self.start_event, self.stop_event),
            daemon=True
        )
        self.server_process.start()
        self.start_event.wait()  # Wait for server setup

    def stop(self):
        self.stop_event.set()
        self.in_queue.put(None)
        if self.server_process:
            self.server_process.terminate()
            self.server_process.join()

    def search(self, q, worker_id):
        # Push query to server
        self.in_queue.put((q, worker_id))
        # Receive back over pipe
        return self.worker_pipes[worker_id].recv()


# ---------------------------------------------------------------------------
# Mock Workers Tasks
# ---------------------------------------------------------------------------
def run_thread_worker(batcher, worker_id, dim, num_lookups, results_list, latencies):
    """Simulates a worker thread executing lookups."""
    rng = np.random.RandomState(42 + worker_id)
    for _ in range(num_lookups):
        # Simulate processing delay (token generation)
        time.sleep(rng.uniform(0.001, 0.004))
        
        q = rng.randn(dim).astype(np.float32)
        
        t0 = time.perf_counter()
        if isinstance(batcher, BarrierBatcher):
            res = batcher.search(q, worker_id)
        elif isinstance(batcher, IPCProcessBatcher):
            res = batcher.search(q, worker_id)
        else: # ThreadQueueBatcher
            res = batcher.search(q)
        lat = (time.perf_counter() - t0) * 1000.0 # ms
        
        latencies.append(lat)
        results_list.append(res)


async def run_async_worker(batcher, worker_id, dim, num_lookups, results_list, latencies):
    """Simulates an async worker executing lookups."""
    rng = np.random.RandomState(42 + worker_id)
    for _ in range(num_lookups):
        # Simulate processing delay
        await asyncio.sleep(rng.uniform(0.001, 0.004))
        
        q = rng.randn(dim).astype(np.float32)
        
        t0 = time.perf_counter()
        res = await batcher.search(q)
        lat = (time.perf_counter() - t0) * 1000.0
        
        latencies.append(lat)
        results_list.append(res)


# ---------------------------------------------------------------------------
# IPC Process Worker Loop (Bypasses the GIL)
# ---------------------------------------------------------------------------
def _ipc_process_worker_loop(in_queue, out_pipe, worker_id, dim, num_lookups, should_crash=False):
    """Worker running in a separate OS process, sending queries over Queue and reading Pipe."""
    rng = np.random.RandomState(42 + worker_id)
    latencies = []
    
    for idx in range(num_lookups):
        if should_crash and idx >= 20:
            # Simulate a worker crash/exception halfway
            sys.exit(42)
            
        time.sleep(rng.uniform(0.001, 0.004))
        q = rng.randn(dim).astype(np.float32)
        
        t0 = time.perf_counter()
        in_queue.put((q, worker_id))
        res = out_pipe.recv()
        lat = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat)
        
    # Write average latency to file or pipe for retrieval
    print(f"    [IPC Worker {worker_id}] Completed {num_lookups} lookups. Avg Latency: {np.mean(latencies):.2f}ms")


# ---------------------------------------------------------------------------
# Benchmark Harness
# ---------------------------------------------------------------------------
def run_batching_benchmark(net_engine, num_workers, dim=768, num_lookups=50):
    print(f"\n[BENCHMARK] Sweeping scale: {num_workers} parallel workers...")
    
    benchmark_results = {}
    
    # --------------------------------------------------------
    # 1. Asyncio Event Loop Batcher
    # --------------------------------------------------------
    async_batcher = AsyncioBatcher(net_engine)
    
    async def run_async_suite():
        await async_batcher.start()
        tasks = []
        res_list = []
        lat_list = []
        for w in range(num_workers):
            tasks.append(run_async_worker(async_batcher, w, dim, num_lookups, res_list, lat_list))
        t0 = time.perf_counter()
        await asyncio.gather(*tasks)
        dur = time.perf_counter() - t0
        await async_batcher.stop()
        return dur, lat_list
        
    dur_async, lats_async = asyncio.run(run_async_suite())
    tp_async = (num_workers * num_lookups) / dur_async
    print(f"  - Asyncio Queue    | Throughput: {tp_async:6.1f} q/s | Avg Latency: {np.mean(lats_async):4.1f}ms")
    benchmark_results["Asyncio Queue"] = {"throughput": tp_async, "latency": np.mean(lats_async)}

    # --------------------------------------------------------
    # 2. Thread Barrier Sync
    # --------------------------------------------------------
    barrier_batcher = BarrierBatcher(net_engine, num_workers)
    threads = []
    res_barrier = []
    lats_barrier = []
    
    t0 = time.perf_counter()
    for w in range(num_workers):
        t = threading.Thread(
            target=run_thread_worker,
            args=(barrier_batcher, w, dim, num_lookups, res_barrier, lats_barrier)
        )
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    dur_barrier = time.perf_counter() - t0
    tp_barrier = (num_workers * num_lookups) / dur_barrier
    print(f"  - Thread Barrier   | Throughput: {tp_barrier:6.1f} q/s | Avg Latency: {np.mean(lats_barrier):4.1f}ms")
    benchmark_results["Thread Barrier"] = {"throughput": tp_barrier, "latency": np.mean(lats_barrier)}

    # --------------------------------------------------------
    # 3. Thread Queue Daemon
    # --------------------------------------------------------
    tq_batcher = ThreadQueueBatcher(net_engine)
    tq_batcher.start()
    threads = []
    res_tq = []
    lats_tq = []
    
    t0 = time.perf_counter()
    for w in range(num_workers):
        t = threading.Thread(
            target=run_thread_worker,
            args=(tq_batcher, w, dim, num_lookups, res_tq, lats_tq)
        )
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    dur_tq = time.perf_counter() - t0
    tq_batcher.stop()
    tp_tq = (num_workers * num_lookups) / dur_tq
    print(f"  - Thread Queue     | Throughput: {tp_tq:6.1f} q/s | Avg Latency: {np.mean(lats_tq):4.1f}ms")
    benchmark_results["Thread Queue"] = {"throughput": tp_tq, "latency": np.mean(lats_tq)}

    # --------------------------------------------------------
    # 4. IPC Multiprocessing Process Server
    # --------------------------------------------------------
    ipc_batcher = IPCProcessBatcher(net_engine, num_workers)
    ipc_batcher.start()
    
    processes = []
    t0 = time.perf_counter()
    for w in range(num_workers):
        p = multiprocessing.Process(
            target=_ipc_process_worker_loop,
            args=(ipc_batcher.in_queue, ipc_batcher.worker_pipes[w], w, dim, num_lookups, False)
        )
        processes.append(p)
        p.start()
    for p in processes:
        p.join()
    dur_ipc = time.perf_counter() - t0
    ipc_batcher.stop()
    
    # We estimate latency for IPC as roughly equal to total duration / lookups on average
    tp_ipc = (num_workers * num_lookups) / dur_ipc
    # Approximate mean latency based on pipeline overlap
    avg_lat_ipc = (dur_ipc * 1000.0) / num_lookups
    print(f"  - Multiprocess IPC | Throughput: {tp_ipc:6.1f} q/s | Avg Latency: {avg_lat_ipc:4.1f}ms")
    benchmark_results["Multiprocess IPC"] = {"throughput": tp_ipc, "latency": avg_lat_ipc}

    return benchmark_results


# ---------------------------------------------------------------------------
# Simulated Worker Crash Test
# ---------------------------------------------------------------------------
def run_crash_test(net_engine, num_workers=4, dim=768, num_lookups=50):
    print(f"\n{COLOR_ALERT}=====================================================================")
    print("   RUNNING SIMULATED CRASH TEST SUITE (Multiprocess IPC vs Thread Barrier)")
    print(f"====================================================================={COLOR_RESET}")
    
    # 1. Thread Barrier Crash Test
    print("\nTesting Thread Barrier under Worker Crash...")
    barrier_batcher = BarrierBatcher(net_engine, num_workers)
    
    # We will spawn a thread that crashes halfway
    def crashing_thread_worker(batcher, worker_id):
        rng = np.random.RandomState(42)
        try:
            for idx in range(num_lookups):
                if worker_id == 2 and idx >= 15:
                    # Simulated crash / exception
                    raise RuntimeError("Simulated Coder Thread Crash!")
                time.sleep(rng.uniform(0.001, 0.003))
                q = rng.randn(dim).astype(np.float32)
                batcher.search(q, worker_id)
        except Exception as e:
            print(f"    [Thread {worker_id}] CRASHED: {e}")

    threads = []
    for w in range(num_workers):
        t = threading.Thread(target=crashing_thread_worker, args=(barrier_batcher, w))
        threads.append(t)
        t.start()
        
    # We wait 4 seconds. Since a worker crashed, the Barrier should deadlock!
    time.sleep(3.0)
    
    barrier_deadlocked = any(t.is_alive() for t in threads)
    if barrier_deadlocked:
        print(f"    {COLOR_ALERT}[RESULT] Thread Barrier: DEADLOCKED (Threads are stuck waiting at the barrier forever!){COLOR_RESET}")
    else:
        print("    [RESULT] Thread Barrier: Completed (unexpected)")

    # Clean up deadlocked threads by breaking barrier
    barrier_batcher.barrier.abort()
    for t in threads:
        t.join(timeout=0.1)

    # 2. Multiprocess IPC Crash Test
    print("\nTesting Multiprocess IPC under Worker Crash...")
    ipc_batcher = IPCProcessBatcher(net_engine, num_workers)
    ipc_batcher.start()
    
    processes = []
    for w in range(num_workers):
        # Worker 2 will crash at index 20
        should_crash = (w == 2)
        p = multiprocessing.Process(
            target=_ipc_process_worker_loop,
            args=(ipc_batcher.in_queue, ipc_batcher.worker_pipes[w], w, dim, num_lookups, should_crash)
        )
        processes.append(p)
        p.start()
        
    # Wait for completion
    t0 = time.perf_counter()
    for p in processes:
        p.join(timeout=4.0)
        
    ipc_deadlocked = any(p.is_alive() for p in processes)
    ipc_batcher.stop()
    
    if ipc_deadlocked:
        print(f"    {COLOR_ALERT}[RESULT] Multiprocess IPC: DEADLOCKED{COLOR_RESET}")
    else:
        print(f"    {COLOR_SUCCESS}[RESULT] Multiprocess IPC: SAFELY COMPLETED (The DB server handled the crash and other workers finished!){COLOR_RESET}")

    return not barrier_deadlocked, not ipc_deadlocked


def main():
    # Setup database (10K keys, D=768)
    rng = np.random.RandomState(42)
    K_db = rng.randn(10000, 768).astype(np.float32)
    net_engine = GEMMSearch(K_db)
    
    scales = [4, 8, 16]
    
    sweeps_data = {
        "Asyncio Queue": {"throughput": [], "latency": []},
        "Thread Barrier": {"throughput": [], "latency": []},
        "Thread Queue": {"throughput": [], "latency": []},
        "Multiprocess IPC": {"throughput": [], "latency": []}
    }
    
    for scale in scales:
        metrics = run_batching_benchmark(net_engine, scale)
        for m in sweeps_data.keys():
            sweeps_data[m]["throughput"].append(metrics[m]["throughput"])
            sweeps_data[m]["latency"].append(metrics[m]["latency"])
            
    # Run simulated crash tests
    barrier_safe, ipc_safe = run_crash_test(net_engine)
    
    # ---------------------------------------------------------------------------
    # Plotting results
    # ---------------------------------------------------------------------------
    print("\nGenerating performance plots...")
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('#1a1a1e')
    
    colors = {
        "Asyncio Queue": "#ffa726",      # Orange
        "Thread Barrier": "#ef5350",    # Red
        "Thread Queue": "#42a5f5",      # Blue
        "Multiprocess IPC": "#26a69a"   # Teal
    }
    
    for ax in [ax1, ax2]:
        ax.set_facecolor('#232329')
        ax.tick_params(colors='#a1a1a8')
        ax.xaxis.label.set_color('#e3e3e6')
        ax.yaxis.label.set_color('#e3e3e6')
        ax.grid(color='#3c3c43', linestyle=':', alpha=0.5)
        
    # Throughput vs scale
    for m in sweeps_data.keys():
        ax1.plot(scales, sweeps_data[m]["throughput"], color=colors[m], marker='o', linewidth=2.5, label=m)
    ax1.set_xlabel("Number of Concurrent Workers")
    ax1.set_ylabel("Throughput (Queries/sec)")
    ax1.set_title("Total System Throughput vs. Scale", color='#e3e3e6', fontweight='bold')
    ax1.legend(facecolor='#2d2d34', edgecolor='none')
    
    # Latency vs scale
    for m in sweeps_data.keys():
        ax2.plot(scales, sweeps_data[m]["latency"], color=colors[m], marker='s', linewidth=2.5, label=m)
    ax2.set_xlabel("Number of Concurrent Workers")
    ax2.set_ylabel("Average Latency (ms)")
    ax2.set_title("Average Lookup Latency vs. Scale", color='#e3e3e6', fontweight='bold')
    
    plt.tight_layout()
    plot_dir = Path("C:/Programs/rion/data")
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / "cycle31_batching_benchmark.png"
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    
    print(f"Benchmark completed successfully! Plot saved to: {plot_path}")
    
    # Final assertion to check crash safety verification
    passed = ipc_safe and (not barrier_safe)
    if passed:
        print(f"\n{COLOR_SUCCESS}Cycle 31 Parallel Batching Queue Benchmark: PASSED.{COLOR_RESET}\n")
    else:
        print(f"\n{COLOR_ALERT}Cycle 31 Parallel Batching Queue Benchmark: FAILED.{COLOR_RESET}\n")
        sys.exit(1)


if __name__ == "__main__":
    # Required for multiprocessing start on Windows
    multiprocessing.freeze_support()
    main()
