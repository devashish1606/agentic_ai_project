"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        01. CONCURRENCY VS PARALLELISM, THE GIL & DAEMON/NON-DAEMON THREADS   ║
╚══════════════════════════════════════════════════════════════════════════════╝

  CONCURRENCY  = Multiple tasks making progress by overlapping wait times.
  PARALLELISM  = Multiple tasks running at the EXACT same instant on >1 core.

  THE GIL (Global Interpreter Lock):
   ├── Only 1 thread runs Python bytecode at a time in CPython.
   ├── I/O-bound (sleep, network, file wait) -> GIL is RELEASED -> Threads fly!
   └── CPU-bound (heavy loops/math)          -> GIL blocks parallelism -> Use Process!

  -> Full visual guide: see `11_concurrency_threading_and_multiprocessing/THEORY.md`
"""

import threading
import time


# ==============================================================================
# 1. I/O-BOUND CONCURRENCY WITH THREADS (GIL RELEASED DURING I/O)
# ==============================================================================
def fetch_resource(name, delay):
    print(f"  [Start] Fetching {name} on {threading.current_thread().name}")
    time.sleep(delay)  # Simulates network/DB wait — CPython releases the GIL here!
    print(f"  [Done]  Fetched {name}")


def io_bound_threads_demo():
    print("--- 1. I/O-Bound: Sequential vs Threaded ---")
    tasks = [("users_api", 0.25), ("orders_api", 0.25), ("inventory_api", 0.25)]

    # Sequential
    t0 = time.perf_counter()
    for name, delay in tasks:
        time.sleep(delay)
    seq_time = time.perf_counter() - t0
    print(f"Sequential time (3 x 0.25s): {seq_time:.3f}s")

    # Concurrent threads
    t0 = time.perf_counter()
    threads = [
        threading.Thread(target=fetch_resource, args=(name, delay), name=f"Worker-{i}")
        for i, (name, delay) in enumerate(tasks, start=1)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()  # Wait for all worker threads to complete
    thr_time = time.perf_counter() - t0
    print(f"Threaded time (overlapped) : {thr_time:.3f}s (~3x faster!)")


# ==============================================================================
# 2. CPU-BOUND LIMITATION UNDER THE GIL
# ==============================================================================
def cpu_work(limit):
    total = 0
    for i in range(limit):
        total += i * i
    return total


def cpu_bound_gil_demo():
    print("\n--- 2. CPU-Bound Under the GIL ---")
    n = 1_500_000

    t0 = time.perf_counter()
    cpu_work(n)
    cpu_work(n)
    seq = time.perf_counter() - t0

    t0 = time.perf_counter()
    t1 = threading.Thread(target=cpu_work, args=(n,))
    t2 = threading.Thread(target=cpu_work, args=(n,))
    t1.start(); t2.start()
    t1.join(); t2.join()
    par = time.perf_counter() - t0

    print(f"CPU Sequential: {seq:.3f}s | CPU 2 Threads (GIL): {par:.3f}s (no speedup!)")


# ==============================================================================
# 3. DAEMON VS NON-DAEMON THREADS
# ==============================================================================
def heartbeat_monitor(stop_event):
    """Background daemon task that stops automatically if main exits."""
    beat = 0
    while not stop_event.is_set():
        beat += 1
        print(f"  [Daemon Heartbeat #{beat}]")
        time.sleep(0.1)


def daemon_threads_demo():
    print("\n--- 3. Daemon vs Non-Daemon Threads ---")
    stop_event = threading.Event()
    bg = threading.Thread(target=heartbeat_monitor, args=(stop_event,), daemon=True)
    print(f"bg.daemon = {bg.daemon} (dies automatically when non-daemon threads finish)")
    bg.start()
    time.sleep(0.25)
    stop_event.set()
    bg.join(timeout=1.0)


def main():
    io_bound_threads_demo()
    cpu_bound_gil_demo()
    daemon_threads_demo()


if __name__ == "__main__":
    main()
