"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             03. MULTIPROCESSING: PROCESS, QUEUE & SHARED VALUE               ║
╚══════════════════════════════════════════════════════════════════════════════╝

  MULTIPROCESSING:
   ├── Each `Process` gets its own Python interpreter + memory + GIL!
   ├── True multi-core PARALLELISM for CPU-bound tasks.
   ├── `multiprocessing.Queue` -> safe message passing between processes.
   └── `multiprocessing.Value` -> shared C-typed memory (`with val.get_lock():`).

  CRITICAL: Always guard `Process.start()` inside `if __name__ == "__main__":`!

  -> Full visual guide: see `11_concurrency_threading_and_multiprocessing/THEORY.md`
"""

import multiprocessing
import time


# Top-level worker functions are required for macOS/Windows `spawn` pickling!
def square_worker(numbers, out_queue, shared_processed_count):
    """Compute squares in a separate OS process and report via Queue & Value."""
    results = [n * n for n in numbers]
    out_queue.put(results)
    with shared_processed_count.get_lock():
        shared_processed_count.value += len(numbers)


def cpu_heavy_chunk(count):
    total = 0
    for i in range(count):
        total += i * i
    return total


def queue_and_value_demo():
    print("--- 1. Multiprocessing with Queue & Value ---")
    out_queue = multiprocessing.Queue()
    shared_count = multiprocessing.Value("i", 0)  # 'i' = signed int

    chunks = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    processes = [
        multiprocessing.Process(
            target=square_worker, args=(chunk, out_queue, shared_count)
        )
        for chunk in chunks
    ]

    for p in processes:
        p.start()
    for p in processes:
        p.join()

    collected = [out_queue.get() for _ in chunks]
    print("Results collected from Queue:", collected)
    print("Total items processed (shared Value):", shared_count.value)


def cpu_speedup_demo():
    print("\n--- 2. CPU-Bound: Sequential vs 2 Processes ---")
    n = 1_500_000

    t0 = time.perf_counter()
    cpu_heavy_chunk(n)
    cpu_heavy_chunk(n)
    seq = time.perf_counter() - t0

    t0 = time.perf_counter()
    p1 = multiprocessing.Process(target=cpu_heavy_chunk, args=(n,))
    p2 = multiprocessing.Process(target=cpu_heavy_chunk, args=(n,))
    p1.start(); p2.start()
    p1.join(); p2.join()
    par = time.perf_counter() - t0
    print(f"Sequential: {seq:.3f}s | 2 OS Processes: {par:.3f}s")


def main():
    queue_and_value_demo()
    cpu_speedup_demo()


if __name__ == "__main__":
    main()
