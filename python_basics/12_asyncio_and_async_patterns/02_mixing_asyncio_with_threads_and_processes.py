"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         02. MIXING ASYNCIO WITH THREADS & MULTIPROCESSING EXECUTORS          ║
╚══════════════════════════════════════════════════════════════════════════════╝

  KEEPING THE EVENT LOOP UNBLOCKED:
   ├── Blocking sync I/O (`time.sleep`, sync libs)
   │      ==> `await asyncio.to_thread(blocking_io_fn, ...)`
   └── Heavy CPU-bound Python work
          ==> `await loop.run_in_executor(ProcessPoolExecutor(), cpu_fn, ...)`

  -> Full visual guide: see `12_asyncio_and_async_patterns/THEORY.md`
"""

import asyncio
from concurrent.futures import ProcessPoolExecutor
import threading
import time


# ==============================================================================
# 1. MIXING THREADS WITH ASYNCIO (`asyncio.to_thread`)
# ==============================================================================
def blocking_legacy_io(label, seconds):
    """Sync function that would freeze the event loop if called directly."""
    tid = threading.current_thread().name
    time.sleep(seconds)
    return f"{label} finished on {tid}"


async def ticker(stop_event):
    """Proves the event loop stays responsive while `to_thread` runs!"""
    tick = 0
    while not stop_event.is_set():
        tick += 1
        print(f"  [Event Loop Tick #{tick}] still responsive!")
        await asyncio.sleep(0.08)


async def threads_with_asyncio_demo():
    print("--- 1. Mixing Threads with Asyncio (to_thread) ---")
    stop_event = asyncio.Event()
    tick_task = asyncio.create_task(ticker(stop_event))

    results = await asyncio.gather(
        asyncio.to_thread(blocking_legacy_io, "SyncDB-1", 0.2),
        asyncio.to_thread(blocking_legacy_io, "SyncDB-2", 0.2),
    )
    stop_event.set()
    await tick_task
    print("Thread results:", results)


# ==============================================================================
# 2. MIXING MULTIPROCESSING WITH ASYNCIO (`ProcessPoolExecutor`)
# ==============================================================================
# Must be a top-level function so ProcessPoolExecutor can pickle it on macOS/Windows.
def heavy_cpu_sum(limit):
    return sum(i * i for i in range(limit))


async def multiprocess_with_asyncio_demo():
    print("\n--- 2. Mixing ProcessPoolExecutor with Asyncio ---")
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = await asyncio.gather(
            loop.run_in_executor(pool, heavy_cpu_sum, 500_000),
            loop.run_in_executor(pool, heavy_cpu_sum, 500_000),
        )
    print(f"ProcessPool results: {results} in {time.perf_counter() - t0:.3f}s")


async def main():
    await threads_with_asyncio_demo()
    await multiprocess_with_asyncio_demo()


if __name__ == "__main__":
    asyncio.run(main())
