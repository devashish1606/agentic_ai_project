"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             01. ASYNCIO: EVENT LOOP, COROUTINES, AWAIT & GATHER              ║
╚══════════════════════════════════════════════════════════════════════════════╝

  COOPERATIVE MULTITASKING:
   ├── `async def` defines a coroutine (calling it creates a coroutine object).
   ├── `await` pauses THIS coroutine and lets the Event Loop run OTHER tasks.
   ├── `asyncio.gather(...)` runs awaitables concurrently & returns results.
   └── `asyncio.create_task(...)` schedules background execution immediately.

  -> Full visual guide: see `12_asyncio_and_async_patterns/THEORY.md`
"""

import asyncio
import time


async def brew_chai(order_id, duration):
    print(f"  [Order {order_id}] Started brewing ({duration}s)...")
    await asyncio.sleep(duration)  # Non-blocking pause: Event Loop switches tasks!
    print(f"  [Order {order_id}] Ready!")
    return f"Chai-{order_id}"


async def sequential_vs_concurrent():
    print("--- 1. Sequential await vs asyncio.gather ---")

    # Sequential: awaiting one-by-one does NOT overlap!
    t0 = time.perf_counter()
    r1 = await brew_chai(1, 0.2)
    r2 = await brew_chai(2, 0.2)
    print(f"Sequential results: {[r1, r2]} in {time.perf_counter() - t0:.3f}s")

    # Concurrent with gather(): both overlap!
    t0 = time.perf_counter()
    results = await asyncio.gather(
        brew_chai(3, 0.2),
        brew_chai(4, 0.2),
        brew_chai(5, 0.2),
    )
    print(f"Gather results    : {results} in {time.perf_counter() - t0:.3f}s")


async def create_task_demo():
    print("\n--- 2. Scheduling Background Tasks with create_task ---")
    task_a = asyncio.create_task(brew_chai(10, 0.15))
    task_b = asyncio.create_task(brew_chai(11, 0.15))

    print("  Main coroutine stays free while tasks brew in background!")
    res_a = await task_a
    res_b = await task_b
    print("Task outputs:", res_a, res_b)


async def main():
    await sequential_vs_concurrent()
    await create_task_demo()


if __name__ == "__main__":
    asyncio.run(main())
