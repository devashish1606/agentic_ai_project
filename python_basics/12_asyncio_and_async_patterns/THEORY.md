# 12. Asyncio, Event Loop, Threads & Processes — Deep Dive

> **Goal:** Understand cooperative multitasking with `async`/`await`, how the **Event Loop** schedules coroutines on a single thread, and how to safely offload blocking I/O to **threads** or heavy CPU work to **processes**.

### Files in This Module
- [`01_asyncio_event_loop_and_coroutines.py`](01_asyncio_event_loop_and_coroutines.py) — Event loop, `async def`, `await`, `asyncio.gather()`, `create_task()`
- [`02_mixing_asyncio_with_threads_and_processes.py`](02_mixing_asyncio_with_threads_and_processes.py) — `asyncio.to_thread()` for blocking code & `ProcessPoolExecutor` for CPU work

---

## 1. How Asyncio Differs from Threads

- **Threads (Preemptive):** The OS decides when to pause Thread 1 and switch to Thread 2 (at *any* instruction — which is why locks are needed).
- **Asyncio (Cooperative):** Everything runs on **ONE single thread** managed by an **Event Loop**. A coroutine only pauses when it explicitly hits **`await`**!

```mermaid
flowchart LR
    EL["Event Loop (1 Thread)"] -->|"Runs until await"| C1["Coroutine 1"]
    C1 -->|"await asyncio.sleep / I/O"| EL
    EL -->|"Switches immediately"| C2["Coroutine 2"]
    C2 -->|"await complete -> resume"| EL
```

### Key Vocabulary
- **`async def fn():`** Defines a **coroutine function**. Calling `fn()` returns a coroutine object (does **not** run it until awaited or scheduled!).
- **`await expr`:** Suspends the current coroutine until `expr` finishes, handing control back to the Event Loop so other tasks run meanwhile.
- **`asyncio.run(main())`:** Creates an event loop, runs `main()`, and closes the loop cleanly.
- **`asyncio.gather(t1, t2, ...)`:** Runs multiple awaitables concurrently and collects all their results in order.
- **`asyncio.create_task(coro)`:** Schedules a coroutine immediately on the event loop in the background so you can do other work before `await task`.

---

## 2. The #1 Asyncio Rule: Never Block the Event Loop!

If you call synchronous `time.sleep(2)` or `requests.get(...)` inside `async def`, you freeze the **entire event loop** — zero other coroutines can run!

### How to Handle Blocking Code Safely

| Problem Type | Solution | Why It Works |
|---|---|---|
| **Blocking I/O** (legacy sync DB driver, `time.sleep`, sync file/HTTP lib) | `await asyncio.to_thread(sync_fn, *args)` | Runs `sync_fn` in a background **thread pool**, keeping the event loop responsive! |
| **CPU-Bound Heavy Math** (image resize, hashing, matrix loops) | `await loop.run_in_executor(process_pool, cpu_fn, *args)` | Runs `cpu_fn` in a separate **OS process**, bypassing the GIL *and* keeping the event loop unblocked! |

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Why does writing <code>await task1(); await task2()</code> run sequentially instead of concurrently?</strong></summary>

Because the first `await` waits until `task1()` finishes completely before `task2()` is even started! Use `await asyncio.gather(task1(), task2())` or `create_task()` on both first.
</details>

<details>
<summary><strong>2. When should you combine <code>asyncio</code> with <code>ProcessPoolExecutor</code> instead of <code>asyncio.to_thread()</code>?</strong></summary>

When the blocking function is **CPU-bound** Python code (e.g., heavy computation). `to_thread()` still shares the single GIL; `ProcessPoolExecutor` gives true multi-core CPU parallelism.
</details>
