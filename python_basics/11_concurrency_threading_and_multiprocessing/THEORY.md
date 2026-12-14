# 11. Concurrency, GIL, Threading & Multiprocessing — Deep Dive

> **Goal:** Understand the difference between concurrency and parallelism, why the GIL exists, how to protect shared state with `Lock`, avoid race conditions & deadlocks, and achieve true multi-core parallelism using `multiprocessing` (`Queue` & `Value`).

### Files in This Module
- [`01_concurrency_gil_and_threads.py`](01_concurrency_gil_and_threads.py) — Concurrency vs Parallelism, GIL effect (I/O vs CPU), Daemon vs Non-Daemon threads
- [`02_race_conditions_deadlocks_and_profiling.py`](02_race_conditions_deadlocks_and_profiling.py) — Race conditions, `threading.Lock`, deadlock prevention, `cProfile`
- [`03_multiprocessing_queue_and_value.py`](03_multiprocessing_queue_and_value.py) — Bypassing the GIL with `Process`, `Queue`, and shared `Value`

---

## 1. Concurrency vs Parallelism

People often mix these up — they are **not** the same thing:

- **Concurrency (Structuring / Interleaving):** One chef juggling 2 dishes — while water boils for pasta, the chef chops veggies for salad. Multiple tasks make progress by overlapping waiting time (works even on **1 CPU core**).
- **Parallelism (Simultaneous Execution):** Two chefs in the kitchen cooking two dishes at the **exact same instant** on **multiple CPU cores**.

| Model | Best For | Memory Model | Bypasses GIL? |
|---|---|---|---|
| **Threading** (`threading`) | **I/O-bound** (network, files, DB) | Shared heap memory | No (releases GIL while waiting on I/O) |
| **Multiprocessing** (`multiprocessing`) | **CPU-bound** (heavy math, images, ML) | Separate OS processes (IPC via `Queue`/`Value`) | **Yes!** Each process has its own GIL |
| **Asyncio** (`asyncio` — Folder 12) | Massive **I/O-bound** concurrency (1000s of connections) | Single thread + event loop | N/A (cooperative single thread) |

---

## 2. The Global Interpreter Lock (GIL) Explained

In **CPython**, every object tracks a `refcount` for memory management. If two CPU threads modified `refcount` simultaneously without protection, memory could corrupt or leak.

CPython's solution is the **GIL** — a single mutex lock ensuring **only ONE thread executes Python bytecode at a time** per process.

```mermaid
flowchart LR
    T1["Thread 1"] -->|"Wants bytecode CPU"| GIL["GIL (1 Thread at a Time)"]
    T2["Thread 2"] -->|"Waits for GIL"| GIL
    GIL -->|"I/O sleep/socket: GIL RELEASED!"| T2
```

- **Why threads STILL speed up I/O-bound tasks:** When Thread 1 waits on `time.sleep()`, disk read, or network socket, Python **releases the GIL** so Thread 2 runs immediately!
- **Why threads do NOT speed up pure CPU-bound Python loops:** Threads take turns holding the single GIL (plus context-switch overhead). Use `multiprocessing` for CPU-bound work!

---

## 3. Daemon vs Non-Daemon Threads

| Property | Non-Daemon Thread (`daemon=False`, default) | Daemon Thread (`daemon=True`) |
|---|---|---|
| **Process Exit** | Python **waits** for the thread to finish before exiting | Killed abruptly when all non-daemon threads & main finish |
| **Use Case** | Important work (saving files, DB writes) — always `.join()` it | Background heartbeats, metrics, temp cache cleanup |

---

## 4. Race Conditions, Locks & Deadlocks

### 4.1 Race Condition
Even a single line like `counter += 1` is **NOT atomic** in bytecode! It expands into:
1. `LOAD counter`
2. `ADD 1`
3. `STORE counter`

If Thread A and Thread B both load `0` before either stores `1`, one increment is **lost**!
- **Fix:** Guard shared writes with `with lock:` (`threading.Lock()`).

### 4.2 Deadlock
Happens when Thread 1 holds `Lock A` and waits for `Lock B`, while Thread 2 holds `Lock B` and waits for `Lock A` — both freeze forever!
- **How to prevent deadlocks:**
  1. **Consistent Lock Ordering:** Every thread ALWAYS acquires `lock_a` *before* `lock_b`.
  2. **Acquire with timeout:** `lock.acquire(timeout=0.5)` to detect and back off.

### 4.3 Debugging & Profiling
- Use `time.perf_counter()` for accurate wall-clock benchmarking.
- Use Python's built-in **`cProfile`** + **`pstats`** to pinpoint which function consumes the most time before optimizing blindly.

---

## 5. Multiprocessing (`Process`, `Queue`, `Value`)

Because each `multiprocessing.Process` runs its own Python interpreter and memory space:
- Global variables are **NOT** shared across processes!
- To communicate safely:
  - **`multiprocessing.Queue`**: Thread/process-safe FIFO pipe for passing messages/results back to the parent process.
  - **`multiprocessing.Value('i', 0)`**: Shared C-typed memory (`'i'` = int, `'d'` = double) protected by `with shared.get_lock():`.

> [!IMPORTANT]
> **macOS & Windows `if __name__ == "__main__":` Rule:**
> On macOS and Windows, `multiprocessing` starts new processes using **`spawn`** (re-importing your script). If `Process(...).start()` isn't guarded inside `if __name__ == "__main__":`, child processes infinitely spawn more child processes!

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Why doesn't <code>threading</code> speed up calculating prime numbers in pure Python?</strong></summary>

Because prime calculation is **CPU-bound** bytecode execution, and the **GIL** allows only one thread to execute Python bytecode at a time. Use `multiprocessing` instead.
</details>

<details>
<summary><strong>2. What causes a deadlock between two threads using two locks?</strong></summary>

Inconsistent acquisition order: Thread 1 locks `A -> waits for B`, while Thread 2 locks `B -> waits for A`. Acquiring locks in the **same global order** eliminates circular wait!
</details>
