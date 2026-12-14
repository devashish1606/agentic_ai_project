# 10. Advanced Python Concepts — Deep Dive & Revision Guide

> **Goal:** Understand lazy evaluation with iterators & generators (`yield`), how decorators and context managers wrap behavior cleanly, and how regular expressions (`re`) match patterns.

### Files in This Module
- [`01_iterators_and_generators.py`](01_iterators_and_generators.py) — Custom iterator, `yield`, `yield from`, memory comparison
- [`02_decorators_and_context_managers.py`](02_decorators_and_context_managers.py) — `@timer`, parameterized `@repeat`, class & `@contextmanager`
- [`03_regex_and_comprehensions_deep_dive.py`](03_regex_and_comprehensions_deep_dive.py) — Regex groups, greedy vs lazy, `re.sub`, comprehension idioms
- [`04_generator_send_close_infinite.py`](04_generator_send_close_infinite.py) — Infinite generators, `.send()`, `.close()` (`GeneratorExit`), `yield from`
- [`05_practical_decorators_logger_auth.py`](05_practical_decorators_logger_auth.py) — Real-world Logger & Role Authorization decorators

---

## 1. Iterators & Generators (Under the Hood)

### 1.1 Iterable vs Iterator
- **Iterable:** Has `__iter__()`, which returns a fresh iterator every time (e.g., `list`, `str`, `dict`, `range`). You can loop over it repeatedly.
- **Iterator:** Has both `__iter__()` (returns `self`) and `__next__()` (returns the next item, or raises `StopIteration`). It tracks its current position and is **single-pass** (once exhausted, looping again yields nothing).

### 1.2 How `yield` Works Under the Hood
Calling a generator function does **not** run its body immediately — it returns a **generator object** holding a paused execution frame!

```text
  1. gen = fibonacci_stream(50)   --> creates paused generator frame (runs 0 lines!)
  2. next(gen)                    --> runs until `yield a`, returns `a`, FREEZES local vars
  3. next(gen)                    --> wakes up RIGHT AFTER `yield a` with locals intact!
  4. Loop ends                    --> automatically raises StopIteration
```

- **Why generators scale to huge data:** A list comprehension `[x*x for x in range(10000)]` allocates all 10,000 items in memory immediately (~85 KB). A generator expression `(x*x for x in range(10000))` produces items one by one in **~216 bytes (O(1) memory)**!
- **`yield from sub_iterable`:** Cleanly delegates iteration to a nested iterable without writing an inner `for` loop.

---

## 2. Decorators (`@wraps`)

A decorator takes a function, wraps it inside a new function to run extra logic before/after, and returns the wrapper:

```python
@timer
def compute_sum(n):
    return sum(range(1, n + 1))

# Literally equivalent to:
# compute_sum = timer(compute_sum)
```

### Parameterized Decorators (3 Nested Functions)
When a decorator takes arguments like `@repeat(times=3)`:
1. `repeat(3)` runs at decoration time and returns `decorator`.
2. `decorator(func)` wraps `func` and returns `wrapper`.
3. `wrapper(*args, **kwargs)` runs every time the decorated function is called!

> [!IMPORTANT]
> **Always apply `@functools.wraps(func)` inside your wrapper!**
> Without `@wraps(func)`, `compute_sum.__name__` becomes `"wrapper"` and `compute_sum.__doc__` is lost, breaking debugging, logging, and `help()`.

---

## 3. Custom Context Managers (`with`)

Context managers guarantee deterministic setup + cleanup even if an exception happens inside the `with` block:

1. **Class-based:** Implement `__enter__(self)` (returns resource bound to `as ...`) and `__exit__(self, exc_type, exc_val, exc_tb)` (runs on exit; return `False`/nothing to let exceptions propagate normally, or `True` to suppress them).
2. **Generator-based (`@contextlib.contextmanager`):** Put setup before `yield` and cleanup inside `finally:` after `yield` — far shorter and easier to read!

---

## 4. Regular Expressions (`re`) Deep Dive

Always write patterns as **raw strings** (`r"..."`) so backslashes aren't eaten by Python string escapes.

### Essential Functions
- `re.match(pat, s)` -> matches **only at index 0** (beginning of `s`).
- `re.search(pat, s)` -> finds the **first match anywhere** in `s`.
- `re.findall(pat, s)` -> returns a list of **all** non-overlapping matches.
- `re.sub(pat, repl, s)` -> finds and replaces matches.
- `re.compile(pat)` -> pre-compiles a regex reused in loops.

### Greedy (`.*`) vs Lazy (`.*?`) — Classic Trap!
Given `"<b>bold</b> and <i>italic</i>"`:
- **`r"<.*>"` (Greedy):** `*` grabs as much text as possible, matching from the very first `<` to the very last `>` -> **1 giant match** `['<b>bold</b> and <i>italic</i>']`!
- **`r"<.*?>"` (Lazy):** `+?` / `*?` stops at the **earliest** `>` -> `['<b>', '</b>', '<i>', '</i>']`.

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Why does a generator expression print nothing the second time you pass it to <code>list(gen)</code>?</strong></summary>

Generators are **single-pass iterators**. After the first `list(gen)` consumes every item and hits `StopIteration`, the generator is exhausted and cannot be rewound.
</details>

<details>
<summary><strong>2. In a <code>@contextmanager</code> function, why must cleanup go inside <code>finally:</code> after <code>yield</code>?</strong></summary>

If code inside the caller's `with` block raises an exception, Python re-raises that exception *at the `yield` line*. Putting cleanup inside `try ... finally:` guarantees cleanup still runs!
</details>
