# 08. Exception Handling & Debugging — Deep Dive & Revision Guide

> **Goal:** Handle runtime failures cleanly using `try/except/else/finally`, understand Python's exception hierarchy, follow the **EAFP** philosophy, and design custom domain exceptions.

### Files in This Module
- [`01_exceptions_try_except_finally.py`](01_exceptions_try_except_finally.py) — Full flow, exception order, EAFP vs LBYL
- [`02_raising_and_custom_exceptions.py`](02_raising_and_custom_exceptions.py) — Custom exception classes, `raise ... from ...`, `assert`
- [`03_file_exceptions_and_mini_project.py`](03_file_exceptions_and_mini_project.py) — File I/O with `try/except/with` + Order Checkout mini project

---

## 1. Syntax Errors vs Exceptions

- **`SyntaxError`:** Caught during parsing *before* the script starts executing (e.g., missing `:`, mismatched parentheses). Cannot be caught by `try/except` in the same file.
- **Exception:** Occurs at **runtime** while valid Python code is executing (e.g., `1 / 0`, `int("abc")`, missing dict key, missing file).

---

## 2. How `try / except / else / finally` Actually Executes

```mermaid
flowchart TD
    A["try: risky code"] --> B{"Exception raised?"}
    B -->|Yes| C["except MatchingError:\nHandle it"]
    B -->|No| D["else:\nSuccess-only logic"]
    C --> E["finally:\nALWAYS runs (even after return!)"]
    D --> E
```

### Why Every Clause Exists
- **`try`:** Keep this block as **small as possible** (only the line(s) that can actually raise the expected error).
- **`except Err as e:`** Order from **most specific to most general** (put `FileNotFoundError` before `OSError`, and `ZeroDivisionError` before `Exception`).
- **`else`:** Runs **only when `try` succeeded without raising**. Placing follow-up code here avoids accidentally catching bugs unrelated to the `try` operation.
- **`finally`:** Runs **no matter what** — even if `try` or `except` executes `return`, `break`, or raises an unhandled exception!

> [!CAUTION]
> **Never write a bare `except:`!**
> A bare `except:` catches `BaseException` — which silently swallows `KeyboardInterrupt` (Ctrl+C) and `SystemExit`! Always catch specific errors or at broadest `except Exception as exc:`.

---

## 3. Pythonic Style: EAFP vs LBYL

- **LBYL (Look Before You Leap):** Check every condition first:
  ```python
  if key in my_dict:
      value = my_dict[key]
  ```
- **EAFP (Easier to Ask for Forgiveness than Permission):** Try directly and handle failure:
  ```python
  try:
      value = my_dict[key]
  except KeyError:
      value = default
  ```
**Why Python prefers EAFP:**
1. When the key exists 99% of the time, EAFP skips the extra lookup/check (faster).
2. For files/networks, checking `if os.path.exists(f): open(f)` creates a **race condition** (another process could delete `f` in between!). Opening inside `try/except FileNotFoundError` is atomic and safer.

---

## 4. Raising, Exception Chaining & `assert`

### 4.1 Custom Exception Classes
Subclass `Exception` (never `BaseException`) so callers can catch your exact domain failure cleanly and inspect structured attributes like `err.balance` or `err.amount`.

### 4.2 Exception Chaining (`raise ... from ...`)
When translating a low-level error (like `ValueError` from `int("abc")`) into a high-level error (`ConfigLoadError`), use `raise ConfigLoadError(...) from err`. That keeps both a clean user-facing error **and** the original `__cause__` traceback for debugging!

### 4.3 When NOT to Use `assert`
`assert cond, "msg"` is strictly for **internal developer invariants** during testing. Never use `assert` to validate user input or permissions, because running `python -O script.py` disables all `assert` statements completely!

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. If a <code>try</code> block executes <code>return 42</code>, does the <code>finally</code> block still run?</strong></summary>

**Yes!** `finally` ALWAYS executes right before the function actually returns to the caller.
</details>

<details>
<summary><strong>2. What is the difference between <code>ValueError</code> and <code>TypeError</code>?</strong></summary>

- `TypeError`: wrong **type** altogether (e.g., `"5" + 3`, or `len(123)`).
- `ValueError`: right type, but invalid **value** (e.g., `int("abc")` — `str` is the right type, `"abc"` is an invalid integer value).
</details>
