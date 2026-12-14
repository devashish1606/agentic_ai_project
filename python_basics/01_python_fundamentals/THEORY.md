# 01. Python Fundamentals — Deep Dive & Revision Guide

> **Goal:** Understand *how Python actually works under the hood* — how code executes, how variables reference objects in memory, why `0.1 + 0.2 != 0.3`, and how every operator evaluates.

### Files in This Module
- [`01_syntax_comments_and_execution.py`](01_syntax_comments_and_execution.py) — Execution pipeline, docstrings, `print()`, f-strings
- [`02_variables_and_memory_model.py`](02_variables_and_memory_model.py) — References, `id()`, `is` vs `==`, mutability, unpacking
- [`03_data_types_and_type_casting.py`](03_data_types_and_type_casting.py) — `int`, `float`, `Decimal`, `bool`, truthiness, casting
- [`04_operators_and_precedence.py`](04_operators_and_precedence.py) — Arithmetic, short-circuiting, bitwise ops, `:=`, precedence

---

## 1. How Python Executes Code (Under the Hood)

People often say "Python is purely interpreted," which is a simplification. Standard Python (**CPython**) actually uses a **two-step compile + interpret pipeline**:

```mermaid
flowchart LR
    A["1. Source (.py)"] --> B["2. Parser & AST"]
    B --> C["3. Bytecode (.pyc)"]
    C --> D["4. PVM Executes"]
```

1. **Lexer & Parser:** Breaks your `.py` text into tokens and checks grammar, building an **Abstract Syntax Tree (AST)**.
   - *Key consequence:* If line 50 has a `SyntaxError`, **not even line 1 runs** because the whole file must parse before execution begins.
2. **Bytecode Compiler:** Translates the AST into low-level platform-independent **bytecode** (cached inside `__pycache__/*.pyc` for imported modules so future imports start faster).
3. **Python Virtual Machine (PVM):** Loops through bytecode instructions one by one and executes them on your CPU.

### Statements vs Expressions

Understanding this distinction tells you *what* can go inside `print(...)`, `f"{...}"`, or the right side of `=`:

| Kind | What it does | Returns a value? | Examples |
|---|---|---|---|
| **Expression** | Computes and produces a value | Yes | `2 + 3`, `len("hi")`, `"A" if ok else "B"` |
| **Statement** | Performs an action / changes state | No | `x = 10`, `if x > 0:`, `for i in seq:`, `import math` |

> [!TIP]
> **Docstrings vs Comments:**
> - `# comments` are completely discarded by the lexer.
> - A triple-quoted string `"""..."""` placed as the **first statement** of a module, class, or function is saved in `obj.__doc__` and shown by `help(obj)`.
> - A triple-quoted string anywhere *else* is just an unused string literal — not a true comment.

---

## 2. Variables & Python's Memory Model

### Intuition: Sticky-Note Labels, Not Storage Boxes

In languages like C, declaring `int x = 10;` reserves a fixed box in memory labeled `x` and puts `10` inside it.

In **Python**, **every value is an object living on the heap**, and a variable is just a **name tag (pointer)** attached to an object:

```text
  Step 1: x = [1, 2, 3]
     x  --->  [1, 2, 3]   (object created at memory address, say id=1001)

  Step 2: y = x
     x  ---┐
           v
          [1, 2, 3]       (NO copy! Both `x` and `y` point to id=1001)
           ^
     y  ---┘

  Step 3: y.append(4)     (mutates the shared object at id=1001)
     x  ---┐
           v
          [1, 2, 3, 4]    (BOTH `x` and `y` see `[1, 2, 3, 4]`)
           ^
     y  ---┘

  Step 4: y = [9, 9]      (reassignment moves label `y` to a NEW object)
     x  --->  [1, 2, 3, 4]
     y  --->  [9, 9]      (`x` is untouched!)
```

### Under the Hood: Reference Counting & Garbage Collection
Every Python object tracks a **reference count** (`refcount`):
- When `x = [1, 2, 3]` runs, `refcount` is `1`.
- When `y = x` runs, `refcount` becomes `2`.
- When `y` is reassigned or goes out of scope, `refcount` drops to `1`.
- When `refcount` hits `0`, CPython immediately frees the memory. (A cyclic garbage collector also cleans up reference cycles like `a.self = a`.)

### Dynamic Typing vs Strong Typing

| Property | Meaning | Example |
|---|---|---|
| **Dynamic Typing** | Variables don't have fixed types; objects do. You can rebind a name to any type. | `x = 10` then `x = "ten"` (valid) |
| **Strong Typing** | Python refuses to silently guess conversions between incompatible types. | `"5" + 3` raises `TypeError` |

### `==` vs `is` (Most Common Interview Trap!)

- **`a == b` (Value Equality):** Calls `a.__eq__(b)` — asks *"Do these objects contain equal values?"*
- **`a is b` (Object Identity):** Checks `id(a) == id(b)` — asks *"Are these the exact same object in memory?"*

```python
a = [1, 2, 3]
b = [1, 2, 3]
a == b   # True  (same contents)
a is b   # False (two separate list objects in memory!)
```

> [!WARNING]
> **Why `10 is 10` is `True`, but `1000 is 1000` can be `False`:**
> CPython pre-allocates small integers from `-5` to `256` and interns identifier-like strings for speed. That's an internal optimization — **never rely on it**.
>
> **Golden Rule:** Use `==` for comparing values. Use `is` **only** for singletons (`is None`, `is not None`, `is True`).

---

## 3. Mutability vs Immutability

| Type Group | Examples | Change in-place? | What `x = x + ...` does |
|---|---|---|---|
| **Immutable** | `int`, `float`, `complex`, `bool`, `str`, `tuple`, `frozenset`, `bytes` | No | Creates a **new** object and rebinds `x` |
| **Mutable** | `list`, `dict`, `set`, `bytearray`, custom classes | Yes | Can modify internals while keeping the same `id(x)` |

### Subtle Pitfall: Chained Assignment on Mutables
```python
p = q = []    # Both `p` and `q` point to the SAME empty list!
p.append(99)
print(q)      # [99]  <-- surprise!
```
For mutables, always initialize separately: `p = []` and `q = []`.

---

## 4. Data Types, Precision & Truthiness

### 4.1 `int` — Arbitrary Precision
In C/Java, a 64-bit integer overflows above `9,223,372,036,854,775,807`. In Python, `int` allocates extra digits dynamically — `2 ** 500` works accurately with zero overflow.

### 4.2 `float` — Why `0.1 + 0.2 == 0.30000000000000004`
Python's `float` uses **64-bit IEEE-754 binary floating point** (1 sign bit, 11 exponent bits, 52 mantissa bits).
- Just as `1/3` cannot be written finitely in base-10 (`0.3333...`), `1/10` (`0.1`) is a repeating fraction in base-2 (`0.0001100110011...₂`)!
- Because it gets rounded at bit 52, tiny representation error accumulates.

**How to handle it cleanly:**
- For comparisons: `math.isclose(0.1 + 0.2, 0.3)` -> `True`
- For currency / accounting: `Decimal("0.1") + Decimal("0.2")` -> `Decimal("0.3")` *(pass strings to `Decimal`, not floats!)*

> [!NOTE]
> **`NaN` is never equal to anything:** `float("nan") == float("nan")` is `False`. Use `math.isnan(x)` to test for `NaN`.

### 4.3 `bool` Is a Subclass of `int`
`True` behaves like `1` and `False` behaves like `0` (`issubclass(bool, int)` is `True`).
That makes counting matches super clean:
```python
passed = sum(score >= 40 for score in [85, 30, 62, 91])  # 3
```

### 4.4 Truthiness & Falsiness
Every Python object works inside `if x:` via `__bool__()` (or `__len__()`):

- **Falsy (`bool(x) == False`):**
  `None`, `False`, `0`, `0.0`, `0j`, `""`, `[]`, `()`, `{}`, `set()`, `range(0)`
- **Truthy (`bool(x) == True`):**
  Everything else — including `"False"`, `" "` (space!), `[0]`, `-1`, `{"k": 0}`!

### 4.5 Type Casting Nuances
- `int(7.9)` returns `7` and `int(-7.9)` returns `-7` (**truncates toward zero**, does NOT round).
- `round(7.5)` is `8` and `round(8.5)` is `8` (**banker's rounding** — ties round to the nearest *even* integer to reduce bias).
- `int("12.5")` raises `ValueError`; convert via `int(float("12.5"))`.

---

## 5. Operators, Short-Circuiting & Bitwise Math

### 5.1 Floor Division (`//`) & Modulo (`%`) with Negatives
Python defines `a // b` using **floor** (rounding toward negative infinity $-\infty$), NOT toward zero:
- `-7 / 2 = -3.5` -> floored to `-4`, so `-7 // 2 == -4`.
- Python preserves the invariant: `(a // b) * b + (a % b) == a`.
  Since `(-4) * 2 + 1 == -7`, `-7 % 2 == 1` (sign of `%` always matches the divisor `b`!).

### 5.2 Short-Circuit Return Values (`and` / `or`)
`and` and `or` stop evaluating as soon as the outcome is certain and **return the deciding operand itself**:
- `A and B` -> returns `A` if `A` is falsy, otherwise evaluates and returns `B`.
- `A or B`  -> returns `A` if `A` is truthy, otherwise evaluates and returns `B`.

> [!WARNING]
> **Fallback Trap:** `limit = user_limit or 10` fails if `user_limit` is `0` (because `0` is falsy!). When `0` is valid, write `10 if user_limit is None else user_limit`.

### 5.3 Precedence Gotchas (Highest to Lowest)
1. `()`
2. `**` — **Right-associative** (`2 ** 3 ** 2` = `2 ** 9` = `512`) and binds tighter than unary `-` (`-3 ** 2` = `-9`).
3. `+x`, `-x`, `~x`
4. `*`, `/`, `//`, `%`
5. `+`, `-`
6. `<<`, `>>`
7. `&` -> `^` -> `|`
8. Comparisons (`==`, `!=`, `<`, `>`, `is`, `in` — chainable like `18 <= age <= 65`)
9. `not` -> `and` -> `or`
10. Conditional `if-else`, `lambda`, walrus `:=`

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Why does <code>a = [1, 2]; b = a; b = [3, 4]</code> NOT change <code>a</code>, while <code>b.append(3)</code> does?</strong></summary>

`b = [3, 4]` **rebinds** the name `b` to a brand-new list object, leaving `a` pointing to `[1, 2]`. By contrast, `b.append(3)` mutates the shared object in place before `b` is rebound.
</details>

<details>
<summary><strong>2. What does <code>-2 ** 2</code> evaluate to in Python, and why?</strong></summary>

`-4`! Because `**` has higher precedence than unary `-`, Python parses it as `-(2 ** 2)`. Use `(-2) ** 2` to get `4`.
</details>

<details>
<summary><strong>3. What is the difference between <code>if x is None:</code> and <code>if not x:</code>?</strong></summary>

`if not x:` is True for `None`, `0`, `""`, `[]`, `False`, etc. `if x is None:` matches **only** `None`, preventing bugs when `0` or `""` is a legitimate value.
</details>
