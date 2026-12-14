# 02. Control Flow — Deep Dive & Revision Guide

> **Goal:** Write clean, bug-free branching and loops — including guard clauses, lazy `range`, `enumerate`/`zip`, and the often-misunderstood `for...else` pattern.

### Files in This Module
- [`01_conditionals_and_ternary.py`](01_conditionals_and_ternary.py) — `if/elif/else`, guard clauses, ternary, dictionary dispatch
- [`02_loops_and_iteration_control.py`](02_loops_and_iteration_control.py) — `for`, `range`, `enumerate`, `zip`, `while`, `break`/`continue`, `for...else`

---

## 1. Conditional Branching (`if / elif / else`)

Python evaluates conditions **top-to-bottom**. The **first** condition that evaluates to truthy runs its block, and all remaining `elif` / `else` branches are skipped completely — even if later conditions would also be true!

```mermaid
flowchart TD
    A["marks >= 90 ?"] -->|Yes| B["Grade A+"]
    A -->|No| C["marks >= 75 ?"]
    C -->|Yes| D["Grade B"]
    C -->|No| E["else: Grade C / F"]
    B --> F["Continue program"]
    D --> F
    E --> F
```

### Guard Clauses (Early Returns) vs Nested Arrows

Deeply nested `if` statements force the reader to hold 3–4 conditions in working memory at once. **Guard clauses** handle edge cases immediately and keep the main logic flat:

**Hard to read (nested):**
```python
def withdraw(active, balance, amount):
    if active:
        if amount > 0:
            if balance >= amount:
                return balance - amount
    return None
```

**Clean & flat (guard clauses):**
```python
def withdraw(active, balance, amount):
    if not active:
        return None
    if amount <= 0:
        return None
    if balance < amount:
        return None
    return balance - amount
```

### Conditional Expression (Ternary Operator)

```python
label = "Even" if num % 2 == 0 else "Odd"
```
- Unlike `if/else` statements, this is an **expression** (returns a value), so it works inside assignments, `return`, and list comprehensions.
- **Lazy evaluation:** Python only evaluates the branch that matches!
- **Readability rule:** Never chain 3+ ternaries on one line; switch to `if/elif/else` or a **dictionary dispatch** table for exact-value mappings (`status_messages.get(code, "Unknown")`).

---

## 2. Loops: `for` vs `while`

### 2.1 How Python's `for` Loop Actually Works
Unlike C's `for (int i = 0; i < n; i++)`, Python's `for` is a **for-each loop** driven by the **Iterator Protocol**:
1. Calls `iter(sequence)` once to get an iterator.
2. Repeatedly calls `next(iterator)` and assigns the item to your loop variable.
3. Stops cleanly when `StopIteration` is raised.

### 2.2 Why `range(10**9)` Uses Almost Zero Memory
`range(start, stop, step)` does **not** build a list of a billion integers in RAM. It is a **lazy sequence object** that stores just three integers (`start`, `stop`, `step`) and computes each number on demand in O(1) memory — while still supporting `len(r)`, indexing `r[5]`, and fast `in` checks!

### 2.3 Pythonic Iteration Helpers
Instead of manual index variables (`i = 0; i < len(items)`):
- **`enumerate(items, start=1)`** yields `(index, item)` pairs directly.
- **`zip(names, scores)`** pairs items across multiple iterables in parallel (stops at the shortest iterable; use `itertools.zip_longest` if lengths differ and you want all items).

| Loop Type | Use When... | Classic Pitfall |
|---|---|---|
| `for x in seq:` | Number of items/steps is driven by a collection or `range` | Modifying a list (`list.remove`) *while* iterating over that same list skips elements! Iterate over a copy `seq[:]` or build a new list instead. |
| `while cond:` | Repetition depends on a changing state/condition | Forgetting to update the condition variable -> infinite loop. |

---

## 3. `break`, `continue`, `pass` & `loop...else`

- **`continue`**: Skips the rest of the *current* iteration and jumps straight to the next iteration.
- **`break`**: Immediately exits the **innermost** enclosing loop (outer loops keep running).
- **`pass`**: Does nothing at runtime; satisfies Python's indentation rule when a block is syntactically required (e.g., empty placeholder class/function).

### The `for ... else` ("No-Break") Clause

Most developers misunderstand `else` on a loop because it does **not** mean "if the loop ran 0 times." It means **"if the loop finished without hitting `break`."**

```mermaid
flowchart TD
    A["Start loop"] --> B{"Next item?"}
    B -->|Yes| C["Run body"]
    C --> D{"Hit break?"}
    D -->|Yes| E["Exit loop immediately"]
    D -->|No| B
    B -->|No more items| F["Run else block"]
```

**Why it's useful:** Searching or primality testing needs **no boolean flag** (`found = False`):
```python
for d in range(2, int(n ** 0.5) + 1):
    if n % d == 0:
        print("Composite")
        break
else:
    print("Prime!")  # Only runs if NO divisor triggered `break`
```

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. If a <code>for</code> loop runs 0 times (empty list), does its <code>else:</code> block execute?</strong></summary>

**Yes!** Because `break` was never executed, the loop completed normally without breaking — so the `else` block runs.
</details>

<details>
<summary><strong>2. Why shouldn't you remove items from a list while looping over it with <code>for x in nums:</code>?</strong></summary>

Removing shifts subsequent elements left while the internal index advances right, causing the loop to **skip** the element immediately after the removed one. Iterate over `nums[:]` or use a list comprehension `[x for x in nums if keep(x)]`.
</details>

<details>
<summary><strong>3. Does <code>break</code> exit two nested loops at once?</strong></summary>

No — `break` exits only the **innermost** loop. To exit multiple levels, wrap the nested loops in a function and `return`, or use a clean flag.
</details>
