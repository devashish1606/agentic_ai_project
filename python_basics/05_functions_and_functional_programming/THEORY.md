# 05. Functions & Functional Programming — Deep Dive & Revision Guide

> **Goal:** Master how arguments are passed, why `def f(x=[]):` is dangerous, how Python resolves variable names (**LEGB**), and how **closures** and `lambda` work under the hood.

### Files in This Module
- [`01_functions_arguments_and_return.py`](01_functions_arguments_and_return.py) — Parameter order, mutable default pitfall, `*args`/`**kwargs`, recursion
- [`02_scope_closures_and_lambda.py`](02_scope_closures_and_lambda.py) — LEGB scope, `nonlocal`/`global`, closures, `lambda`, `map`/`filter`/`reduce`

---

## 1. How Arguments Are Passed ("Call by Object Reference")

Python is neither purely "pass-by-value" nor "pass-by-reference" in the C sense — it passes **object references by value**:
1. Inside the function, the parameter becomes a **local alias** pointing to the caller's object.
2. **Rebinding** (`param = new_val`) only moves the local label — caller's variable is untouched.
3. **Mutating** (`param.append(99)` on a list/dict) modifies the shared object — caller sees the change!

---

## 2. Parameter Order & `*args` / `**kwargs`

Python enforces a strict parameter ordering in function definitions:

1. Regular positional-or-keyword (`a, b=10`)
2. `*args` (packs extra positional arguments into a **`tuple`**)
3. Keyword-only parameters (`tax=0.18` after `*args` or after bare `*`)
4. `**kwargs` (packs extra keyword arguments into a **`dict`**)

```python
def order(customer, *items, tax_rate=0.18, **metadata):
    ...
```
At the call site, `*cart` unpacks a list/tuple into positional args, and `**meta` unpacks a dict into keyword args!

> [!CAUTION]
> **The Mutable Default Argument Trap (Classic Bug!):**
> Python evaluates default argument values **ONCE when `def` executes**, storing them on `func.__defaults__` — NOT on every function call!
> ```python
> def add_item(item, bucket=[]):   # BAD: `bucket` is created ONCE and reused forever!
>     bucket.append(item)
>     return bucket
> ```
> **Always use `None` as a sentinel:**
> ```python
> def add_item(item, bucket=None):
>     if bucket is None:
>         bucket = []
>     bucket.append(item)
>     return bucket
> ```

---

## 3. Recursion & Call Stack Frames

Every function call pushes a **stack frame** holding its own local variables and return address:

```text
  factorial(4)
   -> calls factorial(3)
       -> calls factorial(2)
           -> calls factorial(1)  [Base Case: returns 1]
       <- returns 2 * 1 = 2
   <- returns 3 * 2 = 6
  <- returns 4 * 6 = 24
```

- **Two mandatory parts:** (1) Base case that stops recursion, (2) Recursive step moving strictly toward the base case.
- **Stack limit:** Python caps recursion at ~1000 frames (`sys.getrecursionlimit()`) to prevent crashing C memory, raising `RecursionError`.
- **Memoization:** Caching results (like `memo` dict in Fibonacci, or `@functools.lru_cache`) turns exponential $O(2^n)$ naive recursion into linear $O(n)$!

---

## 4. Variable Scope: The LEGB Rule

When you reference a variable name inside a function, Python searches 4 scopes in order and uses the **first** match:

1. **L — Local:** Inside the current function.
2. **E — Enclosing:** Inside outer enclosing functions (for nested functions).
3. **G — Global:** Top-level of the current `.py` module.
4. **B — Built-in:** Preloaded Python names (`len`, `sum`, `int`, `Exception`).

### Two Key Rules That Surprise Learners
- **Assignment creates a local variable automatically!**
  If a module has `x = 10`, and inside a function you write `print(x); x = 20`, Python sees `x = 20` at compile time, marks `x` as **Local**, and crashes on `print(x)` with `UnboundLocalError`!
- Use **`global x`** to rebind a Global variable, or **`nonlocal x`** inside a nested function to rebind an Enclosing variable. *(Never name variables `list`, `sum`, or `id` — that shadows Built-ins!)*

---

## 5. First-Class Functions, Closures & `lambda`

### 5.1 Closures
Because functions are objects, a function can return another function. When the inner function uses variables from the outer function, Python attaches those variables in **closure cells** (`fn.__closure__`) so they stay alive even after the outer function finishes!

### 5.2 The Loop Late-Binding Trap
```python
funcs = [lambda: i for i in range(3)]
# Every lambda looks up `i` WHEN CALLED, after the loop finished (`i == 2`)!
[f() for f in funcs]   # [2, 2, 2]
```
**Fix:** Bind `i`'s current value as a default parameter: `[lambda val=i: val for i in range(3)]` -> `[0, 1, 2]`.

### 5.3 `lambda` & Functional Helpers
- `lambda args: single_expr` is great for short callbacks like `sorted(users, key=lambda u: u["score"])`.
- `map(fn, seq)` and `filter(pred, seq)` return lazy iterators; list/generator comprehensions are usually clearer and more Pythonic.
- `any(iterable)` stops at the first truthy item; `all(iterable)` stops at the first falsy item.

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Why does <code>x = 10; def f(): print(x); x = 5</code> raise <code>UnboundLocalError</code>?</strong></summary>

Because `x = 5` appears anywhere inside `f`, Python treats `x` as **local** throughout all of `f`. When `print(x)` runs before `x = 5`, the local `x` doesn't have a value yet.
</details>

<details>
<summary><strong>2. What is the difference between <code>*args</code> in a definition vs <code>*items</code> in a call?</strong></summary>

In `def f(*args):`, `*` **packs** extra positional arguments into a tuple. In `f(*items)`, `*` **unpacks** a sequence into separate positional arguments.
</details>
