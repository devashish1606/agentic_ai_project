# 04. Built-in Data Structures — Deep Dive & Revision Guide

> **Goal:** Understand how `list`, `tuple`, `set`, and `dict` work in memory, their time complexity trade-offs (`O(1)` vs `O(n)`), shallow vs deep copy bugs, and when to reach for `collections` helpers.

### Files in This Module
- [`01_lists_and_comprehensions.py`](01_lists_and_comprehensions.py) — Dynamic arrays, sorting, shallow vs deep copy, list comprehensions
- [`02_tuples_and_unpacking.py`](02_tuples_and_unpacking.py) — Singletons, unpacking, `namedtuple`, tuples as dict keys
- [`03_sets_and_frozensets.py`](03_sets_and_frozensets.py) — Deduplication, set algebra, `frozenset`
- [`04_dictionaries_and_collections.py`](04_dictionaries_and_collections.py) — Hash tables, dict views, `Counter`, `defaultdict`

---

## 1. Choosing the Right Data Structure

| Type | Syntax | Ordered? | Mutable? | Duplicates? | `x in container` | Best For |
|---|---|---|---|---|---|---|
| `list` | `[1, 2]` | Yes | Yes | Yes | O(n) | Ordered collection you grow/modify |
| `tuple` | `(1, 2)` | Yes | No | Yes | O(n) | Fixed record, safe data, dict keys |
| `set` | `{1, 2}` | No | Yes | No | **O(1)** | Uniqueness, fast membership, set math |
| `dict` | `{"a": 1}` | Insertion (3.7+) | Yes | Keys: No | **O(1)** (keys) | Fast key-to-value lookup |

> [!WARNING]
> **The `{}` Trap:** `{}` creates an empty **`dict`**, NOT a `set`! Always write `set()` for an empty set.

---

## 2. Lists: Internals & Copy Traps

### 2.1 How Lists Work Under the Hood
A Python `list` is a **dynamic array of pointers** to heap objects (not values stored directly side-by-side like a C `int[]`, which is why one list can hold `[1, "hi", 3.5]`).
- **O(1):** Indexing `lst[i]`, `.append(x)` (amortized; Python over-allocates capacity slightly so every append doesn't reallocate), `.pop()` from end.
- **O(n):** `.insert(0, x)` and `.pop(0)` must shift every remaining pointer; `x in lst` scans element by element. *(If you frequently pop from the left, use `collections.deque` -> O(1)!)*

### 2.2 In-Place Mutators Return `None`
Methods like `.sort()`, `.append()`, `.reverse()` mutate the list directly and return **`None`**:
```python
nums = [3, 1, 2]
bad = nums.sort()      # bad is None! (nums is now [1, 2, 3])
good = sorted(nums)    # returns a NEW sorted list, leaves `nums` untouched
```

### 2.3 Aliasing vs Shallow Copy vs Deep Copy

Suppose `a = [[1, 2], [3, 4]]`. Look closely at what happens to the **inner lists**:

```text
  1) b = a  (ALIASING)
     Both `a` and `b` point to the exact same outer list AND inner lists.

  2) b = a.copy()  or  a[:]  (SHALLOW COPY)
     `b` is a NEW outer list,
     BUT b[0] and a[0] STILL point to the SAME inner list [1, 2]!
     So `b[0].append(99)` STILL changes `a[0]`!

  3) b = copy.deepcopy(a)  (DEEP COPY)
     Recursively duplicates the outer list AND every nested object inside.
     Changing `b[0]` NEVER touches `a[0]`.
```

### 2.4 The `[[0] * 3] * 3` 2D Matrix Bug
`row = [0] * 3` is fine (`0` is immutable). Multiplying `[row] * 3` copies the **same row pointer 3 times**:
```python
bad = [[0] * 3] * 3
bad[0][0] = 1
# bad becomes [[1, 0, 0], [1, 0, 0], [1, 0, 0]]!

good = [[0] * 3 for _ in range(3)]  # Creates 3 distinct inner lists
```

---

## 3. Tuples: Immutability Nuances & Unpacking

- **Comma makes the tuple:** `(42)` is integer `42`; `(42,)` is a 1-item tuple. `x = 1, 2` is also a tuple!
- **Mutable items inside a tuple:** A tuple prevents reassigning slots (`t[0] = ...` fails), but if `t = ("Asha", [80, 90])`, `t[1].append(95)` succeeds because the `list` itself is mutable while the tuple's reference to it didn't change.
- **Starred unpacking:** `first, *middle, last = [10, 20, 30, 40]` sets `first=10`, `middle=[20, 30]`, `last=40`.
- **`collections.namedtuple`:** Gives readable names (`p.x`, `p.y`) with tuple immutability.

---

## 4. Sets, Dictionaries & Hash Tables

### Why Must Set Elements & Dict Keys Be Hashable?
Both `set` and `dict` are implemented as **hash tables**:
1. Python computes `h = hash(key)` to jump straight to a slot in an internal array — that is why lookup (`in`, `d[key]`) takes **O(1)** time regardless of whether there are 10 items or 10 million!
2. If a mutable object (like a `list`) were allowed as a key and later mutated, its hash would change and Python could never find it again!
3. Therefore, only **hashable (immutable)** objects can be `dict` keys or `set` items: `int`, `str`, `float`, `frozenset`, and `tuple` (only if all items inside the tuple are also hashable!).

### Safe Operations Cheat Sheet
- **Set removal:** `s.remove(x)` crashes with `KeyError` if missing; `s.discard(x)` safely does nothing.
- **Dict lookup:** `d[k]` crashes with `KeyError` if missing; `d.get(k, default)` returns `default` without modifying `d`.
- **Dict views:** `.keys()`, `.values()`, `.items()` are **live views** — if you add a key later, an existing `keys_view` sees it automatically without copying.
- **`collections.Counter`:** Counts frequencies in one pass (`Counter(words).most_common(2)`).
- **`collections.defaultdict(list)`:** Automatically initializes missing keys with `[]` when accessed for clean grouping.

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Can a tuple like <code>([1, 2], 3)</code> be used as a dictionary key?</strong></summary>

**No!** Even though the outer object is a `tuple`, it contains a mutable `list`, so `hash(([1, 2], 3))` raises `TypeError: unhashable type: 'list'`.
</details>

<details>
<summary><strong>2. Why is <code>x in my_set</code> dramatically faster than <code>x in my_list</code> for 1,000,000 items?</strong></summary>

`my_list` scans sequentially from index 0 (`O(n)`, up to 1,000,000 checks). `my_set` hashes `x` and jumps directly to its bucket (`O(1)` average, ~1 step).
</details>

<details>
<summary><strong>3. What does <code>my_list = my_list.append(5)</code> do?</strong></summary>

`.append()` mutates `my_list` in place and returns `None`, so reassigning overwrites `my_list` with `None`! Just write `my_list.append(5)`.
</details>
