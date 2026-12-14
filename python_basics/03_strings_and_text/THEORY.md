# 03. Strings & Text Processing — Deep Dive & Revision Guide

> **Goal:** Master how Python represents Unicode text, why string immutability shapes performance, how negative/stepped slicing works, and how to format text cleanly with f-strings.

### Files in This Module
- [`01_strings_indexing_and_slicing.py`](01_strings_indexing_and_slicing.py) — Unicode (`ord`/`chr`), raw strings, indexing, slicing, immutability
- [`02_string_methods_and_formatting.py`](02_string_methods_and_formatting.py) — Search, `split`/`join`, validators, f-string format mini-language

---

## 1. What a String Actually Is (Unicode & Immutability)

In Python 3, `str` is an **immutable sequence of Unicode code points** (UTF-8 / compact internal representation in CPython).
- There is **no separate `char` type** — `"A"` is simply a `str` of length `1`.
- Every character has a unique integer code point:
  - `ord("A")` -> `65`, `ord("a")` -> `97`, `ord("0")` -> `48`
  - `chr(65)` -> `"A"`

### Why Immutability Matters (and the Loop Concatenation Trap)
Because a `str` cannot be modified after creation:
- `s[0] = "H"` raises `TypeError`.
- Calling `s.upper()` or `s.replace("a", "b")` leaves `s` untouched and returns a **new string** — you must assign the result (`s = s.upper()`).
- **Performance rule:** Building a large string inside a loop with `result += piece` can allocate repeated intermediate copies. Instead, collect pieces in a list and join once at the end: `"".join(pieces)` (O(n)).

---

## 2. Indexing & Slicing Deep Dive

Consider `word = "PYTHON"`:

```text
  Index (+):    0     1     2     3     4     5
              [ P ] [ Y ] [ T ] [ H ] [ O ] [ N ]
  Index (-):   -6    -5    -4    -3    -2    -1
```

### How `s[start : stop : step]` Works
1. **`start`** is **inclusive** (defaults to `0` when `step > 0`, or `-1` when `step < 0`).
2. **`stop`** is **exclusive** — slicing stops *just before* reaching `stop`.
3. **`step`** is the stride (`1` = forward by 1, `2` = skip every other char, `-1` = step backward).

| Expression on `"PYTHON"` | Output | Step-by-Step Reason |
|---|---|---|
| `word[0:3]` | `"PYT"` | Indices `0, 1, 2` (stops before `3`) |
| `word[2:]` | `"THON"` | Index `2` through the end |
| `word[-3:]` | `"HON"` | Starts 3 from the end (`-3, -2, -1`) |
| `word[::2]` | `"PTO"` | Indices `0, 2, 4` |
| `word[::-1]` | `"NOHTYP"` | Negative step walks right-to-left |
| `word[4:1:-1]` | `"OHT"` | Walks backward: `4 ('O'), 3 ('H'), 2 ('T')`, stops before `1` |

> [!NOTE]
> **Indexing vs Slicing Out-of-Bounds:**
> `word[99]` raises `IndexError`, whereas `word[2:99]` silently clamps to the end of the string (`"THON"`).

---

## 3. Escape Sequences vs Raw Strings (`r"..."`)

Inside normal strings, `\` triggers special characters (`\n` newline, `\t` tab, `\\` literal backslash).
- Prefixing `r"..."` creates a **raw string** where backslashes stay literal — essential for **Regular Expressions** (`r"\d+\s"`) and Windows paths (`r"C:\new_folder\test"`).
- *One quirk:* A raw string cannot end with an odd number of backslashes (e.g., `r"abc\"` is invalid because `\"` escapes the closing quote).

---

## 4. Key String Methods & Subtle Differences

### 4.1 `.split()` vs `.split(" ")`
This subtle difference trips up many students:
- **`s.split()` (no argument):** Splits on **any run of whitespace** (spaces, tabs, newlines) AND strips leading/trailing whitespace, returning **no empty strings**:
  `"  a   b\tc  ".split()` -> `['a', 'b', 'c']`
- **`s.split(",")` (explicit delimiter):** Splits strictly on each delimiter and **preserves empty fields**:
  `"101,,CS".split(",")` -> `['101', '', 'CS']`

### 4.2 `.find(sub)` vs `.index(sub)`
- `.find(sub)` returns the lowest index, or **`-1`** if not found.
- `.index(sub)` returns the lowest index, or raises **`ValueError`** if not found.

> [!WARNING]
> **Never write `if s.find("py"):`!**
> If `"py"` is at index `0`, `.find()` returns `0` — which is **falsy**! Always check `if "py" in s:` (most Pythonic) or `if s.find("py") != -1:`.

### 4.3 `sep.join(iterable)`
Joins an iterable of strings with `sep` between items. Every element **must** already be a `str` (`"-".join([1, 2])` raises `TypeError` — convert first with `[str(x) for x in nums]`).

### 4.4 `.lower()` vs `.casefold()`
`.lower()` works for ASCII; `.casefold()` is stronger Unicode lowercase matching (e.g., German `"ß".casefold() == "ss"`), making it ideal for case-insensitive search.

---

## 5. f-String Formatting Mini-Language

Syntax inside curly braces: `{value : [fill][align][sign][0][width][,][.precision][type]}`

- **Alignment:** `<` (left), `>` (right), `^` (center)
- **Numbers:**
  - `f"{1250000:,.2f}"` -> `"1,250,000.00"` (comma grouping + 2 decimals)
  - `f"{42:05d}"` -> `"00042"` (zero-padded width 5)
  - `f"{0.874:.1%}"` -> `"87.4%"` (multiplies by 100 + appends `%`)
  - `f"{255:#x}"` -> `"0xff"` | `f"{255:08b}"` -> `"11111111"`
- **Debug shorthand (Python 3.8+):** `f"{score=}"` prints `"score=95"`.

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Why is <code>if s.find("cat"):</code> a bug when <code>s = "caterpillar"</code>?</strong></summary>

`s.find("cat")` returns `0` (found at index 0), and `bool(0)` is `False`! Use `if "cat" in s:` instead.
</details>

<details>
<summary><strong>2. What does <code>"  hi   there  ".split()</code> return vs <code>"  hi   there  ".split(" ")</code>?</strong></summary>

`.split()` returns `['hi', 'there']` (collapses whitespace runs). `.split(" ")` splits strictly on every single space, returning `['', '', 'hi', '', '', 'there', '', '']`.
</details>
