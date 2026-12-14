# 06. Modules & Packages — Deep Dive & Revision Guide

> **Goal:** Understand how Python discovers and caches modules (`sys.path`, `sys.modules`), why `if __name__ == "__main__":` is essential, and how multi-file packages work.

### Files in This Module
- [`01_modules_and_import_system.py`](01_modules_and_import_system.py) — `sys.path`, `sys.modules`, `__name__`, standard library tour
- [`02_using_custom_package.py`](02_using_custom_package.py) — Importing from the custom `my_package/` directory
- [`my_package/__init__.py`](my_package/__init__.py) — Package initializer & `__all__`

---

## 1. Module vs Package

- **Module:** Any single `.py` file (e.g., `math_utils.py`).
- **Package:** A directory of modules containing `__init__.py` (e.g., `my_package/`), allowing structured namespaces like `my_package.math_utils`.

---

## 2. What Happens When You Write `import xyz`?

```mermaid
flowchart TD
    A["import xyz"] --> B{"Is xyz in sys.modules?"}
    B -->|Yes| C["Return cached module"]
    B -->|No| D["Search sys.path folders"]
    D --> E["Compile & execute xyz.py once"]
    E --> F["Store in sys.modules & bind name"]
```

1. **Cache Check (`sys.modules`):** Python checks a global dictionary of already-imported modules. If present, it reuses it immediately without re-running the file!
2. **Path Search (`sys.path`):** Searches in strict order:
   1. The folder of the script you ran (or current working directory).
   2. `PYTHONPATH` directories (if set).
   3. Python's standard library and installed `site-packages`.
3. **Top-Level Execution:** The first time a module is imported, its top-level code runs from top to bottom.

> [!WARNING]
> **Shadowing Standard Library Modules (Very Common Bug!):**
> Never name your own file `random.py`, `math.py`, `json.py`, or `email.py`! Because Python checks your script's directory **first** in `sys.path`, `import random` will import *your* file instead of Python's built-in module!

---

## 3. Why `if __name__ == "__main__":` Matters

Every module has a built-in `__name__` variable set automatically by Python:
- Run directly (`python3 utils.py`) -> `__name__ == "__main__"`
- Imported (`import utils`) -> `__name__ == "utils"`

Putting your tests or demo calls inside `if __name__ == "__main__":` makes a file work both as a **standalone program** and as a **clean reusable library** without printing demo output when imported!

---

## 4. Import Styles & Absolute vs Relative Imports

| Style | Example | Recommendation |
|---|---|---|
| Module import | `import math` -> `math.sqrt(9)` | **Best** for clarity; zero name collisions |
| Aliased import | `import datetime as dt` | Great for long names or standard aliases (`np`, `pd`) |
| Selective import | `from math import sqrt, pi` | Good when using a few functions repeatedly |
| Wildcard import | `from math import *` | **Avoid!** Hides where names come from & overwrites variables silently |

### Inside a Package (`my_package/`)
- **Absolute import:** `from my_package.math_utils import is_prime` (always unambiguous).
- **Relative import:** `from .math_utils import is_prime` (`.` = current package, `..` = parent package).
  - *Gotcha:* Relative imports only work when imported as part of a package — running `python3 my_package/math_utils.py` directly breaks relative imports unless you run `python3 -m my_package.math_utils` from the parent folder.

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. If two files in your program both write <code>import config</code>, does <code>config.py</code> execute twice?</strong></summary>

**No!** It executes once on the first import and is cached in `sys.modules`. The second import gets the already-loaded module object.
</details>

<details>
<summary><strong>2. Why does creating a file named <code>json.py</code> break <code>import json</code>?</strong></summary>

Because `sys.path[0]` is your current script folder, Python finds your local `json.py` before the standard library's `json` module!
</details>
