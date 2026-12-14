"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              01. MODULES, IMPORT SYSTEM & STANDARD LIBRARY TOUR              ║
╚══════════════════════════════════════════════════════════════════════════════╝

  IMPORT RESOLUTION FLOW:
    `import mod` ─▶ in `sys.modules`? ─(yes)─▶ reuse cached module
                         │ (no)
                         ▼
                  Search `sys.path` (1. script dir -> 2. PYTHONPATH -> 3. stdlib/site)
                  Execute module once & cache in `sys.modules`!

  `if __name__ == "__main__":` -> True ONLY when run directly, False when imported!

  -> Full visual guide: see `06_modules_and_packages/THEORY.md`
"""

import datetime
import math
import os
import random
import sys


def import_internals_demo():
    print("--- 1. Module Internals & sys.path ---")
    print("Current __name__:", __name__)
    print("Python version  :", sys.version.split()[0])
    print("First 2 sys.path entries:", sys.path[:2])
    print("Is 'math' cached in sys.modules?", "math" in sys.modules)


def standard_library_tour():
    print("\n--- 2. Standard Library Highlights ---")
    # math
    print(f"sqrt(144)={math.sqrt(144)}, ceil(4.2)={math.ceil(4.2)}, gcd(48, 18)={math.gcd(48, 18)}")

    # random (deterministic seed for reproducible revision output)
    random.seed(42)
    sample = random.sample(range(1, 50), 5)
    print("Random sample (seed=42):", sample, "| Choice:", random.choice(["A", "B", "C"]))

    # datetime
    now = datetime.datetime.now()
    today = datetime.date.today()
    next_week = today + datetime.timedelta(days=7)
    print("Now:", now.strftime("%Y-%m-%d %H:%M"), "| +7 days:", next_week)

    # os.path / pathlib
    print("Current working dir:", os.getcwd())


def main():
    import_internals_demo()
    standard_library_tour()


if __name__ == "__main__":
    main()
