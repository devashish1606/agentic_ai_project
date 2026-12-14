"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                   02. CREATING & USING CUSTOM PACKAGES                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

  PACKAGE LAYOUT:
    06_modules_and_packages/
     ├── 02_using_custom_package.py
     └── my_package/
          ├── __init__.py      ◀── exposes public API (`__all__`)
          ├── math_utils.py
          └── string_utils.py

  IMPORTS: Absolute (`from my_package.math_utils import ...`) vs
           Relative (`from .math_utils import ...` — inside package only!)

  -> Full visual guide: see `06_modules_and_packages/THEORY.md`
"""

import my_package
from my_package import clamp, is_prime, slugify
from my_package.math_utils import is_prime as direct_is_prime


def main():
    print("--- Using Custom Package `my_package` ---")
    print("Package version:", my_package.__version__)
    print("Primes up to 20:", [n for n in range(1, 21) if is_prime(n)])
    print("clamp(120, 0, 100):", clamp(120, 0, 100))
    print("direct_is_prime(29):", direct_is_prime(29))
    print("slugify:", slugify("Python Basics: Revision & Notes!"))


if __name__ == "__main__":
    main()
