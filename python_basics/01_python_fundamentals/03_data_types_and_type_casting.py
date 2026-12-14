"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             03. DATA TYPES, PRECISION, TRUTHINESS & CASTING                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

  SCALAR TYPES AT A GLANCE:
  ┌──────────┬─────────────────────────────────────────┬──────────────────────┐
  │ int      │ Unlimited precision integers            │ 42, -7, 1_000, 0xFF  │
  │ float    │ 64-bit IEEE-754 decimal approximations  │ 3.14, 1e-5, inf, nan │
  │ complex  │ Real + Imaginary (`j`)                  │ 3 + 4j               │
  │ bool     │ Subclass of int (`True==1, False==0`)   │ True, False          │
  │ NoneType │ Absence of a value (singleton)          │ None                 │
  └──────────┴─────────────────────────────────────────┴──────────────────────┘

  TRUTHINESS CHEAT SHEET (`bool(x)`):
  ┌───────────────────────────┬────────────────────────────────────────────────┐
  │ ALWAYS FALSY              │ None, False, 0, 0.0, 0j, "", [], (), {}, set() │
  │ EVERYTHING ELSE IS TRUTHY │ "False", " ", [0], -1, {"a": 0}, custom objs   │
  └───────────────────────────┴────────────────────────────────────────────────┘

  -> Full visual guide: see `01_python_fundamentals/THEORY.md`
"""

from decimal import Decimal
import math
import sys


# ==============================================================================
# 1. NUMERIC TYPES & PRECISION
# ==============================================================================
def numeric_types_demo():
    print("--- 1. Numeric Types ---")

    # Arbitrary-precision ints: never overflow like 32/64-bit C ints!
    big_int = 2 ** 100
    print("2**100 =", big_int)
    print("Underscore readability:", 1_000_000_000)
    print("Bases (all equal 10):", 0b1010, 0o12, 0xA)

    # IEEE-754 float inaccuracy & how to handle it properly
    print("0.1 + 0.2 =", 0.1 + 0.2)
    print("0.1 + 0.2 == 0.3 ->", (0.1 + 0.2) == 0.3)
    print("math.isclose(0.1 + 0.2, 0.3) ->", math.isclose(0.1 + 0.2, 0.3))
    print("Exact Decimal('0.1') + Decimal('0.2') =", Decimal("0.1") + Decimal("0.2"))

    # Special float values: NaN is never equal to anything, even itself!
    inf = float("inf")
    nan = float("nan")
    print("inf > 1e308:", inf > 1e308, "| nan == nan:", nan == nan)

    # Complex numbers
    z = 3 + 4j
    print(f"Complex {z}: real={z.real}, imag={z.imag}, magnitude={abs(z)}")
    print("sys.float_info.max =", sys.float_info.max)


# ==============================================================================
# 2. BOOLEAN AS INT SUBCLASS & NONE
# ==============================================================================
def bool_and_none_demo():
    print("\n--- 2. bool & None ---")
    print("issubclass(bool, int):", issubclass(bool, int))
    print("True + True + False =", True + True + False)

    # Because True == 1, summing booleans counts matching items cleanly
    scores = [85, 42, 91, 60, 77]
    passed_count = sum(s >= 60 for s in scores)
    print("Students passed (>=60):", passed_count)

    result = None
    print("None type:", type(result).__name__, "| is None:", result is None)


# ==============================================================================
# 3. TRUTHINESS & FALSINESS
# ==============================================================================
def truthiness_demo():
    print("\n--- 3. Truthiness ---")
    samples = [0, 0.0, "", "False", " ", [], [0], {}, set(), None, -5]
    for item in samples:
        print(f"bool({item!r:8}) -> {bool(item)}")


# ==============================================================================
# 4. IMPLICIT & EXPLICIT TYPE CASTING
# ==============================================================================
def type_casting_demo():
    print("\n--- 4. Type Casting ---")

    # Implicit widening: int + float -> float
    mixed = 5 + 2.5
    print("5 + 2.5 =", mixed, type(mixed).__name__)

    # int() TRUNCATES toward zero; round() uses banker's rounding (nearest even)
    print("int(7.9) =", int(7.9), "| int(-7.9) =", int(-7.9))
    print("round(7.5) =", round(7.5), "| round(8.5) =", round(8.5))

    # Base conversions
    print("int('1011', 2) =", int("1011", 2))
    print("int('FF', 16)  =", int("FF", 16))
    print("bin/oct/hex(42):", bin(42), oct(42), hex(42))

    # Pitfall: int("12.5") raises ValueError; convert to float first!
    try:
        int("12.5")
    except ValueError as err:
        print("int('12.5') raises ValueError:", err)
    print("int(float('12.5')) =", int(float("12.5")))


def main():
    numeric_types_demo()
    bool_and_none_demo()
    truthiness_demo()
    type_casting_demo()


if __name__ == "__main__":
    main()
