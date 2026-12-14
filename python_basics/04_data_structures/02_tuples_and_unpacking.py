"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                02. TUPLES, PACKING/UNPACKING & NAMEDTUPLES                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

  KEY RULES:
   ├── Single-item tuple MUST have a trailing comma: `(42,)` (NOT `(42)`!)
   ├── Immutable references, yet mutable items INSIDE (e.g., list) can still mutate
   ├── Hashable (can be `dict` keys) ONLY if all elements inside are hashable
   └── `collections.namedtuple` adds clean attribute access (`p.x`, `p.y`)

  -> Full visual guide: see `04_data_structures/THEORY.md`
"""

from collections import namedtuple


# ==============================================================================
# 1. CREATION, SINGLETON SYNTAX & IMMUTABILITY NUANCE
# ==============================================================================
def tuple_basics():
    print("--- 1. Tuple Basics ---")
    not_a_tuple = (42)
    single_tuple = (42,)
    implicit_tuple = 10, 20, 30  # parentheses are optional; comma makes the tuple!

    print(f"(42) -> {type(not_a_tuple).__name__} | (42,) -> {type(single_tuple).__name__}")
    print("Implicit tuple:", implicit_tuple, "| count(20):", implicit_tuple.count(20))

    # Tuple containing a mutable list
    record = ("Asha", [85, 90])
    record[1].append(95)  # allowed: list itself mutates, tuple's reference didn't change
    print("Tuple with mutated inner list:", record)


# ==============================================================================
# 2. PACKING, UNPACKING & RETURNING MULTIPLE VALUES
# ==============================================================================
def min_max_avg(numbers):
    """Functions returning multiple values actually return a packed tuple."""
    return min(numbers), max(numbers), sum(numbers) / len(numbers)


def unpacking_demo():
    print("\n--- 2. Packing & Unpacking ---")
    scores = [72, 88, 95, 64, 91]
    low, high, avg = min_max_avg(scores)
    print(f"low={low}, high={high}, avg={avg:.2f}")

    # Extended starred unpacking
    head, *body, tail = (100, 200, 300, 400, 500)
    print(f"head={head}, body={body}, tail={tail}")


# ==============================================================================
# 3. NAMEDTUPLE & TUPLE AS DICT KEY
# ==============================================================================
def namedtuple_and_keys():
    print("\n--- 3. namedtuple & Hashable Keys ---")
    Point = namedtuple("Point", ["x", "y"])
    p = Point(3, 4)
    print(f"Point: {p} -> x={p.x}, y={p.y}, p[0]={p[0]}")

    # Tuples as dictionary keys (impossible with lists!)
    grid_values = {
        (0, 0): "Origin",
        (1, 2): "Treasure",
    }
    print("Lookup (1, 2):", grid_values[(1, 2)])


def main():
    tuple_basics()
    unpacking_demo()
    namedtuple_and_keys()


if __name__ == "__main__":
    main()
