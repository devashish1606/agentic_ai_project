"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             02. SCOPE (LEGB), CLOSURES, LAMBDA & FUNCTIONAL TOOLS            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  LEGB LOOKUP CHAIN:
    Local (inner fn) ──▶ Enclosing (outer fn) ──▶ Global (module) ──▶ Built-in (`len`)

  CLOSURES & LATE-BINDING TRAP:
   ├── Closure: inner function remembers enclosing variables after outer returns
   └── Trap: `[lambda: i for i in range(3)]` all return 2! Bind via `lambda i=i: i`

  -> Full visual guide: see `05_functions_and_functional_programming/THEORY.md`
"""

from functools import reduce


# ==============================================================================
# 1. LEGB RULE, global & nonlocal
# ==============================================================================
COUNTER = 0  # Global scope


def legb_demo():
    print("--- 1. LEGB Scope ---")
    label = "Enclosing"

    def inner():
        nonlocal label
        local_val = "Local"
        label = "Modified by inner via nonlocal"
        print("Inside inner ->", local_val, "|", label, "| len is Built-in:", len("abc"))

    inner()
    print("After inner -> enclosing label is now:", label)

    global COUNTER
    COUNTER += 1
    print("Global COUNTER incremented to:", COUNTER)


# ==============================================================================
# 2. CLOSURES & LATE-BINDING PITFALL
# ==============================================================================
def make_multiplier(factor):
    """Return a function that remembers `factor` (a closure)."""
    def multiply(number):
        return number * factor
    return multiply


def closures_demo():
    print("\n--- 2. Closures ---")
    double = make_multiplier(2)
    triple = make_multiplier(3)
    print("double(7) =", double(7), "| triple(7) =", triple(7))
    print("Closure cell contents:", [cell.cell_contents for cell in triple.__closure__])

    # Classic pitfall: closures inside a loop capture the VARIABLE, not its value!
    buggy_funcs = [lambda: i for i in range(3)]
    print("Late binding pitfall:", [fn() for fn in buggy_funcs])  # [2, 2, 2]!

    # Fix: bind current value via default argument
    fixed_funcs = [lambda val=i: val for i in range(3)]
    print("Fixed binding       :", [fn() for fn in fixed_funcs])  # [0, 1, 2]


# ==============================================================================
# 3. LAMBDA, SORTING KEYS, MAP, FILTER, REDUCE, ANY/ALL
# ==============================================================================
def functional_tools_demo():
    print("\n--- 3. Lambda & Functional Tools ---")
    students = [
        {"name": "Asha", "marks": 88},
        {"name": "Ravi", "marks": 95},
        {"name": "Neha", "marks": 76},
    ]

    # Sort dicts by marks descending
    ranked = sorted(students, key=lambda s: s["marks"], reverse=True)
    print("Ranked:", [f"{s['name']}({s['marks']})" for s in ranked])

    nums = [1, 2, 3, 4, 5, 6]
    doubled = list(map(lambda x: x * 2, nums))
    evens = list(filter(lambda x: x % 2 == 0, nums))
    product = reduce(lambda acc, x: acc * x, nums, 1)

    print("map (x*2)   :", doubled)
    print("filter(even):", evens)
    print("reduce(prod):", product)
    print("any > 5?    :", any(n > 5 for n in nums))
    print("all > 0?    :", all(n > 0 for n in nums))


def main():
    legb_demo()
    closures_demo()
    functional_tools_demo()


if __name__ == "__main__":
    main()
