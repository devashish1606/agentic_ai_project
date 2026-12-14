"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           02. VARIABLES, REFERENCES & PYTHON'S MEMORY MODEL                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

  MENTAL MODEL: Variables are LABELS (references), NOT storage boxes!

    Step 1: x = [1, 2, 3]     ==>   x ──▶ [1, 2, 3]
    Step 2: y = x             ==>   x ──▶ [1, 2, 3] ◀── y   (SAME object!)
    Step 3: y.append(4)       ==>   x ──▶ [1, 2, 3, 4] ◀── y
    Step 4: y = [9, 9]        ==>   x ──▶ [1, 2, 3, 4]   |   y ──▶ [9, 9]

  `==` vs `is`:
   ├── a == b  : Value equality ("Do both have equal contents?")
   └── a is b  : Identity (`id(a) == id(b)` — "Exact same object in memory?")
                 Rule: Use `==` for values; use `is` ONLY for None/True/False.

  MUTABLE vs IMMUTABLE:
   ├── Immutable (int, float, bool, str, tuple, frozenset) -> new object on edit
   └── Mutable   (list, dict, set, bytearray, objects)     -> edits same object

  -> Deep visual explanation + self-check: `01_python_fundamentals/THEORY.md`
"""

import keyword


# ==============================================================================
# 1. REFERENCES, id(), AND REBINDING
# ==============================================================================
def memory_model_demo():
    print("--- 1. References & id() ---")
    x = [1, 2, 3]
    y = x  # `y` is an alias pointing to the SAME list object

    print(f"id(x) = {id(x)}, id(y) = {id(y)}, x is y -> {x is y}")

    # Mutating through `y` is visible through `x`
    y.append(4)
    print("After y.append(4):")
    print("  x =", x)
    print("  y =", y)

    # Rebinding `y = [...]` creates a BRAND NEW list; `x` keeps the old one
    y = [1, 2, 3, 4]
    print("After y = [1, 2, 3, 4] (new object):")
    print(f"  x == y -> {x == y} (same contents)")
    print(f"  x is y -> {x is y} (different memory addresses!)")


# ==============================================================================
# 2. IMMUTABILITY VS MUTABILITY IN ACTION
# ==============================================================================
def mutability_demo():
    print("\n--- 2. Mutability vs Immutability ---")

    # Immutable `int`: `n += 1` creates a new int object and moves label `n`
    n = 100
    old_id = id(n)
    n = n + 1
    print(f"int  before id={old_id}, after n+=1     id={id(n)}, same object? {old_id == id(n)}")

    # Immutable `str`: concatenation creates a new string object
    s = "py"
    old_s_id = id(s)
    s += "thon"
    print(f"str  before id={old_s_id}, after s+='thon' id={id(s)}, same object? {old_s_id == id(s)}")

    # Mutable `list`: `.append()` modifies the existing object in place
    nums = [10, 20]
    old_list_id = id(nums)
    nums.append(30)
    print(f"list before id={old_list_id}, after append   id={id(nums)}, same object? {old_list_id == id(nums)}")


# ==============================================================================
# 3. ASSIGNMENT PATTERNS, SWAPPING & UNPACKING
# ==============================================================================
def assignment_patterns():
    print("\n--- 3. Assignment & Unpacking ---")

    # Chained assignment (safe for immutables like 0)
    a = b = c = 0
    print("Chained:", a, b, c)

    # TRAP: Chained assignment on mutable objects shares ONE list!
    p = q = []
    p.append(99)
    print("Pitfall `p = q = []` -> q also became:", q)

    # Pythonic swap: RHS (y, x) evaluates into a tuple, then unpacks left-to-right
    x, y = 10, 20
    x, y = y, x
    print("Swapped x, y:", x, y)

    # Starred unpacking captures remaining items into a list
    first, *middle, last = [1, 2, 3, 4, 5]
    print("Extended unpacking:", f"{first=}, {middle=}, {last=}")

    # `_` by convention means "I intentionally ignore this value"
    name, _, role = ("Asha", 999, "Admin")
    print("Ignored middle:", name, role)


# ==============================================================================
# 4. STRONG TYPING & RESERVED KEYWORDS
# ==============================================================================
def strong_typing_and_keywords():
    print("\n--- 4. Strong Typing & Keywords ---")
    try:
        _ = "5" + 3  # Python is dynamic, yet STRONG: refuses silent str+int coercion
    except TypeError as exc:
        print("Strong typing caught:", type(exc).__name__, "-", exc)

    print(f"Python has {len(keyword.kwlist)} reserved keywords. First 10: {keyword.kwlist[:10]}")


def main():
    memory_model_demo()
    mutability_demo()
    assignment_patterns()
    strong_typing_and_keywords()


if __name__ == "__main__":
    main()
