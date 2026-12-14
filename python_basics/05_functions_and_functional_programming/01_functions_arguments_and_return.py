"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             01. FUNCTIONS, PARAMETERS, *args/**kwargs & RECURSION            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  SIGNATURE ORDER:  def f(pos_or_kw, default=0, *args, kw_only, **kwargs):
                          ─────────  ─────────  ─────  ───────  ────────
                                                 tuple            dict

  MUTABLE DEFAULT TRAP:
   ├── BAD:  `def add(x, lst=[]):`   (same list shared across ALL calls!)
   └── GOOD: `def add(x, lst=None):` (create `lst = []` inside body if None)

  -> Full visual guide: see `05_functions_and_functional_programming/THEORY.md`
"""


# ==============================================================================
# 1. MUTABLE DEFAULT ARGUMENT TRAP & FIX
# ==============================================================================
def buggy_append(item, items=[]):
    """DANGER: `items` is shared across every call that omits it!"""
    items.append(item)
    return items


def safe_append(item, items=None):
    """CORRECT: create a fresh list inside the body when `items` is None."""
    if items is None:
        items = []
    items.append(item)
    return items


def default_arg_pitfall_demo():
    print("--- 1. Mutable Default Argument Pitfall ---")
    print("Buggy call 1:", buggy_append("a"))
    print("Buggy call 2:", buggy_append("b"))  # unexpectedly ['a', 'b']!

    print("Safe  call 1:", safe_append("a"))
    print("Safe  call 2:", safe_append("b"))   # properly ['b']


# ==============================================================================
# 2. *args, **kwargs & KEYWORD-ONLY PARAMETERS
# ==============================================================================
def build_invoice(customer, *items, tax_rate=0.18, **metadata):
    """
    Demonstrates positional (`customer`), `*items` (tuple),
    keyword-only (`tax_rate`, because it follows `*items`), and `**metadata` (dict).
    """
    subtotal = sum(price for _, price in items)
    total = subtotal * (1 + tax_rate)
    print(f"Customer: {customer} | Items: {len(items)} | Total w/ tax: {total:.2f}")
    if metadata:
        print("  Extra metadata:", metadata)


def args_kwargs_demo():
    print("\n--- 2. *args and **kwargs ---")
    build_invoice(
        "Asha",
        ("Book", 300),
        ("Pen", 50),
        tax_rate=0.10,
        payment="UPI",
        city="Mumbai",
    )

    # Argument unpacking at call site with * and **
    cart = [("Keyboard", 1200), ("Mouse", 600)]
    meta = {"coupon": "SAVE10"}
    build_invoice("Ravi", *cart, **meta)


# ==============================================================================
# 3. RECURSION (FACTORIAL & FIBONACCI WITH MEMOIZATION)
# ==============================================================================
def factorial(n):
    """Compute n! recursively."""
    if n < 0:
        raise ValueError("Factorial is undefined for negative numbers")
    if n <= 1:          # Base case
        return 1
    return n * factorial(n - 1)  # Recursive step


def fibonacci_memo(n, memo=None):
    """Compute nth Fibonacci number in O(n) using memoization."""
    if memo is None:
        memo = {0: 0, 1: 1}
    if n not in memo:
        memo[n] = fibonacci_memo(n - 1, memo) + fibonacci_memo(n - 2, memo)
    return memo[n]


def recursion_demo():
    print("\n--- 3. Recursion ---")
    print("5! =", factorial(5))
    print("First 10 Fibonacci numbers:", [fibonacci_memo(i) for i in range(10)])


def main():
    default_arg_pitfall_demo()
    args_kwargs_demo()
    recursion_demo()


if __name__ == "__main__":
    main()
