"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                 01. ITERATORS & GENERATORS (LAZY EVALUATION)                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

  HOW `yield` WORKS (Pause & Resume in O(1) Memory):
    next(gen) ──▶ runs until `yield x` ──▶ returns x (locals FROZEN!)
    next(gen) ──▶ resumes RIGHT AFTER `yield x`!
    `yield from sub_iter` delegates cleanly to a nested iterable.

  -> Full visual guide: see `10_advanced_python_concepts/THEORY.md`
"""

import sys


# ==============================================================================
# 1. CUSTOM ITERATOR CLASS
# ==============================================================================
class Countdown:
    """Custom iterator counting down from `start` to 1."""

    def __init__(self, start):
        self.current = start

    def __iter__(self):
        return self

    def __next__(self):
        if self.current <= 0:
            raise StopIteration
        value = self.current
        self.current -= 1
        return value


# ==============================================================================
# 2. GENERATOR FUNCTIONS (`yield` & `yield from`)
# ==============================================================================
def fibonacci_stream(limit):
    """Lazily yield Fibonacci numbers up to `limit`."""
    a, b = 0, 1
    while a <= limit:
        yield a
        a, b = b, a + b


def flatten_once(nested):
    """Delegate inner iteration cleanly using `yield from`."""
    for sublist in nested:
        yield from sublist


def main():
    print("--- 1. Custom Iterator ---")
    print("Countdown from 5:", list(Countdown(5)))

    print("\n--- 2. Generator Functions ---")
    fibs = fibonacci_stream(50)
    print("Type of fibs:", type(fibs).__name__)
    print("Fibonacci <= 50:", list(fibs))
    print("Second pass on exhausted generator:", list(fibs))  # empty!

    print("yield from flatten:", list(flatten_once([[1, 2], [3, 4], [5]])))

    print("\n--- 3. Memory Comparison: List Comp vs Generator Expr ---")
    nums_list = [x * x for x in range(10000)]
    nums_gen = (x * x for x in range(10000))
    print(f"List size in bytes     : {sys.getsizeof(nums_list)}")
    print(f"Generator size in bytes: {sys.getsizeof(nums_gen)} (O(1) memory!)")


if __name__ == "__main__":
    main()
