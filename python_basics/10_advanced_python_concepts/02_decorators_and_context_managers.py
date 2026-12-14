"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                 02. DECORATORS & CUSTOM CONTEXT MANAGERS                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

  DECORATOR: `@timer` means `fn = timer(fn)` — use `@functools.wraps(fn)`!
  CONTEXT MANAGER (`with`): `__enter__` + `__exit__`, or `@contextmanager` + `yield`.

  -> Full visual guide: see `10_advanced_python_concepts/THEORY.md`
"""

from contextlib import contextmanager
from functools import wraps
import time


# ==============================================================================
# 1. DECORATORS (BASIC & PARAMETERIZED)
# ==============================================================================
def timer(func):
    """Measure and print execution time of `func`."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"  [timer] {func.__name__} took {elapsed_ms:.3f} ms")
        return result
    return wrapper


def repeat(times):
    """Decorator factory: calls the decorated function `times` times."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_result = None
            for _ in range(times):
                last_result = func(*args, **kwargs)
            return last_result
        return wrapper
    return decorator


@timer
def compute_sum(n):
    """Compute sum of integers 1..n."""
    return sum(range(1, n + 1))


@repeat(times=3)
def ping(label):
    print(f"  Ping: {label}")


# ==============================================================================
# 2. CUSTOM CONTEXT MANAGERS
# ==============================================================================
class ManagedSection:
    """Class-based context manager."""

    def __init__(self, title):
        self.title = title

    def __enter__(self):
        print(f"  >> Enter [{self.title}]")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            print(f"  !! Exception inside [{self.title}]: {exc_val}")
        print(f"  << Exit [{self.title}]")
        return False  # propagate exceptions rather than silently swallowing them


@contextmanager
def temporary_state(store, key, temp_val):
    """Generator-based context manager that restores previous dictionary value."""
    had_key = key in store
    old_val = store.get(key)
    store[key] = temp_val
    try:
        yield store
    finally:
        if had_key:
            store[key] = old_val
        else:
            store.pop(key, None)


def main():
    print("--- 1. Decorators ---")
    total = compute_sum(100_000)
    print("Sum result:", total)
    print("Preserved metadata -> __name__:", compute_sum.__name__, "| __doc__:", compute_sum.__doc__)
    ping("Revision")

    print("\n--- 2. Context Managers ---")
    with ManagedSection("Class-based"):
        print("  Inside managed block")

    config = {"mode": "prod"}
    print("Before temp context:", config)
    with temporary_state(config, "mode", "debug"):
        print("Inside temp context:", config)
    print("After temp context :", config)


if __name__ == "__main__":
    main()
