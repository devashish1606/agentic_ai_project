"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       04. INFINITE GENERATORS, .send(), yield from & .close()                ║
╚══════════════════════════════════════════════════════════════════════════════╝

  GENERATOR COROUTINE LIFECYCLE:
    gen = running_average()
    next(gen)         ──▶ primes generator up to the FIRST `yield`
    gen.send(10)      ──▶ sends 10 INTO `value = yield avg`, resumes to next yield
    gen.close()       ──▶ raises `GeneratorExit` inside generator for cleanup!

  -> Full visual guide: see `10_advanced_python_concepts/THEORY.md`
"""

from itertools import islice


# ==============================================================================
# 1. INFINITE GENERATORS (BOUNDED WITH islice / break)
# ==============================================================================
def infinite_counter(start=1, step=1):
    """Yield integers forever without ever storing a list in RAM."""
    current = start
    while True:
        yield current
        current += step


def infinite_gen_demo():
    print("--- 1. Infinite Generator ---")
    evens = infinite_counter(start=2, step=2)
    # Consume only the first 6 items safely using itertools.islice
    first_six = list(islice(evens, 6))
    next_three = [next(evens) for _ in range(3)]
    print("First 6 evens:", first_six)
    print("Next 3 evens :", next_three)


# ==============================================================================
# 2. SENDING VALUES INTO A GENERATOR (.send()) + .close() (GeneratorExit)
# ==============================================================================
def running_average():
    """
    Two-way generator: receives numbers via `.send(x)` and yields running average.
    Handles `.close()` cleanly via `GeneratorExit` inside `try/finally`.
    """
    total = 0.0
    count = 0
    average = None
    try:
        while True:
            incoming = yield average
            total += incoming
            count += 1
            average = total / count
    except GeneratorExit:
        print("  [GeneratorExit] running_average closed cleanly!")


def send_and_close_demo():
    print("\n--- 2. .send() & .close() on Generators ---")
    avg_gen = running_average()

    # Step 1: Prime the generator (advances to the first `yield`)
    initial = next(avg_gen)
    print("Primed generator (initial yield):", initial)

    # Step 2: Send values into the paused `yield` expression
    for val in [10, 20, 30, 40]:
        current_avg = avg_gen.send(val)
        print(f"  Sent {val:>2} -> running avg = {current_avg:.2f}")

    # Step 3: Close explicitly (triggers GeneratorExit & cleanup)
    avg_gen.close()


# ==============================================================================
# 3. `yield from` DELEGATION WITH SUB-GENERATORS
# ==============================================================================
def sub_menu(title, items):
    yield f"[{title}]"
    for item in items:
        yield f"  - {item}"


def full_menu():
    yield from sub_menu("Hot Drinks", ["Masala Chai", "Filter Coffee"])
    yield from sub_menu("Snacks", ["Samosa", "Poha"])


def yield_from_demo():
    print("\n--- 3. yield from Sub-generator Delegation ---")
    for line in full_menu():
        print(line)


def main():
    infinite_gen_demo()
    send_and_close_demo()
    yield_from_demo()


if __name__ == "__main__":
    main()
