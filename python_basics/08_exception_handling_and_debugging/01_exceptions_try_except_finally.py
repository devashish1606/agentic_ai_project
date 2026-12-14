"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          01. EXCEPTION HANDLING: try, except, else, finally & EAFP           ║
╚══════════════════════════════════════════════════════════════════════════════╝

  EXECUTION FLOW:
    try:    [run risky code]
     ├── exception raised? ──▶ except Err as e: [handle] ──┐
     └── NO exception?     ──▶ else: [success-only code]  ─┴─▶ finally: [ALWAYS runs!]

  STYLE: Prefer EAFP (`try: x = d[k] except KeyError: ...`) over LBYL (`if k in d:`).

  -> Full visual guide: see `08_exception_handling_and_debugging/THEORY.md`
"""


# ==============================================================================
# 1. FULL try / except / else / finally FLOW
# ==============================================================================
def safe_divide(a_str, b_str):
    """Demonstrates try/except/else/finally ordering."""
    try:
        a = float(a_str)
        b = float(b_str)
        result = a / b
    except ValueError as err:
        print(f"  [except ValueError] Invalid number: {err}")
        return None
    except ZeroDivisionError:
        print("  [except ZeroDivisionError] Cannot divide by zero!")
        return None
    else:
        print(f"  [else] Division succeeded cleanly: {result:.2f}")
        return result
    finally:
        print("  [finally] Cleanup always executes.")


def exception_flow_demo():
    print("--- 1. try / except / else / finally ---")
    for x, y in [("10", "2"), ("10", "0"), ("ten", "2")]:
        print(f"Testing {x!r} / {y!r}:")
        safe_divide(x, y)


# ==============================================================================
# 2. CATCHING MULTIPLE EXCEPTIONS & EAFP VS LBYL
# ==============================================================================
def eafp_demo():
    print("\n--- 2. EAFP vs LBYL & Multiple Exceptions ---")
    records = {"Asha": "95", "Ravi": "N/A"}

    for student in ["Asha", "Ravi", "Neha"]:
        try:
            score = int(records[student])
        except (KeyError, ValueError) as exc:
            print(f"  Could not read score for {student}: {type(exc).__name__} ({exc})")
        else:
            print(f"  {student}'s integer score: {score}")


def main():
    exception_flow_demo()
    eafp_demo()


if __name__ == "__main__":
    main()
