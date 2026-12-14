"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              01. CONDITIONAL STATEMENTS, GUARD CLAUSES & TERNARY             ║
╚══════════════════════════════════════════════════════════════════════════════╝

  FLOW OF `if / elif / else` (Top-to-Bottom, First Match Wins):
    ┌─ if cond_1:   ──▶ True  ──▶ run block 1 ──▶ EXIT chain
    ├─ elif cond_2: ──▶ True  ──▶ run block 2 ──▶ EXIT chain
    └─ else:        ──▶ runs ONLY if every condition above was False

  GUARD CLAUSES vs NESTED ARROWS:
  ┌──────────────────────────────────┬───────────────────────────────────────┐
  │ Nested: if a: if b: if c: work   │ Flat: if not a: return                │
  │ (hard to read as rules grow)     │       if not b: return                │
  │                                  │       work  (clean happy path!)       │
  └──────────────────────────────────┴───────────────────────────────────────┘

  TERNARY EXPRESSION:  <val_if_true> if <condition> else <val_if_false>

  -> Full visual guide: see `02_control_flow/THEORY.md`
"""


# ==============================================================================
# 1. MULTI-BRANCH CONDITIONALS
# ==============================================================================
def grade_calculator(marks):
    """Return letter grade for marks in [0, 100]."""
    if not (0 <= marks <= 100):
        return "Invalid marks"

    if marks >= 90:
        return "A+"
    elif marks >= 80:
        return "A"
    elif marks >= 70:
        return "B"
    elif marks >= 60:
        return "C"
    elif marks >= 40:
        return "D"
    else:
        return "F"


# ==============================================================================
# 2. NESTED CONDITIONALS VS GUARD CLAUSES
# ==============================================================================
def process_withdrawal_nested(is_active, balance, amount):
    """Nested style (harder to read as rules grow)."""
    if is_active:
        if amount > 0:
            if balance >= amount:
                return f"Approved: remaining balance = {balance - amount}"
            else:
                return "Denied: insufficient balance"
        else:
            return "Denied: amount must be positive"
    else:
        return "Denied: account inactive"


def process_withdrawal_flat(is_active, balance, amount):
    """Guard-clause style (flat, clean, idiomatic)."""
    if not is_active:
        return "Denied: account inactive"
    if amount <= 0:
        return "Denied: amount must be positive"
    if balance < amount:
        return "Denied: insufficient balance"
    return f"Approved: remaining balance = {balance - amount}"


# ==============================================================================
# 3. TERNARY EXPRESSIONS & DISPATCH TABLES
# ==============================================================================
def ternary_and_dispatch():
    print("--- 3. Ternary & Dictionary Dispatch ---")
    num = 17
    parity = "Even" if num % 2 == 0 else "Odd"
    print(f"{num} is {parity}")

    # Clean alternative to long `elif` chains for exact equality: dict dispatch
    http_status = 404
    messages = {
        200: "OK",
        201: "Created",
        400: "Bad Request",
        404: "Not Found",
        500: "Internal Server Error",
    }
    print(f"HTTP {http_status}: {messages.get(http_status, 'Unknown Status')}")


def main():
    print("--- 1. Grade Calculator ---")
    for score in [95, 76, 35, 110]:
        print(f"Marks {score:>3} -> {grade_calculator(score)}")

    print("\n--- 2. Guard Clauses ---")
    print(process_withdrawal_flat(True, 5000, 1200))
    print(process_withdrawal_flat(True, 500, 1200))
    print(process_withdrawal_flat(False, 500, 100))

    ternary_and_dispatch()


if __name__ == "__main__":
    main()
