"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             02. RAISING, CHAINING, CUSTOM EXCEPTIONS & ASSERTIONS            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  TOOLS:
   ├── Custom Exceptions : subclass `Exception` to attach domain data (balance, code)
   ├── Chaining          : `raise DomainError(...) from orig_err` preserves `__cause__`
   └── `assert`          : internal debug checks ONLY (stripped by `python -O`!)

  -> Full visual guide: see `08_exception_handling_and_debugging/THEORY.md`
"""


# ==============================================================================
# 1. CUSTOM EXCEPTION HIERARCHY
# ==============================================================================
class BankError(Exception):
    """Base exception for banking domain errors."""


class InsufficientFundsError(BankError):
    """Raised when withdrawal exceeds available balance."""

    def __init__(self, balance, amount):
        self.balance = balance
        self.amount = amount
        super().__init__(f"Requested {amount}, but available balance is {balance}")


def withdraw(balance, amount):
    if amount <= 0:
        raise ValueError("Withdrawal amount must be positive")
    if amount > balance:
        raise InsufficientFundsError(balance, amount)
    return balance - amount


# ==============================================================================
# 2. EXCEPTION CHAINING (`raise ... from ...`)
# ==============================================================================
class ConfigLoadError(Exception):
    """Raised when configuration parsing fails."""


def parse_port(raw_port):
    try:
        return int(raw_port)
    except ValueError as err:
        raise ConfigLoadError(f"Invalid port configuration: {raw_port!r}") from err


def main():
    print("--- 1. Custom Exceptions ---")
    try:
        withdraw(500, 900)
    except InsufficientFundsError as err:
        print("Caught custom error:", err)
        print(f"  Structured details -> balance={err.balance}, shortfall={err.amount - err.balance}")

    print("\n--- 2. Exception Chaining ---")
    try:
        parse_port("abc")
    except ConfigLoadError as err:
        print("High-level error:", err)
        print("Root cause (__cause__):", repr(err.__cause__))

    print("\n--- 3. Assertions (Internal Invariants) ---")
    items = [1, 2, 3]
    assert len(items) > 0, "Internal invariant: items must not be empty"
    print("Assertion passed! (Remember: never use assert for user input validation.)")


if __name__ == "__main__":
    main()
