"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       03. FILE HANDLING WITH try/except/with & EXCEPTION MINI PROJECT        ║
╚══════════════════════════════════════════════════════════════════════════════╝

  COMBINING `with` + `try/except/else/finally`:
    try:
        with open(path, "r", encoding="utf-8") as f: ...
    except FileNotFoundError: ...
    except PermissionError: ...
    except json.JSONDecodeError: ...

  MINI PROJECT: Resilient Order Checkout & Receipt Writer
   ├── Custom domain exceptions: `OutOfStockError`, `InvalidCouponError`, `PaymentError`
   ├── Full `try / except / else / finally` pipeline
   └── Safe file receipt persistence with error recovery

  -> Full visual guide: see `08_exception_handling_and_debugging/THEORY.md`
"""

import json
from pathlib import Path


# ==============================================================================
# PART 1: FILE HANDLING WITH try / except / else / finally & with
# ==============================================================================
def safe_read_json_config(filepath):
    """Safely read JSON config with specific file & parsing error handling."""
    try:
        with open(filepath, mode="r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"  [Warning] Config '{filepath.name}' not found. Using defaults.")
        return {"theme": "light", "retries": 3}
    except PermissionError:
        print(f"  [Error] No permission to read '{filepath.name}'.")
        return None
    except json.JSONDecodeError as err:
        print(f"  [Error] Corrupted JSON in '{filepath.name}' at line {err.lineno}: {err.msg}")
        return None
    else:
        print(f"  [OK] Loaded config '{filepath.name}' cleanly.")
        return data
    finally:
        print(f"  [Audit] Attempted config load for: {filepath.name}")


# ==============================================================================
# PART 2: MINI PROJECT — ORDER CHECKOUT WITH CUSTOM EXCEPTIONS
# ==============================================================================
class OrderError(Exception):
    """Base exception for order processing."""


class OutOfStockError(OrderError):
    """Raised when requested quantity exceeds inventory."""

    def __init__(self, item, requested, available):
        self.item = item
        self.requested = requested
        self.available = available
        super().__init__(f"{item}: requested {requested}, only {available} left")


class InvalidCouponError(OrderError):
    """Raised when an unknown or expired coupon is applied."""


class PaymentError(OrderError):
    """Raised when customer funds are insufficient."""


INVENTORY = {
    "laptop": {"price": 50000, "stock": 2},
    "mouse": {"price": 800, "stock": 5},
}

COUPONS = {"SAVE10": 0.10, "STUDENT20": 0.20}


def process_order(item, qty, wallet_balance, coupon=None, receipt_dir=None):
    """Process an order end-to-end using custom exceptions and file I/O."""
    print(f"\nProcessing order: item={item!r}, qty={qty}, coupon={coupon!r}")
    try:
        if item not in INVENTORY:
            raise KeyError(f"Unknown product: {item!r}")
        if qty <= 0:
            raise ValueError("Quantity must be at least 1")

        product = INVENTORY[item]
        if qty > product["stock"]:
            raise OutOfStockError(item, qty, product["stock"])

        subtotal = product["price"] * qty
        discount = 0.0
        if coupon is not None:
            if coupon not in COUPONS:
                raise InvalidCouponError(f"Invalid coupon code: {coupon!r}")
            discount = subtotal * COUPONS[coupon]

        total = subtotal - discount
        if wallet_balance < total:
            raise PaymentError(f"Need {total:.2f}, wallet only has {wallet_balance:.2f}")

    except (KeyError, ValueError) as err:
        print(f"  [Input Error] {err}")
    except OutOfStockError as err:
        print(f"  [Stock Alert] {err} (try qty <= {err.available})")
    except InvalidCouponError as err:
        print(f"  [Coupon Rejected] {err}")
    except PaymentError as err:
        print(f"  [Payment Declined] {err}")
    else:
        # Commit stock deduction & save receipt ONLY when everything succeeded
        product["stock"] -= qty
        receipt = {
            "item": item,
            "qty": qty,
            "total_paid": total,
            "remaining_balance": wallet_balance - total,
        }
        print(f"  [Success] Paid {total:.2f}. Remaining stock={product['stock']}")
        if receipt_dir is not None:
            receipt_dir.mkdir(exist_ok=True)
            receipt_file = receipt_dir / f"receipt_{item}.json"
            with open(receipt_file, "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2)
    finally:
        print("  [Log] Order attempt closed.")


def main():
    base_dir = Path(__file__).resolve().parent / "sample_logs"
    base_dir.mkdir(exist_ok=True)

    print("--- 1. Safe File Handling with try/except/else/finally ---")
    missing = base_dir / "nonexistent.json"
    bad_json = base_dir / "broken.json"
    bad_json.write_text("{invalid json", encoding="utf-8")

    print("Result 1:", safe_read_json_config(missing))
    print("Result 2:", safe_read_json_config(bad_json))

    print("\n--- 2. Mini Project: Order Checkout ---")
    process_order("laptop", 1, wallet_balance=60000, coupon="SAVE10", receipt_dir=base_dir)
    process_order("laptop", 5, wallet_balance=300000)
    process_order("mouse", 2, wallet_balance=5000, coupon="FAKE50")
    process_order("mouse", 2, wallet_balance=500)


if __name__ == "__main__":
    main()
