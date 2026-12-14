"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             01. OOP: CLASSES, OBJECTS, ATTRIBUTES & METHOD TYPES             ║
╚══════════════════════════════════════════════════════════════════════════════╝

  LOOKUP ORDER:  instance.__dict__  ──▶  Class.__dict__  ──▶  Parent classes
   ├── Instance method (`self`)    -> works on one specific object
   ├── `@classmethod` (`cls`)      -> alternative constructors / class state
   └── `@staticmethod` (no self/cls) -> pure utility grouped in class namespace

  -> Full visual guide: see `09_object_oriented_programming/THEORY.md`
"""


class BankAccount:
    # Class attribute shared by all BankAccount instances
    bank_name = "National Revision Bank"
    total_accounts = 0

    def __init__(self, owner, balance=0.0):
        # Instance attributes
        self.owner = owner
        self.balance = float(balance)
        BankAccount.total_accounts += 1

    # Instance method
    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("Deposit must be positive")
        self.balance += amount
        return self.balance

    # Class method (alternative constructor)
    @classmethod
    def from_csv_string(cls, record):
        owner, raw_bal = record.split(",")
        return cls(owner.strip(), float(raw_bal))

    # Static method (pure helper logically grouped with BankAccount)
    @staticmethod
    def is_valid_ifsc(code):
        return len(code) == 11 and code[:4].isalpha() and code[4] == "0"


def main():
    print("--- 1. Instance vs Class Attributes & Methods ---")
    acc1 = BankAccount("Asha", 1000)
    acc2 = BankAccount.from_csv_string("Ravi, 2500.50")

    acc1.deposit(500)
    print(f"{acc1.owner}: balance={acc1.balance}, bank={acc1.bank_name}")
    print(f"{acc2.owner}: balance={acc2.balance}, bank={acc2.bank_name}")
    print("Total accounts created (class attr):", BankAccount.total_accounts)

    # Attribute shadowing demonstration
    acc1.bank_name = "Custom Branch Name"  # creates instance attribute on acc1 only!
    print("acc1.bank_name (shadowed):", acc1.bank_name)
    print("acc2.bank_name (unchanged):", acc2.bank_name)

    print("Valid IFSC 'SBIN0001234'?", BankAccount.is_valid_ifsc("SBIN0001234"))


if __name__ == "__main__":
    main()
