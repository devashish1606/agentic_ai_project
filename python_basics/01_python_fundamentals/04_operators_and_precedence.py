"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             04. OPERATORS, SHORT-CIRCUITING, BITWISE & PRECEDENCE            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  PRECEDENCE LADDER (Highest ──▶ Lowest):
    1. ()              Parentheses
    2. **              Exponent (RIGHT-associative! 2**3**2 == 2**9 == 512)
    3. +x, -x, ~x      Unary plus/minus/bitwise NOT
    4. *, /, //, %     Multiply, True div, Floor div, Modulo
    5. +, -            Add, Subtract
    6. <<, >>          Bitwise shifts
    7. &  ->  ^  -> |  Bitwise AND, XOR, OR
    8. == != < <= > >= is in   Comparisons (can be chained: 1 < x < 10)
    9. not             Logical NOT
   10. and             Logical AND (returns first falsy or last value)
   11. or              Logical OR  (returns first truthy or last value)
   12. if-else / :=    Ternary & Walrus operator

  -> Full visual guide: see `01_python_fundamentals/THEORY.md`
"""


# ==============================================================================
# 1. ARITHMETIC & NEGATIVE FLOOR/MODULO
# ==============================================================================
def arithmetic_operators():
    print("--- 1. Arithmetic Operators ---")
    a, b = 17, 5
    print(f"{a} / {b}  = {a / b}")    # Always returns float (3.4)
    print(f"{a} // {b} = {a // b}")   # Floor division (3)
    print(f"{a} % {b}  = {a % b}")    # Remainder (2)
    print(f"2 ** 5  = {2 ** 5}")

    # Negative floor division rounds toward -infinity (not 0!)
    # Invariant always holds: (x // y) * y + (x % y) == x
    print("-7 // 2 =", -7 // 2, "| -7 % 2 =", -7 % 2)

    # Right-associativity & unary precedence traps:
    print("2 ** 3 ** 2 =", 2 ** 3 ** 2)   # 2 ** (3 ** 2) = 512
    print("-3 ** 2     =", -3 ** 2)       # -(3 ** 2) = -9 (** binds tighter than -)
    print("(-3) ** 2   =", (-3) ** 2)     # 9


# ==============================================================================
# 2. CHAINED COMPARISONS & LOGICAL SHORT-CIRCUITING
# ==============================================================================
def comparison_and_logical():
    print("\n--- 2. Comparisons & Logical Short-Circuiting ---")
    age = 22
    print("18 <= age <= 25:", 18 <= age <= 25)  # Evaluates `age` once

    # Short-circuiting stops before evaluating 10 / 0
    denominator = 0
    if denominator != 0 and (10 / denominator) > 1:
        print("Won't reach here")
    else:
        print("Short-circuit prevented ZeroDivisionError!")

    # `or` returns the deciding operand (handy for fallback defaults)
    user_input = ""
    display_name = user_input or "Guest"
    print("Fallback using `or`:", display_name)

    # TRAP: `0` is falsy! `0 or 10` accidentally drops valid zero!
    count = 0
    print("Pitfall `0 or 10`:", count or 10, "| Safe None check:", 10 if count is None else count)


# ==============================================================================
# 3. BITWISE OPERATORS
# ==============================================================================
def bitwise_operators():
    print("\n--- 3. Bitwise Operators ---")
    x = 0b1010  # 10
    y = 0b1100  # 12

    print(f"x      = {x:04b} ({x})")
    print(f"y      = {y:04b} ({y})")
    print(f"x & y  = {x & y:04b} ({x & y})   [AND]")
    print(f"x | y  = {x | y:04b} ({x | y})   [OR]")
    print(f"x ^ y  = {x ^ y:04b} ({x ^ y})   [XOR]")
    print(f"~x     = {~x}           [NOT: -(x+1)]")
    print(f"x << 1 = {x << 1:05b} ({x << 1})  [Multiply by 2]")
    print(f"x >> 1 = {x >> 1:04b} ({x >> 1})   [Floor divide by 2]")

    n = 7
    print(f"Is {n} odd (via n & 1)? {bool(n & 1)}")


# ==============================================================================
# 4. WALRUS OPERATOR (:=) & MEMBERSHIP / IDENTITY
# ==============================================================================
def walrus_and_misc():
    print("\n--- 4. Walrus Operator & Membership ---")
    data = [10, 20, 30, 40, 50]

    # Assign `size = len(data)` AND test `size > 3` in one expression
    if (size := len(data)) > 3:
        print(f"List is large enough (size={size})")

    print("30 in data:", 30 in data)
    print("99 not in data:", 99 not in data)


def main():
    arithmetic_operators()
    comparison_and_logical()
    bitwise_operators()
    walrus_and_misc()


if __name__ == "__main__":
    main()
