"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             02. LOOPS, ITERATION HELPERS & THE `loop...else` CLAUSE          ║
╚══════════════════════════════════════════════════════════════════════════════╝

  ITERATION TOOLS:
   ├── range(start, stop, step)  -> lazy sequence (O(1) memory)
   ├── enumerate(seq, start=0)   -> yields (index, item) pairs
   └── zip(seq1, seq2)           -> pairs elements side-by-side

  LOOP CONTROL & `for ... else` ("no-break" clause!):
   ├── continue ──▶ skip remaining body of THIS iteration, go to next item
   ├── break    ──▶ exit loop immediately (SKIPS `else:`!)
   └── else:    ──▶ runs ONLY if loop finished naturally WITHOUT hitting `break`

  -> Full visual guide: see `02_control_flow/THEORY.md`
"""


# ==============================================================================
# 1. FOR LOOPS, RANGE, ENUMERATE & ZIP
# ==============================================================================
def for_loop_patterns():
    print("--- 1. for, range, enumerate, zip ---")

    print("Countdown:", list(range(5, 0, -1)))

    subjects = ["Math", "Python", "DBMS"]
    marks = [91, 95, 88]

    # Idiomatic indexing with enumerate() instead of range(len(subjects))
    for idx, subj in enumerate(subjects, start=1):
        print(f"  {idx}. {subj}")

    # Parallel iteration with zip()
    for subj, score in zip(subjects, marks):
        print(f"  {subj}: {score}/100")


# ==============================================================================
# 2. WHILE LOOPS & SENTINEL / ALGORITHM PATTERNS
# ==============================================================================
def while_loop_patterns():
    print("\n--- 2. while Loop (Digit Sum & Reverse) ---")
    number = 4729
    original = number
    digit_sum = 0
    reversed_num = 0

    while number > 0:
        digit = number % 10
        digit_sum += digit
        reversed_num = reversed_num * 10 + digit
        number //= 10

    print(f"Number: {original} | Sum of digits: {digit_sum} | Reversed: {reversed_num}")


# ==============================================================================
# 3. BREAK, CONTINUE, PASS & LOOP-ELSE
# ==============================================================================
def control_statements_and_else():
    print("\n--- 3. break, continue, pass & for...else ---")

    # continue example: print only odd numbers 1..9
    odds = []
    for i in range(1, 10):
        if i % 2 == 0:
            continue
        odds.append(i)
    print("Odds via continue:", odds)

    # for...else for prime checking (no `is_prime` flag needed!)
    for candidate in [11, 15, 29]:
        for divisor in range(2, int(candidate ** 0.5) + 1):
            if candidate % divisor == 0:
                print(f"  {candidate} is composite (divisible by {divisor})")
                break
        else:
            # Runs only when the inner loop finished with NO `break`
            print(f"  {candidate} is PRIME")


# ==============================================================================
# 4. NESTED LOOPS (MATRIX & PATTERN)
# ==============================================================================
def nested_loops_demo():
    print("\n--- 4. Nested Loops ---")
    rows = 4
    for r in range(1, rows + 1):
        print("*" * r)

    # Multiplication table snippet (1..3 x 1..3)
    print("Mini multiplication grid:")
    for i in range(1, 4):
        for j in range(1, 4):
            print(f"{i * j:3}", end="")
        print()


def main():
    for_loop_patterns()
    while_loop_patterns()
    control_statements_and_else()
    nested_loops_demo()


if __name__ == "__main__":
    main()
