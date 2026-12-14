"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    02. STRING METHODS & F-STRING FORMATTING                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

  COMMON METHODS (All return NEW values — original string stays untouched!):
  ┌──────────────────┬─────────────────────────────────────────────────────────┐
  │ .strip()         │ Trims leading/trailing whitespace                       │
  │ .split() / join  │ Text <-> list[str]  (`.split(",")` keeps empty fields)  │
  │ .find() vs index │ `.find()` returns -1 if missing; `.index()` raises Err  │
  │ .replace(a, b)   │ Returns string with `a` replaced by `b`                 │
  └──────────────────┴─────────────────────────────────────────────────────────┘

  F-STRING FORMAT SPEC:  f"{value : <10.2f}"
                                    │ │  │
                    align (< ^ >) ──┘ │  └── precision (.2f, .1%)
                    field width ──────┘

  -> Full visual guide: see `03_strings_and_text/THEORY.md`
"""


# ==============================================================================
# 1. TRANSFORMATION, SEARCH & VALIDATION METHODS
# ==============================================================================
def string_methods_demo():
    print("--- 1. Core String Methods ---")
    raw = "   python programming language   "
    cleaned = raw.strip()
    print("strip():", repr(cleaned))
    print("title():", cleaned.title())
    print("replace():", cleaned.replace("python", "Python", 1))

    # find() vs index()
    print("find('gram'):", cleaned.find("gram"))
    print("find('java'):", cleaned.find("java"))  # -1 (safe)
    print("count('a'):", cleaned.count("a"))
    print("endswith(('age', 'py')):", cleaned.endswith(("age", "py")))

    # split() without arg vs with explicit delimiter
    messy = "  one   two\tthree\nfour  "
    print("messy.split():", messy.split())
    csv_line = "101,Asha,,CS"
    print("csv_line.split(','):", csv_line.split(","))  # keeps empty field ''

    # join()
    words = ["Learn", "Python", "Deeply"]
    print("'-'.join(words):", "-".join(words))

    # Validation checks
    for token in ["12345", "Python", "Python3", "   "]:
        print(
            f"Token {token!r:10} -> isdigit={token.isdigit()!s:5} "
            f"isalpha={token.isalpha()!s:5} isalnum={token.isalnum()!s:5} isspace={token.isspace()!s:5}"
        )


# ==============================================================================
# 2. FORMAT MINI-LANGUAGE & F-STRINGS
# ==============================================================================
def formatting_demo():
    print("\n--- 2. String Formatting Mini-Language ---")
    revenue = 1250499.756
    ratio = 0.8745

    print(f"Currency with commas : ${revenue:,.2f}")
    print(f"Zero-padded ID       : {42:05d}")
    print(f"Percentage           : {ratio:.1%}")
    print(f"Binary / Hex         : {255:08b} / {255:#x}")

    # Table formatting with alignment
    rows = [("Alice", 92.5), ("Bob", 78.0), ("Charlie", 88.25)]
    print(f"\n{'Student':<12} | {'Score':>7}")
    print("-" * 22)
    for name, score in rows:
        print(f"{name:<12} | {score:>7.2f}")

    # str.format() reusable template
    template = "User {user} logged in from {ip}"
    print("\n" + template.format(user="asha", ip="192.168.1.10"))


def main():
    string_methods_demo()
    formatting_demo()


if __name__ == "__main__":
    main()
