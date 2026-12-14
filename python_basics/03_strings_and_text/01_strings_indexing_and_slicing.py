"""
╔══════════════════════════════════════════════════════════════════════════════╗
║            01. STRINGS: IMMUTABILITY, UNICODE, INDEXING & SLICING            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  INDEXING MAP (`word = "PYTHON"`):
    Positive:    0     1     2     3     4     5
              ┌─────┬─────┬─────┬─────┬─────┬─────┐
              │  P  │  Y  │  T  │  H  │  O  │  N  │
              └─────┴─────┴─────┴─────┴─────┴─────┘
    Negative:   -6    -5    -4    -3    -2    -1

  SLICING `s[start : stop : step]`:
   ├── `start` is INCLUSIVE  |  `stop` is EXCLUSIVE
   ├── `s[::-1]` reverses    |  Out-of-range slices NEVER crash (unlike s[99])
   └── Strings are IMMUTABLE: every edit returns a brand-new `str` object!

  -> Full visual guide: see `03_strings_and_text/THEORY.md`
"""


# ==============================================================================
# 1. CREATION, ESCAPES, RAW STRINGS & UNICODE
# ==============================================================================
def string_basics():
    print("--- 1. Quotes, Raw Strings & Unicode ---")
    escaped = "Line1\nLine2\tTabbed"
    raw = r"C:\new_folder\test\data.txt"
    print(escaped)
    print("Raw string:", raw)

    # Unicode & ASCII conversion
    print(f"ord('A')={ord('A')}, ord('a')={ord('a')}, chr(9731)={chr(9731)}")
    print("Alphabet:", "".join(chr(c) for c in range(ord("A"), ord("G"))))


# ==============================================================================
# 2. INDEXING & SLICING IN DEPTH
# ==============================================================================
def indexing_and_slicing():
    print("\n--- 2. Indexing & Slicing ---")
    word = "PROGRAMMING"
    # Indexes:
    #  0  1  2  3  4  5  6  7  8  9 10
    #  P  R  O  G  R  A  M  M  I  N  G
    # -11 -10 -9 -8 -7 -6 -5 -4 -3 -2 -1

    print("word:", word, "| length:", len(word))
    print("First char word[0]:", word[0])
    print("Last char word[-1]:", word[-1])
    print("word[0:7]:", word[0:7])       # PROGRAM
    print("word[3:]:", word[3:])         # GRAMMING
    print("word[:4]:", word[:4])         # PROG
    print("word[::2] (every 2nd):", word[::2])
    print("word[::-1] (reversed):", word[::-1])
    print("word[-4:-1]:", word[-4:-1])     # MIN
    print("Out-of-bounds slice word[5:100]:", word[5:100])  # Safe, no error


# ==============================================================================
# 3. IMMUTABILITY & PALINDROME CHECK
# ==============================================================================
def immutability_and_examples():
    print("\n--- 3. Immutability & Practical Example ---")
    s = "hello"
    try:
        s[0] = "H"  # type: ignore[index]
    except TypeError as exc:
        print("Immutability error:", exc)

    # Proper way to create modified version
    fixed = "H" + s[1:]
    print("Modified copy:", fixed)

    # Classic revision problem: Case-insensitive palindrome check
    phrase = "RaceCar"
    cleaned = phrase.lower()
    print(f"Is '{phrase}' a palindrome? {cleaned == cleaned[::-1]}")


def main():
    string_basics()
    indexing_and_slicing()
    immutability_and_examples()


if __name__ == "__main__":
    main()
