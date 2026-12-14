"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         01. PYTHON SYNTAX, EXECUTION MODEL, DOCSTRINGS & PRINT()            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  HOW PYTHON RUNS YOUR CODE (CPython Pipeline):
  ┌────────────┐    ┌───────────────┐    ┌──────────────────┐    ┌─────────────┐
  │ source.py  │ ─▶ │ Lexer/Parser  │ ─▶ │ Bytecode (.pyc)  │ ─▶ │ PVM Runs It │
  └────────────┘    │ (SyntaxCheck) │    │ in __pycache__/  │    └─────────────┘
                    └───────────────┘    └──────────────────┘
  * Syntax errors are caught BEFORE line 1 runs (during parsing).
  * Indentation (4 spaces) defines blocks — not `{ }`.

  STATEMENTS vs EXPRESSIONS:
  ┌─────────────────┬──────────────────────┬───────────────────────────────────┐
  │ Expression      │ Evaluates to a value │ 2 + 3, len("py"), "Yes" if ok ... │
  │ Statement       │ Performs an action   │ x = 10, if ..., for ..., import   │
  └─────────────────┴──────────────────────┴───────────────────────────────────┘

  print(*objects, sep=' ', end='\n', file=sys.stdout, flush=False)
   ├── sep   : string inserted BETWEEN arguments (default: ' ')
   ├── end   : string printed AT THE END (default: '\n')
   ├── file  : destination stream (default: terminal stdout)
   └── flush : True forces immediate output without buffering

  -> Full visual guide: see `01_python_fundamentals/THEORY.md`
"""

import io


# ==============================================================================
# 1. STATEMENTS, EXPRESSIONS & LINE CONTINUATION
# ==============================================================================
def syntax_basics():
    print("--- 1. Syntax Basics ---")

    # Implicit line continuation works automatically inside (), [], or {}
    total = (
        10
        + 20
        + 30
    )
    print("Implicit continuation sum:", total)

    # Explicit continuation with `\` works, though () is cleaner per PEP 8
    result = 100 + \
             200
    print("Explicit continuation sum:", result)

    # Multiple statements on one line (valid, but discouraged by PEP 8)
    a = 1; b = 2
    print("Semicolon separated:", a, b)


# ==============================================================================
# 2. DOCSTRINGS VS COMMENTS
# ==============================================================================
def greet(name):
    """Return a personalized greeting for `name`."""
    # `#` comments are stripped completely; docstrings stay attached as __doc__.
    return f"Hello, {name}!"


def docstring_example():
    print("\n--- 2. Docstrings ---")
    print("Function output:", greet("Asha"))
    print("Module docstring line:", __doc__.strip().splitlines()[1])
    print("Function __doc__:", greet.__doc__)


# ==============================================================================
# 3. THE print() FUNCTION IN DEPTH
# ==============================================================================
def print_in_depth():
    print("\n--- 3. print() Parameters ---")

    # Custom `sep` replaces the default space between items
    print("2026", "12", "06", sep="-")
    print("usr", "local", "bin", sep="/")

    # Custom `end` stays on the same line instead of adding '\n'
    print("Loading", end="")
    print("...", end=" ")
    print("Done!")

    # Redirecting print() output to a file or in-memory buffer via `file=`
    buffer = io.StringIO()
    print("Captured line 1", file=buffer)
    print("Captured line 2", file=buffer)
    print("Captured from StringIO:", repr(buffer.getvalue()))


# ==============================================================================
# 4. OUTPUT FORMATTING PREVIEW (f-strings)
# ==============================================================================
def formatting_preview():
    print("\n--- 4. f-string Formatting ---")
    item = "Notebook"
    price = 49.5
    qty = 3

    # Any expression can live inside { ... }
    print(f"Item: {item}, Total: {price * qty}")

    # Debug specifier `=` (Python 3.8+): shows both variable name and value
    print(f"{item=}, {price=}, {qty=}")

    # Alignment & precision: < left, ^ center, > right, .2f = 2 decimal places
    print(f"Price formatted: {price:.2f}")
    print(f"Padded table: |{item:<12}|{qty:^5}|{price:>8.2f}|")


# ==============================================================================
# 5. INPUT THEORY (NON-BLOCKING NOTE)
# ==============================================================================
"""
  NOTE ON `input()`:
  `input(prompt)` ALWAYS returns a `str` (even if the user types `42`).
  Convert explicitly: `age = int(input("Age: "))`
  (Kept out of main() so you can run every revision script non-interactively.)
"""


def main():
    syntax_basics()
    docstring_example()
    print_in_depth()
    formatting_preview()


if __name__ == "__main__":
    main()
