"""
╔══════════════════════════════════════════════════════════════════════════════╗
║               03. REGULAR EXPRESSIONS (`re`) & PYTHONIC IDIOMS               ║
╚══════════════════════════════════════════════════════════════════════════════╝

  REGEX ESSENTIALS (always use raw strings `r"..."`!):
   ├── `re.match` (start only) vs `re.search` (anywhere) vs `re.findall` / `re.sub`
   └── Greedy `.*` (matches as much as possible) vs Lazy `.*?` (matches fewest!)

  -> Full visual guide: see `10_advanced_python_concepts/THEORY.md`
"""

import re


def regex_basics_demo():
    print("--- 1. Regular Expressions (`re`) ---")
    log_line = "2026-12-06 ERROR user=asha_99 code=503 latency=142ms"

    # search with named capturing groups
    pattern = re.compile(
        r"(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<level>[A-Z]+)\s+user=(?P<user>\w+)\s+code=(?P<code>\d+)"
    )
    match = pattern.search(log_line)
    if match:
        print("Named groups:", match.groupdict())

    # findall
    text = "Contact support@example.com or admin123@school.edu for info."
    emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    print("Extracted emails:", emails)

    # Greedy vs Lazy quantifier
    html = "<b>bold</b> and <i>italic</i>"
    print("Greedy <.*> :", re.findall(r"<.*>", html))
    print("Lazy   <.*?>:", re.findall(r"<.*?>", html))

    # sub (masking digits)
    masked = re.sub(r"\d", "*", "Card: 4111-2222-3333-4444")
    print("Masked card:", masked)


def pythonic_patterns_demo():
    print("\n--- 2. Clean Comprehension & Dict Idioms ---")
    # Filtering + transforming in one pass
    raw_scores = ["88", "invalid", "95", "72"]
    valid_ints = [int(s) for s in raw_scores if s.isdigit()]
    print("Validated scores:", valid_ints)

    # Dictionary comprehension filtering
    marks = {"Asha": 92, "Ravi": 38, "Neha": 75, "Kabir": 31}
    passed = {name: score for name, score in marks.items() if score >= 40}
    print("Passed students:", passed)


def main():
    regex_basics_demo()
    pythonic_patterns_demo()


if __name__ == "__main__":
    main()
