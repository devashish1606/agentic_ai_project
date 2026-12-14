"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                04. DICTIONARIES, HASH TABLES & `collections`                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

  DICTIONARY CHEAT SHEET (O(1) hash lookup, insertion-ordered since Python 3.7):
   ├── d[key]               -> raises KeyError if missing
   ├── d.get(key, default)  -> safe lookup without mutating `d`
   ├── .keys() / .items()   -> dynamic view objects (auto-reflect updates)
   ├── Counter(seq)         -> instant frequency map + `.most_common(k)`
   └── defaultdict(list)    -> clean grouping without manual `if key not in d`

  -> Full visual guide: see `04_data_structures/THEORY.md`
"""

from collections import Counter, defaultdict


# ==============================================================================
# 1. CRUD, SAFE ACCESS & MERGING
# ==============================================================================
def dict_basics():
    print("--- 1. Dictionary Operations ---")
    student = {"name": "Asha", "age": 20, "course": "B.Sc. CS"}

    # Safe access
    print("Name :", student["name"])
    print("Email:", student.get("email", "Not provided"))

    # Add / update / merge
    student["semester"] = 4
    extra = {"age": 21, "city": "Pune"}
    merged = {**student, **extra}  # Python 3.9+ also supports: student | extra
    print("Merged dict:", merged)

    # Dynamic views
    keys_view = student.keys()
    student["grade"] = "A"
    print("Dynamic keys view reflects 'grade':", list(keys_view))


# ==============================================================================
# 2. DICTIONARY COMPREHENSIONS & NESTED DICTS
# ==============================================================================
def comprehensions_and_nesting():
    print("\n--- 2. Dict Comprehensions & Nesting ---")
    squares_map = {n: n ** 2 for n in range(1, 6)}
    print("Squares map:", squares_map)

    # Inverting a 1-to-1 dictionary
    codes = {"IN": "India", "JP": "Japan", "FR": "France"}
    country_to_code = {country: code for code, country in codes.items()}
    print("Inverted:", country_to_code)

    # Nested dictionaries (e.g., JSON-like records)
    users = {
        "u1": {"name": "Ravi", "roles": ["admin", "editor"]},
        "u2": {"name": "Neha", "roles": ["viewer"]},
    }
    print("u1 primary role:", users["u1"]["roles"][0])


# ==============================================================================
# 3. FREQUENCY COUNTING & GROUPING (Counter & defaultdict)
# ==============================================================================
def collections_helpers():
    print("\n--- 3. Counter & defaultdict ---")
    words = ["python", "java", "python", "c", "python", "java"]

    # Manual counting with .get()
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    print("Manual freq :", freq)

    # Using collections.Counter
    counts = Counter(words)
    print("Counter     :", counts)
    print("Top 2 words :", counts.most_common(2))

    # Grouping items with defaultdict(list)
    students = [("CS", "Asha"), ("IT", "Ravi"), ("CS", "Neha"), ("IT", "Kabir")]
    by_dept = defaultdict(list)
    for dept, name in students:
        by_dept[dept].append(name)
    print("Grouped by dept:", dict(by_dept))


def main():
    dict_basics()
    comprehensions_and_nesting()
    collections_helpers()


if __name__ == "__main__":
    main()
