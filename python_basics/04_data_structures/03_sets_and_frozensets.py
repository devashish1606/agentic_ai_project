"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    03. SETS, HASHABILITY & FROZENSETS                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

  SET ALGEBRA (`A = {1,2,3,4}`, `B = {3,4,5,6}`):
   ├── A | B  (Union)                ──▶ {1, 2, 3, 4, 5, 6}
   ├── A & B  (Intersection)         ──▶ {3, 4}
   ├── A - B  (Difference)           ──▶ {1, 2}
   └── A ^ B  (Symmetric Difference) ──▶ {1, 2, 5, 6}

  RULES: `set()` = empty set (`{}` is a dict!) | O(1) `in` check | `.discard()` never crashes.
         `frozenset` = immutable/hashable set (usable inside another set or as dict key).

  -> Full visual guide: see `04_data_structures/THEORY.md`
"""


# ==============================================================================
# 1. CREATION, UNIQUENESS & MUTATION
# ==============================================================================
def set_basics():
    print("--- 1. Set Basics & Deduplication ---")
    empty_dict = {}
    empty_set = set()
    print("type({}):", type(empty_dict).__name__, "| type(set()):", type(empty_set).__name__)

    # Deduplicating a list (order not guaranteed with set(); use dict.fromkeys() to preserve order)
    raw_ids = [102, 105, 102, 108, 105, 110]
    unique_ids = set(raw_ids)
    order_preserved = list(dict.fromkeys(raw_ids))
    print("Unique (set):", unique_ids)
    print("Unique (order preserved):", order_preserved)

    unique_ids.add(115)
    unique_ids.discard(999)  # safe: no error even though 999 isn't present
    print("After add(115) & discard(999):", unique_ids)


# ==============================================================================
# 2. SET ALGEBRA & RELATIONSHIPS
# ==============================================================================
def set_operations():
    print("\n--- 2. Mathematical Set Operations ---")
    python_students = {"Asha", "Ravi", "Neha", "Kabir"}
    sql_students = {"Neha", "Kabir", "Priya", "Omar"}

    print("Both (Intersection &):", python_students & sql_students)
    print("Either (Union |)      :", python_students | sql_students)
    print("Only Python (-)       :", python_students - sql_students)
    print("Exactly one (Sym ^)   :", python_students ^ sql_students)

    core = {"Asha", "Ravi"}
    print("Is core subset of python_students?", core <= python_students)
    print("Are {'X'} and core disjoint?", {"X"}.isdisjoint(core))


# ==============================================================================
# 3. SET COMPREHENSIONS & FROZENSET
# ==============================================================================
def comprehension_and_frozenset():
    print("\n--- 3. Set Comprehension & frozenset ---")
    sentence = "Python makes data processing simple and clean"
    unique_word_lengths = {len(word) for word in sentence.split()}
    print("Unique word lengths:", unique_word_lengths)

    # frozenset can be used as a dict key (e.g., unordered pair / edge)
    edge_weights = {
        frozenset({"A", "B"}): 5,
        frozenset({"B", "C"}): 8,
    }
    print("Weight of edge B-A:", edge_weights[frozenset({"B", "A"})])


def main():
    set_basics()
    set_operations()
    comprehension_and_frozenset()


if __name__ == "__main__":
    main()
