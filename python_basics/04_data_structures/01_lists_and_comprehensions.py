"""
╔══════════════════════════════════════════════════════════════════════════════╗
║            01. LISTS, ALIASING, SHALLOW VS DEEP COPY & COMPREHENSIONS        ║
╚══════════════════════════════════════════════════════════════════════════════╝

  SHALLOW COPY vs DEEP COPY (Nested List `[[1, 2], [3, 4]]`):
    a.copy()       ──▶ New outer list, SAME inner lists! (mutating inner hits both)
    copy.deepcopy  ──▶ Completely independent outer AND inner lists!

  COMMON PITFALLS:
   ├── `nums = nums.sort()` ──▶ sets `nums` to `None`! Use `sorted(nums)` for new list.
   └── `[[0] * 3] * 3`      ──▶ 3 references to the SAME row! Use comprehension instead.

  -> Full visual guide: see `04_data_structures/THEORY.md`
"""

import copy


# ==============================================================================
# 1. LIST OPERATIONS & SORTING
# ==============================================================================
def list_operations_demo():
    print("--- 1. List Operations ---")
    nums = [30, 10, 40]
    nums.append(50)               # [30, 10, 40, 50]
    nums.extend([20, 60])         # [30, 10, 40, 50, 20, 60]
    nums.insert(1, 15)            # [30, 15, 10, 40, 50, 20, 60]
    print("After add/insert:", nums)

    popped = nums.pop()           # removes & returns last item (60)
    nums.remove(15)               # removes first occurrence of value 15
    print(f"Popped={popped}, after remove(15): {nums}")

    # sorted() returns new list; .sort() mutates in place and returns None
    print("sorted(reverse=True):", sorted(nums, reverse=True))
    print("Original still:", nums)
    nums.sort()
    print("After nums.sort():", nums)


# ==============================================================================
# 2. ALIASING, SHALLOW COPY & DEEP COPY
# ==============================================================================
def copy_pitfalls_demo():
    print("\n--- 2. Aliasing vs Shallow Copy vs Deep Copy ---")
    original = [[1, 2], [3, 4]]

    alias = original
    shallow = original.copy()
    deep = copy.deepcopy(original)

    original[0].append(99)  # mutates nested inner list!

    print("original:", original)
    print("alias   :", alias, "   <- affected (same outer & inner)")
    print("shallow :", shallow, "   <- affected! (new outer, SAME inner list)")
    print("deep    :", deep, "        <- unaffected (completely independent)")

    # Classic pitfall: `[[0] * 3] * 3` creates 3 references to the SAME row!
    bad_grid = [[0] * 3] * 3
    bad_grid[0][0] = 1
    print("Bad 2D grid [[0]*3]*3 after [0][0]=1:", bad_grid)

    good_grid = [[0] * 3 for _ in range(3)]
    good_grid[0][0] = 1
    print("Good 2D grid via comprehension     :", good_grid)


# ==============================================================================
# 3. LIST COMPREHENSIONS
# ==============================================================================
def comprehensions_demo():
    print("\n--- 3. List Comprehensions ---")
    squares = [n ** 2 for n in range(1, 7)]
    evens = [n for n in range(1, 15) if n % 2 == 0]
    labels = ["even" if n % 2 == 0 else "odd" for n in range(1, 6)]

    # Flattening a 2D matrix
    matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    flat = [val for row in matrix for val in row]

    print("Squares :", squares)
    print("Evens   :", evens)
    print("Labels  :", labels)
    print("Flattened matrix:", flat)


def main():
    list_operations_demo()
    copy_pitfalls_demo()
    comprehensions_demo()


if __name__ == "__main__":
    main()
