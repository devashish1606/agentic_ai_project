"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          04. MAGIC (DUNDER) METHODS, OPERATOR OVERLOADING & DATACLASS        ║
╚══════════════════════════════════════════════════════════════════════════════╝

  DUNDER HOOKS:
   ├── `__str__` / `__repr__`  -> `print(obj)` / debug representation
   ├── `__add__` / `__eq__`    -> `a + b` / `a == b` (return NotImplemented if unknown)
   ├── `__len__` / `__getitem__` -> `len(obj)` / `obj[i]`
   └── `@dataclass`            -> auto-generates `__init__`, `__repr__`, `__eq__`

  -> Full visual guide: see `09_object_oriented_programming/THEORY.md`
"""

from dataclasses import dataclass, field
from functools import total_ordering


# ==============================================================================
# 1. OPERATOR OVERLOADING & DUNDER METHODS
# ==============================================================================
@total_ordering
class Vector2D:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __repr__(self):
        return f"Vector2D({self.x!r}, {self.y!r})"

    def __str__(self):
        return f"<{self.x}, {self.y}>"

    def __add__(self, other):
        if not isinstance(other, Vector2D):
            return NotImplemented
        return Vector2D(self.x + other.x, self.y + other.y)

    def __eq__(self, other):
        if not isinstance(other, Vector2D):
            return NotImplemented
        return (self.x, self.y) == (other.x, other.y)

    def __lt__(self, other):
        if not isinstance(other, Vector2D):
            return NotImplemented
        return (self.x ** 2 + self.y ** 2) < (other.x ** 2 + other.y ** 2)

    def __len__(self):
        return 2

    def __getitem__(self, index):
        if index == 0:
            return self.x
        if index == 1:
            return self.y
        raise IndexError("Vector2D only has indices 0 and 1")


# ==============================================================================
# 2. DATACLASSES
# ==============================================================================
@dataclass(order=True)
class StudentRecord:
    marks: float
    name: str
    subjects: list = field(default_factory=list, compare=False)


def main():
    print("--- 1. Magic Methods & Operator Overloading ---")
    v1 = Vector2D(3, 4)
    v2 = Vector2D(1, 2)
    print("str(v1) :", str(v1), "| repr(v1):", repr(v1))
    print("v1 + v2 :", v1 + v2)
    print("v1 > v2 :", v1 > v2)
    print("len(v1) :", len(v1), "| v1[0], v1[1]:", v1[0], v1[1])

    print("\n--- 2. @dataclass ---")
    s1 = StudentRecord(89.5, "Asha", ["Python", "Math"])
    s2 = StudentRecord(94.0, "Ravi", ["Python"])
    print("s1:", s1)
    print("s1 < s2:", s1 < s2)


if __name__ == "__main__":
    main()
