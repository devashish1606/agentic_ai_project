r"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             03. INHERITANCE, super(), MRO, POLYMORPHISM & ABCs               ║
╚══════════════════════════════════════════════════════════════════════════════╝

  DIAMOND MRO:      Base
                   /    \
                 Left  Right     Diamond.mro() -> [Diamond, Left, Right, Base, object]
                   \    /
                   Diamond       `super()` follows MRO so `Base` runs ONCE!

  `abc.ABC` + `@abstractmethod` enforces a strict interface contract on subclasses.

  -> Full visual guide: see `09_object_oriented_programming/THEORY.md`
"""

from abc import ABC, abstractmethod
import math


# ==============================================================================
# 1. ABSTRACT BASE CLASS & POLYMORPHISM
# ==============================================================================
class Shape(ABC):
    """Abstract base class defining the Shape contract."""

    @abstractmethod
    def area(self):
        """Compute area of the shape."""

    def describe(self):
        return f"{type(self).__name__}(area={self.area():.2f})"


class Rectangle(Shape):
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def area(self):
        return self.width * self.height


class Circle(Shape):
    def __init__(self, radius):
        self.radius = radius

    def area(self):
        return math.pi * (self.radius ** 2)


# ==============================================================================
# 2. MULTIPLE INHERITANCE, DIAMOND PROBLEM & MRO
# ==============================================================================
class Base:
    def greet(self):
        return ["Base"]


class Left(Base):
    def greet(self):
        return ["Left"] + super().greet()


class Right(Base):
    def greet(self):
        return ["Right"] + super().greet()


class Diamond(Left, Right):
    def greet(self):
        return ["Diamond"] + super().greet()


def main():
    print("--- 1. ABC & Polymorphism ---")
    shapes = [Rectangle(4, 5), Circle(3)]
    for shape in shapes:  # polymorphic call: same interface, different implementations
        print(" ", shape.describe())

    print("isinstance(Rectangle, Shape):", isinstance(shapes[0], Shape))

    try:
        Shape()  # type: ignore[abstract]
    except TypeError as exc:
        print("Cannot instantiate ABC directly:", exc)

    print("\n--- 2. Cooperative Multiple Inheritance & MRO ---")
    d = Diamond()
    print("Call chain via super():", " -> ".join(d.greet()))
    print("Diamond.mro():", [cls.__name__ for cls in Diamond.mro()])


if __name__ == "__main__":
    main()
