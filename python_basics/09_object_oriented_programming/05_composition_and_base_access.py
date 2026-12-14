"""
╔══════════════════════════════════════════════════════════════════════════════╗
║      05. NAMESPACES, COMPOSITION VS INHERITANCE & 3 WAYS TO ACCESS BASE      ║
╚══════════════════════════════════════════════════════════════════════════════╝

  1. NAMESPACES (`__dict__`):
     `obj.__dict__` holds instance attributes; `Cls.__dict__` holds class methods/attrs.

  2. COMPOSITION ("Has-A") vs INHERITANCE ("Is-A"):
     ├── Inheritance : `ElectricCar` IS-A `Car`
     └── Composition : `Car` HAS-A `Engine` (more flexible, avoids deep hierarchies!)

  3. 3 WAYS TO ACCESS BASE CLASS METHODS:
     ├── (1) `BaseClass.method(self, ...)`     -> explicit, but BREAKS Diamond MRO!
     ├── (2) `super().method(...)`             -> Python 3 recommended (MRO-aware!)
     └── (3) `super(CurrentCls, self).method()`-> explicit starting point in MRO

  -> Full visual guide: see `09_object_oriented_programming/THEORY.md`
"""


# ==============================================================================
# 1. CLASS AND OBJECT NAMESPACE (__dict__)
# ==============================================================================
class ChaiCup:
    origin = "Assam"  # lives in ChaiCup.__dict__

    def __init__(self, size_ml):
        self.size_ml = size_ml  # lives in self.__dict__


def namespace_demo():
    print("--- 1. Class & Object Namespaces ---")
    cup = ChaiCup(150)
    print("cup.__dict__ (instance):", cup.__dict__)
    print("ChaiCup.__dict__ keys :", [k for k in ChaiCup.__dict__ if not k.startswith("__")])

    # Shadowing adds `origin` to cup.__dict__ without touching ChaiCup.origin
    cup.origin = "Darjeeling"
    print("After shadowing -> cup.__dict__:", cup.__dict__)
    print("ChaiCup.origin still:", ChaiCup.origin)


# ==============================================================================
# 2. INHERITANCE ("IS-A") VS COMPOSITION ("HAS-A")
# ==============================================================================
class Engine:
    """Independent component class used via Composition."""

    def __init__(self, fuel_type, horsepower):
        self.fuel_type = fuel_type
        self.horsepower = horsepower

    def start(self):
        return f"{self.fuel_type} engine ({self.horsepower} HP) started"


class Vehicle:
    """Base class for Inheritance."""

    def __init__(self, brand):
        self.brand = brand


class Car(Vehicle):
    """
    Uses BOTH:
      - Inheritance: Car IS-A Vehicle
      - Composition: Car HAS-A Engine (swappable without changing Car hierarchy!)
    """

    def __init__(self, brand, engine):
        super().__init__(brand)
        self.engine = engine  # Composition

    def drive(self):
        return f"{self.brand}: {self.engine.start()} -> driving!"


def composition_demo():
    print("\n--- 2. Inheritance vs Composition ---")
    petrol_car = Car("Swift", Engine("Petrol", 90))
    ev_car = Car("Nexon EV", Engine("Electric", 140))
    print(" ", petrol_car.drive())
    print(" ", ev_car.drive())


# ==============================================================================
# 3. THREE WAYS TO ACCESS A BASE CLASS
# ==============================================================================
class LoggerBase:
    def log(self, msg):
        return f"[Base] {msg}"


class TimestampMixin(LoggerBase):
    def log(self, msg):
        return f"[2026-12-06] {super().log(msg)}"


class DirectCallChild(LoggerBase):
    """Way 1: Direct Parent.method(self, ...) — hardcodes parent, skips MRO siblings."""

    def log(self, msg):
        return LoggerBase.log(self, msg) + " (via Direct Base Call)"


class SuperChild(TimestampMixin):
    """Way 2: `super().method(...)` — modern Python 3 MRO-cooperative way (BEST)."""

    def log(self, msg):
        return super().log(msg) + " (via super())"


class ExplicitSuperChild(TimestampMixin):
    """Way 3: `super(CurrentClass, self).method(...)` — skips straight past TimestampMixin!"""

    def log(self, msg):
        # Starts MRO lookup AFTER TimestampMixin, bypassing TimestampMixin.log!
        return super(TimestampMixin, self).log(msg) + " (via super(TimestampMixin, self))"


def base_access_demo():
    print("\n--- 3. Three Ways to Access Base Class ---")
    print("1) Direct Base Call    :", DirectCallChild().log("Saved"))
    print("2) Python 3 super()    :", SuperChild().log("Saved"))
    print("3) Explicit super(C, s):", ExplicitSuperChild().log("Saved"))


def main():
    namespace_demo()
    composition_demo()
    base_access_demo()


if __name__ == "__main__":
    main()
