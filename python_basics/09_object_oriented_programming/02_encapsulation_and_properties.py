"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                  02. ENCAPSULATION, NAME MANGLING & @property                ║
╚══════════════════════════════════════════════════════════════════════════════╝

  VISIBILITY: `pub` (public) | `_prot` (internal convention) | `__priv` (_Cls__priv)
  `@property`: keeps clean `obj.celsius = 100` syntax while running validation!

  -> Full visual guide: see `09_object_oriented_programming/THEORY.md`
"""


class Temperature:
    def __init__(self, celsius):
        self._id_tag = "THERM-01"   # protected by convention
        self.__secret_offset = 0.0  # name-mangled to _Temperature__secret_offset
        self.celsius = celsius      # goes through the setter validation immediately!

    @property
    def celsius(self):
        return self._celsius

    @celsius.setter
    def celsius(self, value):
        if value < -273.15:
            raise ValueError("Temperature cannot be below absolute zero (-273.15°C)")
        self._celsius = float(value)

    @property
    def fahrenheit(self):
        """Read-only computed property (no setter defined)."""
        return (self._celsius * 9 / 5) + 32


def main():
    print("--- 1. @property Validation & Computed Attributes ---")
    t = Temperature(25)
    print(f"Celsius: {t.celsius}°C | Fahrenheit: {t.fahrenheit}°F")

    t.celsius = 100
    print(f"Updated: {t.celsius}°C | Fahrenheit: {t.fahrenheit}°F")

    try:
        t.celsius = -300
    except ValueError as exc:
        print("Setter validation caught:", exc)

    try:
        t.fahrenheit = 50  # type: ignore[misc]
    except AttributeError as exc:
        print("Read-only property caught:", exc)

    print("\n--- 2. Name Mangling Inspection ---")
    print("Mangled attribute exists as _Temperature__secret_offset:",
          hasattr(t, "_Temperature__secret_offset"))


if __name__ == "__main__":
    main()
