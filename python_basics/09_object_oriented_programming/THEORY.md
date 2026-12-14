# 09. Object-Oriented Programming (OOP) — Deep Dive & Revision Guide

> **Goal:** Understand how Python's object model works under the hood — attribute lookup order, `@property` descriptors, cooperative `super()` & MRO, dunder operator overloading, and `@dataclass`.

### Files in This Module
- [`01_classes_objects_and_attributes.py`](01_classes_objects_and_attributes.py) — `__init__`, instance vs class attributes, `@classmethod`, `@staticmethod`
- [`02_encapsulation_and_properties.py`](02_encapsulation_and_properties.py) — Name mangling and `@property` validation
- [`03_inheritance_and_polymorphism.py`](03_inheritance_and_polymorphism.py) — `abc.ABC`, polymorphism, Diamond MRO, `super()`
- [`04_magic_methods_and_dataclasses.py`](04_magic_methods_and_dataclasses.py) — Dunder methods, operator overloading, `@dataclass`
- [`05_composition_and_base_access.py`](05_composition_and_base_access.py) — `__dict__` namespaces, Composition vs Inheritance, 3 ways to access base class

---

## 1. Classes, Objects & Attribute Lookup Order

When you call `acc = BankAccount("Asha", 1000)`:
1. `__new__` allocates the blank object in memory.
2. `__init__(self, ...)` initializes its instance dictionary `acc.__dict__` (`{"owner": "Asha", "balance": 1000.0}`).

### How Python Resolves `obj.attr`
Python checks namespaces in this strict order:
1. `obj.__dict__` (instance attributes)
2. `type(obj).__dict__` (class attributes & methods)
3. Parent classes following the **MRO** (Method Resolution Order)

> [!WARNING]
> **Shadowing & Mutable Class Attribute Traps:**
> 1. Writing `acc1.bank_name = "Other"` does **not** edit `BankAccount.bank_name` — it adds `"bank_name"` inside `acc1.__dict__`, hiding the class attribute for `acc1` only!
> 2. Never put a mutable default like `items = []` on a class body expecting each object to have its own list — every instance shares that single list! Initialize `self.items = []` inside `__init__`.

### Instance vs Class vs Static Methods

| Type | Decorator | Receives | When to Use |
|---|---|---|---|
| **Instance method** | *(none)* | `self` | Reads/updates a specific instance's state |
| **Class method** | `@classmethod` | `cls` | Alternative constructors (`from_csv_string`) or class-wide counters |
| **Static method** | `@staticmethod` | *(nothing)* | Pure utility helper logically related to the class |

---

## 2. Encapsulation, Name Mangling & `@property`

Python avoids Java-style `get_x()` / `set_x()` boilerplate:
- **`name`** -> Public API.
- **`_name`** -> Protected by convention ("internal implementation detail — don't access directly").
- **`__name`** -> **Name-mangled** to `_ClassName__name`. Prevents accidental attribute collisions in subclasses (it is *not* cryptographic security!).

### Why `@property` Is Awesome
Start with a normal attribute `self.celsius`. Later, if you need validation (`>= -273.15`) or a computed value (`fahrenheit`), turn it into `@property` without changing any caller's code (`t.celsius = 100` still works, now running your setter automatically!).

---

## 3. Inheritance, Polymorphism & MRO

```mermaid
flowchart BT
    D["Diamond"] --> L["Left"]
    D --> R["Right"]
    L --> B["Base"]
    R --> B
```

In multiple inheritance (**Diamond Problem**), calling `Parent.__init__(self)` directly would execute `Base` **twice**!
Instead, Python computes a conflict-free linear order (**C3 Linearization**), viewable via `Diamond.mro()`:
`[Diamond, Left, Right, Base, object]`

Calling `super()` delegates to the **next class in `self`'s MRO** — not just "my parent" — so every ancestor runs **exactly once**!

### Abstract Base Classes (`abc.ABC`) & Duck Typing
- **Duck Typing:** Functions don't care about inheritance as long as the passed object has the expected method (e.g., `.area()`).
- **`abc.ABC` + `@abstractmethod`:** Enforces a strict contract at instantiation time — Python refuses to instantiate any subclass that forgot to implement an abstract method.

---

## 4. Dunder Methods & `@dataclass`

Dunder (double-underscore) methods plug your custom classes directly into Python's built-in syntax:
- **`__repr__` vs `__str__`:** `__repr__` is for developers/debugging (`Vector2D(3, 4)`); `__str__` is for end users (`<3, 4>`). If `__str__` is omitted, Python falls back to `__repr__`.
- **Operator overloading (`__add__`, `__eq__`, `__lt__`):** Return `NotImplemented` (do *not* raise `TypeError`) if `other` is an unknown type — that lets Python try `other.__radd__(self)` automatically!
- **`@dataclass`:** Auto-generates `__init__`, `__repr__`, `__eq__`, and (with `order=True`) comparison methods. Always use `field(default_factory=list)` for mutable fields!

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. Why should <code>__add__</code> return <code>NotImplemented</code> instead of raising <code>TypeError</code> when <code>other</code> has an unsupported type?</strong></summary>

Returning `NotImplemented` tells Python to give `other.__radd__(self)` a chance before raising `TypeError`. Raising `TypeError` immediately blocks reflected operations!
</details>

<details>
<summary><strong>2. What is the difference between <code>@classmethod</code> and <code>@staticmethod</code>?</strong></summary>

`@classmethod` receives the class `cls` as its first argument (so it works properly with subclasses when used as an alternative constructor like `SubClass.from_csv(...)`). `@staticmethod` receives neither `self` nor `cls`.
</details>
