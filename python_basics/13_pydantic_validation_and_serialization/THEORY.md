# 13. Pydantic v2: Validation, Modeling & Serialization — Deep Dive

> **Goal:** Master **Pydantic v2** — why standard `dataclasses` & raw dicts aren't enough at API/data boundaries, how type coercion & `Field` constraints work, custom validators, nested/self-referencing models, and serialization (`model_dump` / `model_dump_json`).

> [!NOTE]
> **Installation:** Pydantic is a third-party library (written with a fast Rust core `pydantic-core` in v2). Install it before running these scripts:
> ```bash
> pip install pydantic
> ```

### Files in This Module
- [`01_pydantic_foundation_and_conversions.py`](01_pydantic_foundation_and_conversions.py) — Why Pydantic, `BaseModel`, default conversions, mixing with `typing`
- [`02_fields_validators_and_computed.py`](02_fields_validators_and_computed.py) — `Field`, `@field_validator`, `@model_validator`, `@computed_field`, `Annotated` + `strict`
- [`03_nested_self_ref_and_serialization.py`](03_nested_self_ref_and_serialization.py) — Nested models, self-referencing trees, discriminated unions, `ConfigDict` best practices, `model_dump` / `model_dump_json`

---

## 1. Why Pydantic Matters (vs `dict` & `@dataclass`)

Standard Python type hints (`age: int`) and `@dataclass` are **not enforced at runtime**! If an API sends `"age": "twenty"`, `@dataclass` happily stores `"twenty"` until your math crashes 10 functions later.

**Pydantic solves this at the system boundary** ("parse, don't validate"):
1. **Runtime Validation:** Fails immediately with exact field paths and human-readable `ValidationError` messages.
2. **Smart Type Coercion (Default Conversions):** Converts `"42"` -> `42`, `"true"` -> `True`, `"2026-12-06"` -> `datetime.date`.
3. **JSON Schema & Serialization:** One-call export via `.model_dump()` and `.model_dump_json()`.
4. **Speed:** Pydantic v2's core is written in Rust (`pydantic-core`).

---

## 2. Foundation & Default Conversions

When data enters `User(id="101", is_active="true", joined="2026-12-06")`:

```text
  Raw JSON/Dict Input       Pydantic Validation & Coercion        Clean Python Object
  {"id": "101",         ──▶  id: int("101") -> 101             ──▶ user.id == 101 (int)
   "is_active": "true"}      is_active: bool("true") -> True       user.is_active is True
```

- Want **zero coercion** (reject `"101"` for `int`)? Enable **`ConfigDict(strict=True)`** or `StrictInt`!
- Mix seamlessly with `typing`: `Optional[str]`, `List[str]`, `Dict[str, float]`, `Literal["admin", "user"]`, `Union[...]`.

---

## 3. `Field`, Validators & `@computed_field`

### 3.1 `Field(...)` Constraints & Metadata
```python
price: float = Field(..., gt=0, le=1_000_000, description="Price in INR")
tags: List[str] = Field(default_factory=list, max_length=5)
```
- `...` (Ellipsis) marks the field as **required** with no default.
- Numeric bounds: `gt`, `ge`, `lt`, `le`, `multiple_of`.
- String/collection bounds: `min_length`, `max_length`, `pattern=r"..."`.

### 3.2 `@field_validator` vs `@model_validator`

| Validator | Runs on | `mode="before"` vs `mode="after"` | Common Use |
|---|---|---|---|
| `@field_validator("email")` | Single field (must be `@classmethod`) | `"before"` sees raw input *before* Pydantic parses; `"after"` sees typed Python value | Normalize strings, check domain rules |
| `@model_validator(mode="after")` | Entire model (`self`) after all fields pass | `"after"` accesses `self.field_a` & `self.field_b` together | Cross-field checks (`end_date > start_date`, `password == confirm`) |

### 3.3 `@computed_field`
Combines `@computed_field` + `@property` so derived fields (like `total_price = qty * unit_price`) are **included automatically** in `.model_dump()` and `.model_dump_json()`!

---

## 4. Nested, Self-Referencing & Discriminated Models

- **Nested Models:** A `Order` model can contain `address: Address` and `items: List[OrderItem]`. Pydantic validates every level recursively and reports exact nested error locations like `('address', 'pincode')`!
- **Self-Referencing Models:** For trees (categories, org charts, nested comments):
  ```python
  class Category(BaseModel):
      name: str
      children: List["Category"] = Field(default_factory=list)

  Category.model_rebuild()  # Resolves forward string reference!
  ```
- **Advanced Nested Pattern — Discriminated Union:**
  Using `Union[CardPayment, UpiPayment]` with `Field(discriminator="method")` lets Pydantic jump straight to the right sub-model in O(1) without trying every union branch!

---

## 5. Best Practices & Serialization

### Best Practices for Model Design (`model_config = ConfigDict(...)`)
1. `extra="forbid"` on API request models -> rejects unexpected typos/fields instead of silently ignoring them.
2. `str_strip_whitespace=True` -> cleans leading/trailing spaces globally.
3. `frozen=True` -> makes domain models immutable & hashable.
4. `validate_assignment=True` -> re-runs validators if an attribute is mutated later.
5. Always use `default_factory=list` (never `= []`).

### Serialization (`model_dump` & `model_dump_json`)
- `model.model_dump()` -> Python `dict`
  - `exclude={"password_hash"}` / `include={"id", "name"}`
  - `exclude_none=True`, `exclude_unset=True` (awesome for `PATCH` updates!)
  - `by_alias=True` (outputs camelCase API field names if aliased)
- `model.model_dump_json(indent=2)` -> formatted JSON string (handles `datetime`, `UUID`, `Decimal` automatically!).

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. What is the difference between <code>@field_validator(..., mode="before")</code> and <code>mode="after"</code>?</strong></summary>

`mode="before"` receives the **raw unparsed input** (e.g., splitting `"a, b, c"` into a list before `List[str]` validation). `mode="after"` receives the **already type-validated Python value**, which is safer and cleaner for business logic checks.
</details>

<details>
<summary><strong>2. Why is <code>exclude_unset=True</code> important for HTTP <code>PATCH</code> endpoints?</strong></summary>

`model_dump(exclude_unset=True)` returns **only the fields the client actually sent**, preventing default values from accidentally overwriting existing database columns!
</details>
