"""
╔══════════════════════════════════════════════════════════════════════════════╗
║      02. PYDANTIC: Field, VALIDATORS, COMPUTED FIELDS & ADVANCED CHECKS      ║
╚══════════════════════════════════════════════════════════════════════════════╝

  COVERS:
   ├── `Field(...)` constraints (`gt`, `min_length`, `pattern`, `default_factory`)
   ├── `@field_validator` (mode="before" and mode="after")
   ├── `@model_validator` (cross-field validation)
   ├── `@computed_field` (derived properties included in serialization)
   └── Advanced validation: reusable `Annotated[..., AfterValidator(...)]` + `strict`

  -> Full visual guide: see `13_pydantic_validation_and_serialization/THEORY.md`
"""

import sys
from typing import Annotated, List

try:
    from pydantic import (
        AfterValidator,
        BaseModel,
        ConfigDict,
        Field,
        ValidationError,
        computed_field,
        field_validator,
        model_validator,
    )
except ModuleNotFoundError:
    print("Pydantic v2 is required to run this script. Install via: pip install pydantic")
    sys.exit(0)


# Reusable Annotated validator type
def must_be_even(value: int) -> int:
    if value % 2 != 0:
        raise ValueError("must be an even number")
    return value


EvenInt = Annotated[int, AfterValidator(must_be_even)]


class OrderItem(BaseModel):
    sku: str = Field(..., min_length=3, pattern=r"^[A-Z0-9-]+$")
    unit_price: float = Field(..., gt=0, description="Price per unit in INR")
    quantity: int = Field(default=1, ge=1, le=100)
    tags: List[str] = Field(default_factory=list)

    @field_validator("tags", mode="before")
    @classmethod
    def split_comma_tags(cls, raw):
        """`mode='before'` converts comma-separated string into list BEFORE list check."""
        if isinstance(raw, str):
            return [t.strip().lower() for t in raw.split(",") if t.strip()]
        return raw

    @field_validator("sku", mode="after")
    @classmethod
    def reject_test_sku(cls, val):
        if val.startswith("TEST"):
            raise ValueError("TEST SKUs cannot be ordered in production")
        return val

    @computed_field
    @property
    def line_total(self) -> float:
        return round(self.unit_price * self.quantity, 2)


class BookingRange(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    guest_name: str = Field(..., min_length=2)
    start_day: int = Field(..., ge=1, le=31)
    end_day: int = Field(..., ge=1, le=31)
    package_size: EvenInt

    @model_validator(mode="after")
    def verify_day_order(self):
        """Cross-field check after all individual fields succeed."""
        if self.end_day <= self.start_day:
            raise ValueError("end_day must be strictly greater than start_day")
        return self


class StrictPayload(BaseModel):
    model_config = ConfigDict(strict=True)
    count: int


def main():
    print("--- 1. Field, @field_validator & @computed_field ---")
    item = OrderItem(sku="LAP-101", unit_price=45000.5, quantity=2, tags="Electronics, Sale")
    print("Item:", item)
    print("Serialized (includes computed field):", item.model_dump())

    print("\n--- 2. @model_validator & Reusable Annotated Validator ---")
    booking = BookingRange(guest_name="  Asha  ", start_day=10, end_day=15, package_size=4)
    print("Valid booking:", booking)

    try:
        BookingRange(guest_name="Ravi", start_day=20, end_day=15, package_size=3)
    except ValidationError as err:
        print("Caught cross-field + Annotated errors:")
        for e in err.errors():
            print(" ", e["loc"], "->", e["msg"])

    print("\n--- 3. Strict Mode (Disables Coercion) ---")
    try:
        StrictPayload(count="42")  # Rejected in strict=True!
    except ValidationError as err:
        print("Strict mode rejected string '42':", err.errors()[0]["msg"])


if __name__ == "__main__":
    main()
