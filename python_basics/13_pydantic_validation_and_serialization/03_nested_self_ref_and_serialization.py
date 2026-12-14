"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     03. NESTED, SELF-REFERENCING, DESIGN BEST PRACTICES & SERIALIZATION      ║
╚══════════════════════════════════════════════════════════════════════════════╝

  COVERS:
   ├── Nested models (Address inside CustomerOrder)
   ├── Self-referencing models (Tree nodes + `model_rebuild()`)
   ├── Advanced nested pattern: Discriminated Union (`Field(discriminator=...)`)
   ├── Model design best practices (`ConfigDict`: extra='forbid', frozen, aliases)
   └── Serialization: `model_dump()` & `model_dump_json()` options

  -> Full visual guide: see `13_pydantic_validation_and_serialization/THEORY.md`
"""

import sys
from typing import List, Literal, Optional, Union

try:
    from pydantic import BaseModel, ConfigDict, Field
except ModuleNotFoundError:
    print("Pydantic v2 is required to run this script. Install via: pip install pydantic")
    sys.exit(0)


# ==============================================================================
# 1. NESTED MODELS + DISCRIMINATED UNION (ADVANCED NESTED PATTERN)
# ==============================================================================
class Address(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    city: str
    pincode: str = Field(..., pattern=r"^\d{6}$")


class CardPayment(BaseModel):
    method: Literal["card"]
    last4: str = Field(..., min_length=4, max_length=4)


class UpiPayment(BaseModel):
    method: Literal["upi"]
    vpa: str


PaymentMethod = Union[CardPayment, UpiPayment]


class CustomerOrder(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        str_strip_whitespace=True,
    )

    order_id: int = Field(..., alias="orderId")
    customer_name: str
    internal_note: Optional[str] = None
    shipping_address: Address
    payment: PaymentMethod = Field(..., discriminator="method")


# ==============================================================================
# 2. SELF-REFERENCING MODEL (RECURSIVE TREE)
# ==============================================================================
class CategoryNode(BaseModel):
    name: str
    subcategories: List["CategoryNode"] = Field(default_factory=list)


CategoryNode.model_rebuild()  # Resolves forward reference "CategoryNode"


def main():
    print("--- 1. Nested Model + Discriminated Union ---")
    order = CustomerOrder(
        orderId=501,
        customer_name="  Asha  ",
        shipping_address={"city": "Pune", "pincode": "411001"},
        payment={"method": "upi", "vpa": "asha@upi"},
    )
    print("Parsed payment type:", type(order.payment).__name__, "->", order.payment)

    print("\n--- 2. Self-Referencing Tree Model ---")
    tree = CategoryNode(
        name="Programming",
        subcategories=[
            CategoryNode(name="Python", subcategories=[CategoryNode(name="Pydantic")]),
            CategoryNode(name="Databases"),
        ],
    )
    print("Tree JSON:\n" + tree.model_dump_json(indent=2))

    print("\n--- 3. model_dump() & model_dump_json() Serialization Options ---")
    print("Default dict :", order.model_dump())
    print("Exclude None :", order.model_dump(exclude_none=True))
    print("By API alias :", order.model_dump(by_alias=True, exclude={"internal_note"}))
    print("JSON string  :", order.model_dump_json(by_alias=True, exclude_none=True))


if __name__ == "__main__":
    main()
