"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       01. PYDANTIC v2: FOUNDATION, DEFAULT CONVERSIONS & TYPING MIX          ║
╚══════════════════════════════════════════════════════════════════════════════╝

  COVERS:
   ├── Why Pydantic matters (runtime parsing vs static-only hints)
   ├── Foundation: `BaseModel` & structured `ValidationError`
   ├── Default conversions (smart coercion: "42" -> 42, "true" -> True, ISO date)
   └── Mixing Pydantic with `typing` (`List`, `Dict`, `Optional`, `Literal`)

  -> Full visual guide: see `13_pydantic_validation_and_serialization/THEORY.md`
"""

from datetime import date
import sys
from typing import Dict, List, Literal, Optional

try:
    from pydantic import BaseModel, ValidationError
except ModuleNotFoundError:
    print("Pydantic v2 is required to run this script. Install via: pip install pydantic")
    sys.exit(0)


# ==============================================================================
# 1. FOUNDATION MODEL + MIXING WITH TYPING
# ==============================================================================
class StudentProfile(BaseModel):
    student_id: int
    name: str
    gpa: float
    is_enrolled: bool = True
    joined_on: date
    role: Literal["undergrad", "postgrad"] = "undergrad"
    skills: List[str] = []
    scores: Dict[str, int] = {}
    bio: Optional[str] = None


def foundation_and_conversions_demo():
    print("--- 1. BaseModel & Default Type Conversions ---")
    # Notice: id, gpa, is_enrolled, joined_on, and scores values are STRINGS!
    raw_payload = {
        "student_id": "1042",
        "name": "Asha Sharma",
        "gpa": "8.95",
        "is_enrolled": "true",
        "joined_on": "2026-08-01",
        "role": "undergrad",
        "skills": ("Python", "SQL"),  # tuple coerced to list[str]
        "scores": {"Python": "95", "DBMS": "88"},
    }

    student = StudentProfile(**raw_payload)
    print("Parsed object:", student)
    print(
        f"Coerced types -> id:{type(student.student_id).__name__}, "
        f"gpa:{type(student.gpa).__name__}, "
        f"enrolled:{student.is_enrolled} ({type(student.is_enrolled).__name__}), "
        f"joined:{type(student.joined_on).__name__}"
    )


def validation_error_demo():
    print("\n--- 2. Structured ValidationError on Bad Data ---")
    bad_payload = {
        "student_id": "not-a-number",
        "name": "Ravi",
        "gpa": "high",
        "joined_on": "2026-99-99",
        "role": "professor",  # not in Literal["undergrad", "postgrad"]
    }
    try:
        StudentProfile(**bad_payload)
    except ValidationError as err:
        print(f"Caught {err.error_count()} validation errors:")
        for issue in err.errors():
            print(f"  - field={issue['loc']} | type={issue['type']} | msg={issue['msg']}")


def main():
    foundation_and_conversions_demo()
    validation_error_demo()


if __name__ == "__main__":
    main()
