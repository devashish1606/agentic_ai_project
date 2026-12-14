"""
`my_package` — Example Custom Python Package.

THEORY:
- `__init__.py` executes once when the package is first imported.
- It can expose a clean public API at the package level and define `__all__`
  to control what `from my_package import *` exports.
"""

from .math_utils import clamp, is_prime
from .string_utils import slugify

__all__ = ["is_prime", "clamp", "slugify"]
__version__ = "1.0.0"
