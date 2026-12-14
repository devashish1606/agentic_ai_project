# Python Complete Revision & Learning Guide

A visually structured, deep-dive Python curriculum organized by topic. Every folder contains:
1. **`THEORY.md`** — Visual mental models, Mermaid flowcharts, step-by-step memory traces, comparison tables, and self-check quizzes.
2. **Runnable `.py` scripts** — Annotated with visual ASCII headers, edge cases, and practical examples (safe to run without blocking on `input()`).

> **Note:** Folders `01_`–`12_` use the Python standard library only. Folder `13_pydantic_validation_and_serialization/` uses **Pydantic v2** (`pip install pydantic`).

---

## Revision Map

| # | Folder | Visual Theory Guide | Topics Covered |
|---|--------|---------------------|----------------|
| 01 | **Python Fundamentals** | [01_python_fundamentals/THEORY.md](01_python_fundamentals/THEORY.md) | Execution model, memory & `id()`, data types, operators & precedence |
| 02 | **Control Flow** | [02_control_flow/THEORY.md](02_control_flow/THEORY.md) | Conditionals, guard clauses, ternary, `for`/`while`, `loop...else` |
| 03 | **Strings & Text** | [03_strings_and_text/THEORY.md](03_strings_and_text/THEORY.md) | Immutability, Unicode, slicing, string methods, formatting |
| 04 | **Data Structures** | [04_data_structures/THEORY.md](04_data_structures/THEORY.md) | Lists, shallow vs deep copy, tuples, sets, dicts & `collections` |
| 05 | **Functions & FP** | [05_functions_and_functional_programming/THEORY.md](05_functions_and_functional_programming/THEORY.md) | Parameters, `*args`/`**kwargs`, recursion, LEGB, closures, `lambda` |
| 06 | **Modules & Packages** | [06_modules_and_packages/THEORY.md](06_modules_and_packages/THEORY.md) | Import system, `sys.path`, `__main__`, custom `my_package` |
| 07 | **File Handling & Formats** | [07_file_handling_and_data_formats/THEORY.md](07_file_handling_and_data_formats/THEORY.md) | File modes, `with` context manager, `seek`/`tell`, CSV & JSON |
| 08 | **Exceptions & Projects** | [08_exception_handling_and_debugging/THEORY.md](08_exception_handling_and_debugging/THEORY.md) | `try/except/else/finally`, custom exceptions, file I/O + checkout mini project |
| 09 | **Object-Oriented Python** | [09_object_oriented_programming/THEORY.md](09_object_oriented_programming/THEORY.md) | Classes, `__dict__`, `@property`, inheritance vs composition, 3 base-access ways, MRO, dunders, `@dataclass` |
| 10 | **Advanced Python** | [10_advanced_python_concepts/THEORY.md](10_advanced_python_concepts/THEORY.md) | Iterators, infinite generators, `.send()`, `.close()`, `yield from`, logger/auth decorators, context managers, regex |
| 11 | **Concurrency & Threads** | [11_concurrency_threading_and_multiprocessing/THEORY.md](11_concurrency_threading_and_multiprocessing/THEORY.md) | Concurrency vs parallelism, GIL, daemon threads, `Lock`, race conditions, deadlocks, `cProfile`, `Process`/`Queue`/`Value` |
| 12 | **Asyncio & Executors** | [12_asyncio_and_async_patterns/THEORY.md](12_asyncio_and_async_patterns/THEORY.md) | Event loop, coroutines, `await`, `gather`, mixing threads (`to_thread`) & processes (`ProcessPoolExecutor`) |
| 13 | **Pydantic v2** | [13_pydantic_validation_and_serialization/THEORY.md](13_pydantic_validation_and_serialization/THEORY.md) | `BaseModel`, default coercion, `Field`, `@field_validator`, `@model_validator`, `@computed_field`, nested/self-ref/unions, `model_dump` |

---

## How to Study With This Repo

1. **Open `THEORY.md`** in any topic folder first (Markdown Preview recommended).
2. **Read & run the `.py` files** in that folder:
   ```bash
   python3 11_concurrency_threading_and_multiprocessing/01_concurrency_gil_and_threads.py
   ```
3. **Install Pydantic v2** when revising folder `13_`:
   ```bash
   pip install pydantic
   ```
