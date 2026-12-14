# 07. File Handling & Structured Data — Deep Dive & Revision Guide

> **Goal:** Read and write text, binary, CSV, and JSON files safely using context managers, UTF-8 encoding, and O(1)-memory streaming.

### Files in This Module
- [`01_text_and_binary_files.py`](01_text_and_binary_files.py) — File modes, `with open(...)`, streaming, `seek()` / `tell()`, binary files
- [`02_csv_and_json_handling.py`](02_csv_and_json_handling.py) — `csv.DictReader`/`DictWriter`, `json.dump`/`load`

---

## 1. Why `with open(...)` Is Mandatory in Good Python

When you open a file without `with`:
1. If an exception happens before `f.close()`, the file handle stays open (**resource leak**).
2. Operating systems **buffer** writes in RAM — if a file isn't closed/flushed cleanly, your written data may never reach disk!

```python
with open(path, mode="r", encoding="utf-8") as f:
    for line in f:
        process(line)
# Python automatically calls f.close() here — even if an error occurred!
```

### Text vs Binary & Encoding
- **Text mode (`"r"`, `"w"`, `"a"`):** Decodes bytes from disk into Python `str` using `encoding` and translates line endings (`\r\n` <-> `\n`). **Always pass `encoding="utf-8"`** so your code behaves identically on macOS, Linux, and Windows.
- **Binary mode (`"rb"`, `"wb"`):** Reads/writes raw `bytes` with zero decoding or newline translation (for images, PDFs, audio, serialized binaries). Do **not** pass `encoding=` in binary mode.

---

## 2. File Modes & Reading Strategies

| Mode | Purpose | File Exists? | File Missing? |
|---|---|---|---|
| `"r"` | Read (default) | Starts at offset `0` | `FileNotFoundError` |
| `"w"` | Write | **Erases existing contents!** | Creates empty file |
| `"a"` | Append | Moves pointer to end | Creates empty file |
| `"x"` | Exclusive create | `FileExistsError` | Creates empty file |
| `"r+"` | Read + Write | Starts at offset `0` (no truncate) | `FileNotFoundError` |

### How to Read Files Without Running Out of RAM
- `f.read()` -> reads the **entire** file into one giant string (dangerous for GB-sized logs).
- `f.readlines()` -> loads **all** lines into a `list` in RAM.
- **`for line in f:`** -> streams **one line at a time** in O(1) memory (best practice!).
- `f.tell()` reports the current byte position; `f.seek(0)` rewinds back to the start.

> [!TIP]
> **Prefer `pathlib.Path` over string paths:**
> `Path(__file__).resolve().parent / "sample_data" / "notes.txt"` works seamlessly across macOS, Linux, and Windows!

---

## 3. CSV & JSON Best Practices

### 3.1 CSV (`csv` module)
- **Never parse CSV with `line.split(",")`!** A value like `"Pune, IN"` has a comma *inside quotes* and would break `.split(",")`.
- Always open CSV files with `newline=""` (`open(p, "w", newline="", encoding="utf-8")`) so the `csv` module controls line endings cleanly.
- Prefer **`csv.DictReader`** / **`csv.DictWriter`** so you access fields by column name (`row["score"]`) rather than fragile numeric indices (`row[3]`).
- Remember: **every value read from CSV is a `str`** — cast numbers explicitly (`int(row["score"])`).

### 3.2 JSON (`json` module)
- Remember the `s` suffix rule:
  - `json.dump(obj, file)` / `json.load(file)` -> **Files**
  - `json.dumps(obj)` / `json.loads(text)` -> **Strings** (`s` = string)
- JSON only supports `dict` (with `str` keys), `list`, `str`, `int`/`float`, `bool`, and `None`. Sets, tuples (converted to JSON arrays), and custom objects are not directly JSON-serializable without custom conversion.

---

## Quick Self-Check (Click to Reveal Answers)

<details>
<summary><strong>1. What happens if you open an existing 100-line file with <code>open("data.txt", "w")</code> and exit immediately without writing?</strong></summary>

Opening with `"w"` **truncates the file to 0 bytes immediately** — all 100 lines are wiped! Use `"a"` to append or `"x"` to avoid overwriting existing files.
</details>

<details>
<summary><strong>2. Why does <code>open("out.csv", "w", newline="")</code> pass <code>newline=""</code>?</strong></summary>

Python's `csv.writer` writes `\r\n` by default. Without `newline=""`, Windows text mode translates `\n` into `\r\n` again, producing blank rows between every CSV line!
</details>
