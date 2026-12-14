"""
╔══════════════════════════════════════════════════════════════════════════════╗
║            01. FILE HANDLING: MODES, CONTEXT MANAGERS & SEEK/TELL            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  MODES: `'r'` read | `'w'` overwrite! | `'a'` append | `'x'` create new | `'b'` binary
  `with open(path, mode, encoding="utf-8") as f:` -> GUARANTEES `f.close()` on exit!
  STREAMING LARGE FILES: `for line in f:` reads line-by-line in O(1) memory.

  -> Full visual guide: see `07_file_handling_and_data_formats/THEORY.md`
"""

from pathlib import Path


SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data"


def text_file_demo():
    print("--- 1. Writing, Appending & Reading Text Files ---")
    SAMPLE_DIR.mkdir(exist_ok=True)
    notes_file = SAMPLE_DIR / "revision_notes.txt"

    # Write ('w' overwrites if exists)
    with open(notes_file, mode="w", encoding="utf-8") as f:
        f.write("Line 1: Python uses UTF-8 text encoding.\n")
        f.writelines(["Line 2: Context managers auto-close files.\n"])

    # Append ('a')
    with open(notes_file, mode="a", encoding="utf-8") as f:
        f.write("Line 3: Appended safely without overwriting.\n")

    # Streaming line by line (memory-efficient)
    print(f"Contents of {notes_file.name}:")
    with open(notes_file, mode="r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            print(f"  [{line_no}] {line.rstrip()}")


def file_pointer_and_binary_demo():
    print("\n--- 2. seek(), tell() & Binary Mode ---")
    bin_file = SAMPLE_DIR / "bytes_demo.bin"

    # Binary write & read
    payload = bytes([65, 66, 67, 10, 68, 69])  # ABC\nDE
    with open(bin_file, mode="wb") as f:
        f.write(payload)

    with open(bin_file, mode="rb") as f:
        first_three = f.read(3)
        pos = f.tell()
        f.seek(0)  # rewind to start
        full_data = f.read()

    print(f"First 3 bytes: {first_three} | pointer at: {pos} | full: {full_data}")


def main():
    text_file_demo()
    file_pointer_and_binary_demo()


if __name__ == "__main__":
    main()
