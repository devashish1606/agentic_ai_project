"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                 02. STRUCTURED DATA: CSV & JSON HANDLING                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

  CSV  : Use `csv.DictWriter` / `csv.DictReader` with `newline=""` (handles quoted commas!)
  JSON : `json.dump(obj, f)` / `json.load(f)` (files) | `dumps`/`loads` (strings)
         dict <-> object | list/tuple -> array | True/False <-> true/false | None <-> null

  -> Full visual guide: see `07_file_handling_and_data_formats/THEORY.md`
"""

import csv
import json
from pathlib import Path


SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data"


def csv_demo():
    print("--- 1. CSV DictWriter & DictReader ---")
    SAMPLE_DIR.mkdir(exist_ok=True)
    csv_path = SAMPLE_DIR / "students.csv"

    rows = [
        {"id": 101, "name": "Asha", "city": "Pune, IN", "score": 92},
        {"id": 102, "name": "Ravi", "city": "Delhi, IN", "score": 85},
        {"id": 103, "name": "Neha", "city": "Bengaluru, IN", "score": 96},
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "city", "score"])
        writer.writeheader()
        writer.writerows(rows)

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Note: CSV values are read back as strings!
            print(f"  ID={row['id']} | {row['name']} ({row['city']}) -> score={int(row['score'])}")


def json_demo():
    print("\n--- 2. JSON Serialization & Deserialization ---")
    json_path = SAMPLE_DIR / "profile.json"

    profile = {
        "course": "Python Revision",
        "topics": ["Basics", "OOP", "Generators"],
        "active": True,
        "extra": None,
        "version": 3.9,
    }

    # Write pretty-printed JSON to file
    with open(json_path, mode="w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    # Read back from file
    with open(json_path, mode="r", encoding="utf-8") as f:
        loaded = json.load(f)

    print("Loaded from JSON file:", loaded)
    print("Compact JSON string  :", json.dumps(loaded, separators=(",", ":")))


def main():
    csv_demo()
    json_demo()


if __name__ == "__main__":
    main()
