"""Launch the assistant from the project root with the current Python."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    app = root / "app" / "main.py"
    command = [sys.executable, "-m", "streamlit", "run", str(app)]
    raise SystemExit(subprocess.call(command, cwd=root))


if __name__ == "__main__":
    main()
