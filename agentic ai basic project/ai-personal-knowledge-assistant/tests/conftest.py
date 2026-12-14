"""Pytest setup shared by every test.

ChromaDB sends anonymous telemetry unless this variable is set before it is
imported. Tests also must not call the OpenAI API.
"""

from __future__ import annotations

import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
