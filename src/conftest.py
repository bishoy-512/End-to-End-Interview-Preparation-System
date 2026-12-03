"""Test isolation: tests must never read a developer's .env or call real services."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dotenv

# Modules call load_dotenv() on import/use; without this a local .env (API keys)
# would leak into the tests and could trigger real network calls.
dotenv.load_dotenv = lambda *args, **kwargs: False

for _var in ("GROQ_API_KEY", "OPENAI_API_KEY"):
    os.environ.pop(_var, None)
os.environ.setdefault("ORCH_DB", ":memory:")
