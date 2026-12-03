"""Pre-flight check before a real run.  From the `src/` folder:

    uv run python -m orchestrator.doctor

Reports, without printing any secret, whether the pieces an interview needs
are in place: LLM keys + reachability, Ollama + embedding model,
the Chroma index, and the Python packages the RAG agent imports.
Exit code is 1 if something required is missing.
"""

from __future__ import annotations

import importlib.util
import os
import sqlite3
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
RAG_DIR = SRC / "rag system agent"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
COLLECTION = "jobs_knowledge"
RAG_PACKAGES = ["chromadb", "sentence_transformers", "rank_bm25", "langchain_chroma",
                "langchain_ollama", "langchain_openai", "pdfplumber"]

results: list[tuple[str, str, str]] = []


def add(status: str, label: str, detail: str = "") -> None:
    results.append((status, label, detail))
    print(f"[{status:<4}] {label}" + (f" - {detail}" if detail else ""))


def check_python() -> None:
    ok = sys.version_info >= (3, 13)
    add("OK" if ok else "FAIL", "Python >= 3.13", sys.version.split()[0])


def check_llm() -> None:
    providers = [p.strip().lower() for p in os.getenv("LLM_PROVIDERS", "groq,openai").split(",") if p.strip()]
    keyed = [p for p in providers if os.getenv(f"{p.upper()}_API_KEY")]
    if not keyed:
        add("FAIL", "LLM API key", f"none of {providers} has a key in .env (e.g. GROQ_API_KEY)")
        return
    add("OK", "LLM API key present", ", ".join(keyed))
    sys.path.insert(0, str(SRC))
    import llm

    for name in keyed:
        try:
            client = llm.get_groq_client() if name == "groq" else llm.get_openai_client()
            client.models.list()
            add("OK", f"{name} reachable")
        except Exception as exc:  # noqa: BLE001
            add("FAIL", f"{name} reachable", f"{type(exc).__name__} (key invalid, no internet, or blocked)")


def check_rag() -> None:
    missing = [m for m in RAG_PACKAGES if importlib.util.find_spec(m) is None]
    if missing:
        add("FAIL", "RAG python packages", f"missing {missing} -> run: uv sync --locked")
    else:
        add("OK", "RAG python packages")

    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if not host.startswith("http"):
        host = f"http://{host}"
    try:
        tags = httpx.get(f"{host}/api/tags", timeout=3.0).json()
        names = [m.get("name", "") for m in tags.get("models", [])]
        if any(n.startswith(EMBEDDING_MODEL.split(":")[0]) for n in names):
            add("OK", f"Ollama running with {EMBEDDING_MODEL}")
        else:
            add("FAIL", "Ollama embedding model", f"run: ollama pull {EMBEDDING_MODEL}")
    except Exception:  # noqa: BLE001
        add("FAIL", "Ollama reachable", f"start it ('ollama serve') - expected at {host}")

    pdfs = list((RAG_DIR / "jobs_info").glob("*.pdf"))
    add("OK" if pdfs else "FAIL", "Knowledge-base PDFs", f"{len(pdfs)} found in rag system agent/jobs_info")

    db = RAG_DIR / "chroma_db" / "chroma.sqlite3"
    try:
        con = sqlite3.connect(db)
        dim = con.execute("select dimension from collections where name=?", (COLLECTION,)).fetchone()
        rows = con.execute("select count(*) from embeddings").fetchone()[0]
        if dim and rows:
            add("OK", "Chroma index", f"{rows} chunks, dimension {dim[0]}")
        else:
            add("WARN", "Chroma index empty", "it will be built on first run (needs Ollama, takes a while)")
    except Exception:  # noqa: BLE001
        add("WARN", "Chroma index not found", "it will be built on first run (needs Ollama, takes a while)")

    cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--cross-encoder--ms-marco-MiniLM-L-6-v2"
    if not cache.exists():
        add("WARN", "Reranker model not cached", "first run downloads it (~90 MB, needs internet)")


def main() -> int:
    load_dotenv(ROOT / ".env")
    print(f"Project: {ROOT}\n.env: {'found' if (ROOT / '.env').exists() else 'MISSING (copy .env.example)'}\n")
    check_python()
    check_llm()
    check_rag()
    failed = [r for r in results if r[0] == "FAIL"]
    warned = [r for r in results if r[0] == "WARN"]
    print(f"\n{len(failed)} problem(s), {len(warned)} warning(s).")
    if not failed and not warned:
        print("Ready: uv run --locked uvicorn --app-dir src orchestrator.api:app")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
