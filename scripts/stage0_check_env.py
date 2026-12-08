"""Stage 0 environment checker. Run from project root."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED = [
    "dotenv",
    "langchain_core",
    "langchain_groq",
    "langgraph",
    "faiss",
    "sentence_transformers",
    "pandas",
    "numpy",
    "matplotlib",
    "seaborn",
    "sklearn",
    "tiktoken",
    "requests",
]


def check_packages() -> bool:
    ok = True
    print("Package check")
    print("-" * 50)
    for name in REQUIRED:
        try:
            importlib.import_module(name)
            print(f"  [OK]   {name}")
        except Exception as exc:
            ok = False
            print(f"  [FAIL] {name}: {exc}")
    return ok


def check_key() -> bool:
    from config.settings import GROQ_API_KEY

    print("\nGroq key check")
    print("-" * 50)
    if GROQ_API_KEY:
        print(f"  [OK]   GROQ_API_KEY found (ends with ...{GROQ_API_KEY[-4:]})")
        return True
    print("  [FAIL] GROQ_API_KEY not set. Create .env from .env.example.")
    return False


def check_llm() -> bool:
    print("\nGroq LLM live check")
    print("-" * 50)
    try:
        from src.llm import get_fast_llm

        llm = get_fast_llm(max_tokens=200)
        response = llm.invoke("Reply with exactly: STAGE0_OK")
        text = response.content.strip()
        print(f"  [OK]   Model responded: {text[:80]}")
        return "STAGE0_OK" in text.upper()
    except Exception as exc:
        print(f"  [FAIL] LLM call failed: {exc}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("AskAgent — Stage 0 environment check")
    print("=" * 60)
    packages_ok = check_packages()
    key_ok = check_key()
    llm_ok = check_llm() if key_ok else False
    print("\n" + "=" * 60)
    if packages_ok and key_ok and llm_ok:
        print("RESULT: READY for Stage 1.")
    else:
        print("RESULT: FIX the failed items before Stage 1.")
        print("  pip install -r requirements.txt")
        print("  cp .env.example .env   then edit .env")
    print("=" * 60)
