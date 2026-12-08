"""Groq LLM factory with clear errors and retry-friendly configuration."""
from __future__ import annotations

from langchain_groq import ChatGroq

from config.settings import (
    GROQ_API_KEY,
    LLM_MODEL,
    FAST_MODEL,
    TEMPERATURE,
    MAX_TOKENS,
)


def _require_key() -> None:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and paste your "
            "free Groq key from https://console.groq.com/keys"
        )


def get_llm(
    model: str | None = None,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
) -> ChatGroq:
    """Main generation model (openai/gpt-oss-120b by default)."""
    _require_key()
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=model or LLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort="low",
        timeout=60,
        max_retries=2,
    )


def get_fast_llm(
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> ChatGroq:
    """Fast model for routing, rewriting, and grading."""
    _require_key()
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=model or FAST_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort="low",
        timeout=45,
        max_retries=2,
    )

def key_count() -> int:
    """Number of Groq API keys configured. Returns 1 for single-key setup."""
    return 1