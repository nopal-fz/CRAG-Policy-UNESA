"""Chat model factory so the app runs on local Ollama or on Groq (for hosted demos)."""
from __future__ import annotations

import os

DEFAULT_MODELS = {"ollama": "qwen2.5:7b-instruct", "groq": "openai/gpt-oss-20b"}


def llm_provider() -> str:
    return os.getenv("LLM_PROVIDER", "ollama").strip().lower()


def default_model(provider: str | None = None) -> str:
    provider = provider or llm_provider()
    return os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(provider, DEFAULT_MODELS["ollama"])


def get_chat_model(model: str | None = None, temperature: float = 0.0, provider: str | None = None):
    provider = provider or llm_provider()
    model = model or default_model(provider)
    if provider == "groq":
        from langchain_groq import ChatGroq  # needs GROQ_API_KEY

        return ChatGroq(model=model, temperature=temperature, max_retries=3)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, base_url=os.getenv("OLLAMA_BASE_URL"), temperature=temperature)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (use 'ollama' or 'groq')")
