"""Build an LLM provider from settings (or from values chosen in the UI sidebar)."""

from __future__ import annotations

import os

from analyst.config import Settings
from analyst.llm.base import LLMError, LLMProvider

PROVIDERS = ("anthropic", "openai", "ollama", "groq")
DEFAULT_MODELS = {
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-4o-mini",
    "ollama": "qwen2.5:7b",
    "groq": "openai/gpt-oss-120b",
}
BASE_URLS = {
    "ollama": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    "groq": "https://api.groq.com/openai/v1",
}
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY", "ollama": None}


def make_provider(
    provider: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    settings: Settings | None = None,
) -> LLMProvider:
    settings = settings or Settings()
    provider = provider.lower()
    if provider == "anthropic":
        from analyst.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model or settings.anthropic_model, api_key=api_key or None,
                                 effort=settings.anthropic_effort)
    if provider in ("openai", "ollama", "groq"):
        from analyst.llm.openai_provider import OpenAICompatibleProvider

        key = api_key or (os.getenv(KEY_ENV[provider]) if KEY_ENV[provider] else None)
        if provider in ("openai", "groq") and not key:
            raise LLMError(f"Set {KEY_ENV[provider]} or paste an API key in the sidebar.")
        base_url = BASE_URLS.get(provider) or settings.openai_base_url
        default_model = settings.openai_model if provider == "openai" else DEFAULT_MODELS[provider]
        if provider == "ollama":
            default_model = os.getenv("OLLAMA_MODEL", default_model)
        if provider == "groq":
            # Groq's free tier allows 8k tokens/min, counting input plus the requested max_tokens.
            return OpenAICompatibleProvider(model or default_model, api_key=key, base_url=base_url,
                                            max_tokens=3000, max_history_chars=16_000)
        return OpenAICompatibleProvider(model or default_model, api_key=key, base_url=base_url)
    raise LLMError(f"Unknown LLM provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}.")
