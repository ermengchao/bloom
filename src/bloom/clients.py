from __future__ import annotations

import os

from openai import AsyncOpenAI, OpenAI

from .types import ExperimentConfig


OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def api_base_url_for_config(config: ExperimentConfig) -> str:
    if config.endpoint:
        return config.endpoint
    raise ValueError("Endpoint is required")


def endpoint_uses_ollama(base_url: str) -> bool:
    return base_url.rstrip("/") == OLLAMA_BASE_URL


def endpoint_uses_openrouter(base_url: str) -> bool:
    return base_url.rstrip("/") == OPENROUTER_BASE_URL


def api_key_for_config(config: ExperimentConfig) -> str:
    base_url = api_base_url_for_config(config)
    if endpoint_uses_ollama(base_url):
        return ""
    if endpoint_uses_openrouter(base_url):
        return os.environ.get("OPENROUTER_API_KEY", "")
    return os.environ.get("OPENAI_API_KEY", "")


def default_headers_for_config(config: ExperimentConfig) -> dict[str, str] | None:
    base_url = api_base_url_for_config(config)
    if not endpoint_uses_openrouter(base_url):
        return None

    headers: dict[str, str] = {}
    if app_url := os.environ.get("OPENROUTER_APP_URL"):
        headers["HTTP-Referer"] = app_url
    if app_title := os.environ.get("OPENROUTER_APP_TITLE"):
        headers["X-OpenRouter-Title"] = app_title
    return headers or None


def openrouter_client_for_config(config: ExperimentConfig) -> OpenAI:
    return OpenAI(
        base_url=api_base_url_for_config(config),
        api_key=api_key_for_config(config),
        default_headers=default_headers_for_config(config),
    )


def pydantic_ai_model_for_config(config: ExperimentConfig):
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    async_client = AsyncOpenAI(
        base_url=api_base_url_for_config(config),
        api_key=api_key_for_config(config),
        default_headers=default_headers_for_config(config),
    )
    provider = OpenAIProvider(
        openai_client=async_client,
    )
    return OpenAIChatModel(config.model, provider=provider)
