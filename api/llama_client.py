"""Backward-compatible async client for model inference.

The default adapter uses llama.cpp's OpenAI-compatible API.
Runtime URL selection and existing public functions remain available.
"""

from __future__ import annotations

import os

import httpx

from model_adapters import LlamaCppAdapter, ModelAdapter

EXTERNAL_LLAMA_BASE_URL = os.getenv(
    "LLAMA_BASE_URL", "http://127.0.0.1:8080"
).rstrip("/")

# Backwards-compatible alias for code that only needs the external default.
LLAMA_BASE_URL = EXTERNAL_LLAMA_BASE_URL

TIMEOUT = httpx.Timeout(
    connect=5.0,
    read=300.0,
    write=30.0,
    pool=5.0,
)

_runtime_base_url: str | None = None


def set_runtime_base_url(url: str | None) -> None:
    """Point chat traffic at a managed llama-server or external fallback."""
    global _runtime_base_url
    _runtime_base_url = url.rstrip("/") if url else None


def get_base_url() -> str:
    """Return the URL chat traffic should use right now."""
    return _runtime_base_url or EXTERNAL_LLAMA_BASE_URL


def is_managed() -> bool:
    return _runtime_base_url is not None


# The adapter resolves the URL dynamically, so managed runtime changes
# continue to work without recreating the adapter.
_default_adapter: ModelAdapter = LlamaCppAdapter(
    base_url_provider=get_base_url,
    timeout=TIMEOUT,
)


async def check_health():
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        response = await client.get(f"{get_base_url()}/health")
        response.raise_for_status()
        return response.json()


async def list_models():
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        response = await client.get(f"{get_base_url()}/v1/models")
        response.raise_for_status()
        return response.json()


def _message_text(message: dict) -> str:
    """Return visible text, falling back to reasoning output."""
    return LlamaCppAdapter._message_text(message)


async def chat(messages, temperature=0.2, max_tokens=512, top_p=0.9, sampling_top_k=40):
    """Backward-compatible non-streaming inference function."""
    return await _default_adapter.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        sampling_top_k=sampling_top_k,
    )


async def stream_chat(messages, temperature=0.2, max_tokens=512, top_p=0.9, sampling_top_k=40):
    """Backward-compatible streaming inference function."""
    async for chunk in _default_adapter.stream_chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        sampling_top_k=sampling_top_k,
    ):
        yield chunk
