"""Turn text into vectors using the managed (or external) embedding server.

Other modules must call ``embeddings.embed(...)`` through the module (not
``from embeddings import embed``) so tests can replace it.
"""

from __future__ import annotations

import logging
import math

import httpx

import rag_config
from embedding_server import EmbeddingServerError, embedding_server

logger = logging.getLogger("offline_llm.embeddings")


class EmbeddingError(Exception):
    """Embeddings are not configured, not reachable, or returned bad data."""


def model_name() -> str | None:
    """Identifier of the configured embedding model (None when unconfigured)."""
    return embedding_server.model_name()


def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return vector if norm == 0 else [value / norm for value in vector]


async def _request(base_url: str, batch: list[str]) -> list[list[float]]:
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0)) as client:
        response = await client.post(
            f"{base_url}/v1/embeddings",
            json={"input": batch, "model": "embedding"},
        )
        response.raise_for_status()
        items = response.json().get("data") or []

    if len(items) != len(batch):
        raise EmbeddingError(
            f"Embedding server returned {len(items)} vectors for {len(batch)} inputs."
        )
    return [item["embedding"] for item in sorted(items, key=lambda i: i.get("index", 0))]


async def embed(texts: list[str], *, is_query: bool = False) -> list[list[float]]:
    """Embed ``texts``; returns L2-normalised vectors in the same order."""
    if not texts:
        return []

    try:
        base_url = await embedding_server.ensure_running()
    except EmbeddingServerError as exc:
        raise EmbeddingError(str(exc)) from exc

    prefix = rag_config.EMBEDDING_QUERY_PREFIX if is_query else rag_config.EMBEDDING_DOC_PREFIX
    prepared = [f"{prefix}{text}" for text in texts]

    vectors: list[list[float]] = []
    step = rag_config.EMBEDDING_BATCH_SIZE
    for start in range(0, len(prepared), step):
        batch = prepared[start : start + step]
        try:
            vectors.extend(await _request(base_url, batch))
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise EmbeddingError(
                f"Embedding server returned HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise EmbeddingError(f"Embedding request failed: {exc}") from exc

    return [_normalise(vector) for vector in vectors]
