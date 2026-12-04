"""Common interface for inference model adapters."""

from typing import AsyncIterator, Protocol


class ModelAdapter(Protocol):
    """Interface implemented by supported inference backends."""

    async def chat(
        self,
        messages,
        temperature=0.2,
        max_tokens=512,
        top_p=0.9,
        sampling_top_k=40,
    ) -> dict:
        ...

    def stream_chat(
        self,
        messages,
        temperature=0.2,
        max_tokens=512,
        top_p=0.9,
        sampling_top_k=40,
    ) -> AsyncIterator[dict]:
        ...
