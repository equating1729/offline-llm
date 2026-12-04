"""llama.cpp implementation of the model adapter interface."""

import json
from collections.abc import AsyncIterator, Callable

import httpx


class LlamaCppAdapter:
    """Adapter for llama.cpp's OpenAI-compatible chat API."""

    def __init__(
        self,
        base_url_provider: Callable[[], str],
        timeout: httpx.Timeout,
    ):
        self._base_url_provider = base_url_provider
        self._timeout = timeout

    @staticmethod
    def _message_text(message: dict) -> str:
        content = message.get("content")
        if content:
            return content

        reasoning = message.get("reasoning_content")
        if reasoning:
            return reasoning

        return ""

    async def chat(
        self,
        messages,
        temperature=0.2,
        max_tokens=512,
        top_p=0.9,
        sampling_top_k=40,
    ) -> dict:
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "top_k": sampling_top_k,
            "stream": False,
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url_provider()}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            result = response.json()

        choices = result.get("choices", [])
        if not choices:
            raise RuntimeError("llama.cpp returned no chat choices")

        return {
            "content": self._message_text(
                choices[0].get("message", {})
            ),
            "usage": result.get("usage"),
            "model": result.get("model"),
        }

    async def stream_chat(
        self,
        messages,
        temperature=0.2,
        max_tokens=512,
        top_p=0.9,
        sampling_top_k=40,
    ) -> AsyncIterator[dict]:
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "top_k": sampling_top_k,
            "stream": True,
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                f"{self._base_url_provider()}/v1/chat/completions",
                json=payload,
            ) as response:
                response.raise_for_status()

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue

                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                    else:
                        data_str = line

                    if data_str == "[DONE]":
                        yield {"done": True}
                        break

                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        yield {"error": f"malformed_chunk: {exc}"}
                        continue

                    try:
                        delta = data["choices"][0].get("delta", {})
                    except (KeyError, IndexError, TypeError) as exc:
                        yield {"error": f"malformed_chunk: {exc}"}
                        continue

                    content = delta.get("content")
                    if content is None:
                        content = delta.get("reasoning_content")

                    if content is not None:
                        yield {"content": content}
