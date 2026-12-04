"""Tests for the backward-compatible model adapter integration."""

import asyncio
import unittest
from unittest.mock import patch

import httpx

import support  # noqa: F401  (configure isolated test environment first)

import llama_client


class FakeAdapter:
    async def chat(
        self,
        messages,
        temperature=0.2,
        max_tokens=512,
        top_p=0.9,
        sampling_top_k=40,
    ):
        return {
            "content": "adapter reply",
            "usage": None,
            "model": "fake-model",
        }

    async def stream_chat(
        self,
        messages,
        temperature=0.2,
        max_tokens=512,
        top_p=0.9,
        sampling_top_k=40,
    ):
        yield {"content": "adapter "}
        yield {"content": "stream"}
        yield {"done": True}


class ModelAdapterIntegrationTests(unittest.TestCase):
    def test_non_streaming_chat_uses_adapter(self):
        async def run():
            with patch.object(llama_client, "_default_adapter", FakeAdapter()):
                return await llama_client.chat(
                    messages=[{"role": "user", "content": "Hello"}],
                    temperature=0.7,
                    max_tokens=256,
                    top_p=0.8,
                )

        result = asyncio.run(run())

        self.assertEqual(result["content"], "adapter reply")
        self.assertEqual(result["model"], "fake-model")

    def test_streaming_chat_uses_adapter(self):
        async def run():
            chunks = []

            with patch.object(llama_client, "_default_adapter", FakeAdapter()):
                async for chunk in llama_client.stream_chat(
                    messages=[{"role": "user", "content": "Hello"}],
                    temperature=0.7,
                    max_tokens=256,
                    top_p=0.8,
                ):
                    chunks.append(chunk)

            return chunks

        chunks = asyncio.run(run())

        self.assertEqual(
            chunks,
            [
                {"content": "adapter "},
                {"content": "stream"},
                {"done": True},
            ],
        )


if __name__ == "__main__":
    unittest.main()


class AdapterCancellationTests(unittest.TestCase):
    def test_closing_stream_closes_http_response_and_client(self):
        from model_adapters.llama_cpp import LlamaCppAdapter

        class FakeResponse:
            closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                self.closed = True

            def raise_for_status(self):
                pass

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"hello"}}]}'
                yield "data: [DONE]"

        class FakeClient:
            closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                self.closed = True

            def stream(self, *args, **kwargs):
                return response

        response = FakeResponse()
        client = FakeClient()
        adapter = LlamaCppAdapter(
            base_url_provider=lambda: "http://localhost:8081",
            timeout=httpx.Timeout(5.0),
        )

        async def scenario():
            with patch(
                "model_adapters.llama_cpp.httpx.AsyncClient",
                return_value=client,
            ):
                generator = adapter.stream_chat(
                    messages=[{"role": "user", "content": "Hello"}]
                )
                first = await generator.__anext__()
                self.assertEqual(first, {"content": "hello"})
                await generator.aclose()

        asyncio.run(scenario())

        self.assertTrue(response.closed)
        self.assertTrue(client.closed)
