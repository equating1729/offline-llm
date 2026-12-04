from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator

import httpx

from conversations import save_assistant_message
from llama_client import stream_chat

logger = logging.getLogger("offline_llm.chat_service")


async def stream_and_persist(
    *,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    top_p: float,
    conversation_id: str,
    replace_message_id: str | None = None,
) -> AsyncGenerator[str, None]:

    chunks = []

    try:
        async for chunk in stream_chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        ):

            if chunk.get("error"):
                raise RuntimeError(chunk["error"])

            if chunk.get("done"):

                text = "".join(chunks)

                if not text.strip():
                    raise RuntimeError("Model returned an empty response")

                saved = save_assistant_message(
                    conversation_id,
                    text,
                    replace_message_id=replace_message_id,
                )

                if saved is None:
                    raise RuntimeError("Could not save assistant response")

                yield "data: [DONE]\n\n"
                return

            content = chunk.get("content")

            if content is not None:
                chunks.append(content)

                yield f"data: {json.dumps({'content': content})}\n\n"

        raise RuntimeError("Stream ended unexpectedly")

    except asyncio.CancelledError:
        logger.info(
            "Generation cancelled: %s",
            conversation_id
        )
        raise

    except httpx.TimeoutException:
        logger.exception("Model request timed out")

        yield f"data: {json.dumps({'error': 'Model request timed out'})}\n\n"

    except httpx.HTTPError:
        logger.exception("Model connection failed")

        yield f"data: {json.dumps({'error': 'Unable to connect to model server'})}\n\n"

    except Exception:
        logger.exception("Generation or persistence failed")

        yield f"data: {json.dumps({'error': 'Unable to complete response'})}\n\n"