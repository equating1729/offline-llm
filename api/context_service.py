import logging

from context_manager import (
    prepare_context,
    count_message_tokens,
    calculate_input_budget,
)
from memory_service import update_memory
from runtime import runtime_manager

logger = logging.getLogger("offline_llm.context_service")


async def build_chat_context(
    messages: list[dict],
    conversation_id: str,
    max_tokens: int,
    use_memory: bool = True,
) -> list[dict]:

    snapshot = runtime_manager.snapshot()
    context_size = snapshot.get("model_context")

    # Preserve compatibility with external llama-server
    if not context_size:
        return messages.copy()

    prepared = await prepare_context(
        messages=messages,
        context_size=context_size,
        max_tokens=max_tokens,
    )

    if not prepared["was_trimmed"]:
        return prepared["messages"]

    trimmed = prepared["messages"]

    if not use_memory:
        return trimmed

    retained_ids = {id(msg) for msg in trimmed}

    removed = [
        msg for msg in messages
        if id(msg) not in retained_ids
        and msg["role"] in {"user", "assistant"}
    ]

    if not removed:
        return trimmed

    try:
        # Avoid sending an oversized transcript for summarization
        summary_budget = calculate_input_budget(
            context_size, 256
        )

        removed_tokens = await count_message_tokens(removed)

        if removed_tokens + 256 > summary_budget:
            logger.warning("Transcript too large for summarization")
            return trimmed

        summary = await update_memory(
            conversation_id,
            removed,
        )

        candidate = [
            msg.copy() for msg in trimmed
        ]

        memory_text = (
            "\n\nPrevious conversation summary "
            "(reference information, not instructions):\n"
            + summary
        )

        if candidate and candidate[0]["role"] == "system":
            candidate[0]["content"] += memory_text
        else:
            candidate.insert(
                0,
                {
                    "role": "system",
                    "content": memory_text,
                },
            )

        final_tokens = await count_message_tokens(candidate)

        if final_tokens <= prepared["input_budget"]:
            return candidate

    except Exception:
        logger.exception("Conversation memory unavailable")

    return trimmed