import httpx
from llama_client import get_base_url, TIMEOUT


# 1. Individual text token counting
async def count_tokens(text: str) -> int:
    if not text:
        return 0

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        response = await client.post(
            f"{get_base_url()}/tokenize",
            json={"content": text}
        )
        response.raise_for_status()
        return len(response.json()["tokens"])


# 2. Complete conversation token counting
async def count_message_tokens(messages: list[dict]) -> int:
    if not messages:
        return 0

    base_url = get_base_url()

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        response = await client.post(
            f"{base_url}/apply-template",
            json={"messages": messages}
        )
        response.raise_for_status()

        prompt = response.json()["prompt"]

        response = await client.post(
            f"{base_url}/tokenize",
            json={
                "content": prompt,
                "add_special": True,
                "parse_special": True
            }
        )
        response.raise_for_status()

        return len(response.json()["tokens"])


# 3. Calculate available input budget
def calculate_input_budget(
    context_size: int,
    max_tokens: int,
    safety_margin: int = 128
) -> int:

    if context_size <= 0:
        raise ValueError("Invalid context size")

    if max_tokens <= 0:
        raise ValueError("Invalid max tokens")

    if safety_margin < 0:
        raise ValueError("Invalid safety margin")

    budget = context_size - max_tokens - safety_margin

    if budget <= 0:
        raise ValueError("Insufficient context budget")

    return budget


# 4. Remove oldest conversation turns
async def trim_messages(
    messages: list[dict],
    input_budget: int
) -> list[dict]:

    if input_budget <= 0:
        raise ValueError("Invalid input budget")

    trimmed = messages.copy()

    while await count_message_tokens(trimmed) > input_budget:

        user_indices = [
            i for i, msg in enumerate(trimmed)
            if msg["role"] == "user"
        ]

        if len(user_indices) <= 1:
            raise ValueError(
                "Latest conversation exceeds input budget"
            )

        start = user_indices[0]
        end = user_indices[1]

        trimmed[start:end] = [
            msg for msg in trimmed[start:end]
            if msg["role"] == "system"
        ]

    return trimmed


# 5. Prepare final messages for LLM
async def prepare_context(
    messages: list[dict],
    context_size: int,
    max_tokens: int,
    safety_margin: int = 128
) -> dict:

    budget = calculate_input_budget(
        context_size,
        max_tokens,
        safety_margin
    )

    original_tokens = await count_message_tokens(messages)

    if original_tokens > budget:
        prepared = await trim_messages(messages, budget)
        final_tokens = await count_message_tokens(prepared)
    else:
        prepared = messages.copy()
        final_tokens = original_tokens

    return {
        "messages": prepared,
        "input_budget": budget,
        "original_tokens": original_tokens,
        "final_tokens": final_tokens,
        "removed_messages": len(messages) - len(prepared),
        "was_trimmed": len(messages) != len(prepared)
    }