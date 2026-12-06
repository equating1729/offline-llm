import asyncio

from context_manager import (
    count_tokens,
    count_message_tokens,
    calculate_input_budget,
    prepare_context
)

from llama_client import set_runtime_base_url


async def main():

    set_runtime_base_url("http://127.0.0.1:8081")

    print("Text tokens:", await count_tokens("Hello World"))
    print("Empty text:", await count_tokens(""))
    print("Empty conversation:", await count_message_tokens([]))

    print("Input budget:", calculate_input_budget(4096, 512))

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Explain Java. " * 100},
        {"role": "assistant", "content": "Java is a language. " * 100},
        {"role": "user", "content": "What is Python?"}
    ]

    result = await prepare_context(
        messages,
        context_size=256,
        max_tokens=64,
        safety_margin=32
    )

    print("\n--- Context Management ---")

    for key, value in result.items():
        print(key, ":", value)

    assert result["final_tokens"] <= result["input_budget"]
    assert result["messages"][0] == messages[0]
    assert result["messages"][-1] == messages[-1]
    assert result["was_trimmed"]
    assert len(messages) == 4

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())