import asyncio

from unittest.mock import patch
from models import get_db, init_db, Conversation, ConversationMemory
from conversations import create_conversation
from context_service import build_chat_context
from context_manager import count_message_tokens
from memory_service import get_memory
from llama_client import set_runtime_base_url


async def main():

    set_runtime_base_url("http://127.0.0.1:8081")

    init_db()
    db = get_db()

    conversation = create_conversation(
        db, title="Long Memory Test"
    )

    cid = conversation.id
    db.close()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": "My favourite language is Java. " * 60
        },
        {
            "role": "assistant",
            "content": "I understand that you like Java. " * 60
        },
        {
            "role": "user",
            "content": "What is my favourite language?"
        }
    ]

    try:

        before = await count_message_tokens(messages)

        with patch(
            "context_service.runtime_manager.snapshot",
            return_value={"model_context": 2048}
        ):

            prepared = await build_chat_context(
                messages=messages,
                conversation_id=cid,
                max_tokens=1400
            )

        after = await count_message_tokens(prepared)

        print("Original tokens:", before)
        print("Final tokens:", after)
        print("Input budget:", 520)

        memory = get_memory(cid)

        print("Stored memory:", memory)

        assert before > 520
        assert after <= 520
        assert prepared[-1] == messages[-1]
        assert memory is not None
        assert memory["summary"]
        assert memory["summary"] in prepared[0]["content"]

        print("ALL LONG MEMORY TESTS PASSED")

    finally:

        db = get_db()

        db.query(ConversationMemory).filter_by(
            conversation_id=cid
        ).delete()

        db.query(Conversation).filter_by(
            id=cid
        ).delete()

        db.commit()
        db.close()


asyncio.run(main())