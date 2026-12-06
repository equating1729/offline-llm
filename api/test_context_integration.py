import asyncio

from models import init_db, get_db, Conversation, ConversationMemory
from conversations import create_conversation
from llama_client import set_runtime_base_url
from context_service import build_chat_context
from context_manager import count_message_tokens
from memory_service import get_memory
from runtime import runtime_manager
from unittest.mock import patch


async def main():

    set_runtime_base_url("http://127.0.0.1:8081")
    init_db()

    db = get_db()

    try:
        conversation = create_conversation(
            db, title="Context Integration Test"
        )
        conversation_id = conversation.id
    finally:
        db.close()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": "My favourite language is Java. " * 80
        },
        {
            "role": "assistant",
            "content": "I will remember that you like Java. " * 80
        },
        {
            "role": "user",
            "content": "What is my favourite language?"
        }
    ]

    try:
        original_tokens = await count_message_tokens(messages)

        with patch.object(
            runtime_manager,
            "snapshot",
            return_value={"model_context": 2048}
        ):
            prepared = await build_chat_context(
                messages=messages,
                conversation_id=conversation_id,
                max_tokens=1024
            )

        final_tokens = await count_message_tokens(prepared)
        memory = get_memory(conversation_id)

        print("Original tokens:", original_tokens)
        print("Final tokens:", final_tokens)
        print("Original messages:", len(messages))
        print("Prepared messages:", len(prepared))
        print("Stored memory:", memory)

        assert original_tokens > 896
        assert final_tokens <= 896
        assert prepared[-1] == messages[-1]
        assert len(messages) == 4

        print("CONTEXT INTEGRATION PASSED")

        if memory:
            print("MEMORY PERSISTENCE PASSED")
        else:
            print("MEMORY NOT GENERATED")

    finally:
        db = get_db()

        try:
            memory = db.get(ConversationMemory, conversation_id)

            if memory:
                db.delete(memory)
                db.flush()

            conversation = db.get(Conversation, conversation_id)

            if conversation:
                db.delete(conversation)

            db.commit()

        finally:
            db.close()


if __name__ == "__main__":
    asyncio.run(main())