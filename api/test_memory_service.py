import asyncio

from models import init_db, get_db, Conversation
from conversations import create_conversation
from llama_client import set_runtime_base_url
from memory_service import update_memory, get_memory


async def main():

    set_runtime_base_url("http://127.0.0.1:8081")

    init_db()

    db = get_db()

    try:
        conversation = create_conversation(
            db,
            title="Memory Test"
        )

        conversation_id = conversation.id

    finally:
        db.close()

    try:
        messages = [
            {
                "role": "user",
                "content": "My name is Jahnavi."
            },
            {
                "role": "assistant",
                "content": "Nice to meet you."
            },
            {
                "role": "user",
                "content": "My favourite language is Java."
            },
            {
                "role": "assistant",
                "content": "Java is useful for backend development."
            }
        ]

        summary = await update_memory(
            conversation_id,
            messages
        )

        print("Generated summary:", summary)

        memory = get_memory(conversation_id)

        print("Stored memory:", memory)

        cached_summary = await update_memory(
            conversation_id,
            messages
        )

        assert memory is not None
        assert memory["summary"] == summary
        assert cached_summary == summary
        assert memory["summarized_messages"] == 4

        print("ALL MEMORY TESTS PASSED")

    finally:
        db = get_db()

        try:
            from models import ConversationMemory

            memory = db.get(
                ConversationMemory,
                conversation_id
            )

            if memory:
                db.delete(memory)

            conversation = db.get(
                Conversation,
                conversation_id
            )

            if conversation:
                db.delete(conversation)

            db.commit()

        finally:
            db.close()


if __name__ == "__main__":
    asyncio.run(main())