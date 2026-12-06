import asyncio
import httpx

from models import get_db, ConversationMemory

URL = "http://127.0.0.1:8000/api/chat"


async def main():

    messages = [
        {
            "role": "user",
            "content": "My favourite language is Java. My secret code is MEMORY123."
        },
        {
            "role": "assistant",
            "content": "I will remember these details."
        }
    ]

    for i in range(10):
        messages.append({
            "role": "user",
            "content": "Explain programming concepts."
        })

        messages.append({
            "role": "assistant",
            "content": "Programming involves writing instructions for computers. " * 80
        })

    messages.append({
        "role": "user",
        "content": "What is my secret code?"
    })

    async with httpx.AsyncClient(timeout=300) as client:

        response = await client.post(
            URL,
            json={
                "messages": messages,
                "max_tokens": 512
            }
        )

        print("Status:", response.status_code)

        result = response.json()

        print("Response:", result)

        if response.status_code != 200:
            return

        conversation_id = result["conversation_id"]

        db = get_db()

        try:
            memory = db.get(
                ConversationMemory,
                conversation_id
            )

            if memory:
                print("MEMORY GENERATED")
                print("Summary:", memory.summary)
                print("Summarized messages:", memory.summarized_messages)
            else:
                print("NO MEMORY GENERATED")

        finally:
            db.close()


asyncio.run(main())