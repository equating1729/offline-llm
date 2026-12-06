import asyncio
import httpx

URL = "http://127.0.0.1:8000/api/chat"


async def send_request(client, name, question):

    response = await client.post(
        URL,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ],
            "max_tokens": 256
        }
    )

    print(name, "Status:", response.status_code)

    if response.status_code != 200:
        print(response.json())

    return response.status_code


async def main():

    async with httpx.AsyncClient(timeout=300) as client:

        results = await asyncio.gather(
            send_request(
                client, "Request 1",
                "Explain Java in detail."
            ),
            send_request(
                client, "Request 2",
                "Explain Python in detail."
            )
        )

        assert sorted(results) == [200, 409]

        print("CONCURRENCY TEST PASSED")

        status = await send_request(
            client, "Request 3",
            "What is SQL?"
        )

        assert status == 200

        print("LOCK RELEASE TEST PASSED")
        print("ALL TESTS PASSED")


asyncio.run(main())