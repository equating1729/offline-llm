import asyncio

from fastapi import HTTPException


generation_lock = asyncio.Lock()


async def acquire_generation():

    if generation_lock.locked():
        raise HTTPException(
            status_code=409,
            detail="Model is busy. Please try again shortly."
        )

    await generation_lock.acquire()


def release_generation():

    if generation_lock.locked():
        generation_lock.release()


def is_generation_busy() -> bool:

    return generation_lock.locked()