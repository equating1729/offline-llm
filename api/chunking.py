"""Recursive text chunking.

Text is split on the largest natural boundary that keeps pieces under
``size`` characters (paragraph, then line, then sentence, then word, then raw
characters). Neighbouring pieces are merged back together up to ``size`` and
consecutive chunks share about ``overlap`` characters so a sentence cut at a
boundary still appears whole in one of the two chunks.

Chunks never cross a page boundary, which keeps the page number attached to
every chunk exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import rag_config

# Ordered from the strongest boundary to the weakest. "" means "raw characters".
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

# Fragments shorter than this are noise (page numbers, stray headings) unless
# they are all a page has.
MIN_CHUNK_CHARS = 20


@dataclass(frozen=True)
class Chunk:
    index: int  # 0-based position inside the whole document
    page: int | None  # 1-based page number when known
    text: str


def _atomize(text: str, size: int, separators: list[str]) -> list[str]:
    """Split ``text`` into pieces that are each at most ``size`` characters."""
    if len(text) <= size:
        return [text]

    for position, separator in enumerate(separators):
        if separator == "":
            return [text[i : i + size] for i in range(0, len(text), size)]
        if separator not in text:
            continue

        parts = text.split(separator)
        # Keep the separator attached so sentences keep their punctuation.
        pieces = [part + separator for part in parts[:-1]] + [parts[-1]]

        result: list[str] = []
        for piece in pieces:
            if not piece:
                continue
            if len(piece) <= size:
                result.append(piece)
            else:
                result.extend(_atomize(piece, size, separators[position + 1 :]))
        return result

    return [text]


def _overlap_tail(pieces: list[str], overlap: int) -> list[str]:
    """Return the trailing pieces whose combined length is at most ``overlap``."""
    tail: list[str] = []
    total = 0
    for piece in reversed(pieces):
        if total + len(piece) > overlap:
            break
        tail.insert(0, piece)
        total += len(piece)
    return tail


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Split one block of text into overlapping chunks of at most ``size`` chars."""
    size = size or rag_config.CHUNK_SIZE
    overlap = rag_config.CHUNK_OVERLAP if overlap is None else overlap
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    text = text.strip()
    if not text:
        return []

    pieces = _atomize(text, size, SEPARATORS)

    chunks: list[str] = []
    current: list[str] = []
    length = 0

    for piece in pieces:
        if current and length + len(piece) > size:
            chunks.append("".join(current).strip())
            current = _overlap_tail(current, overlap)
            length = sum(len(item) for item in current)
            # The overlap itself must leave room for the new piece.
            while current and length + len(piece) > size:
                length -= len(current.pop(0))
        current.append(piece)
        length += len(piece)

    if current:
        chunks.append("".join(current).strip())

    return [chunk for chunk in chunks if chunk]


def chunk_pages(
    pages: list[tuple[int | None, str]],
    size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """Chunk ``(page_number, text)`` pairs into numbered :class:`Chunk` objects."""
    chunks: list[Chunk] = []
    for page, text in pages:
        pieces = split_text(text, size, overlap)
        if len(pieces) > 1:
            pieces = [piece for piece in pieces if len(piece) >= MIN_CHUNK_CHARS] or pieces
        for piece in pieces:
            chunks.append(Chunk(index=len(chunks), page=page, text=piece))
    return chunks
