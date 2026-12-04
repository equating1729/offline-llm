"""Retrieval-augmented generation: find relevant chunks, build the prompt.

``retrieve`` embeds the question, searches the vector store restricted to
documents that are enabled, indexed, and embedded with the current model, and
returns ranked :class:`Source` objects. ``inject_context`` turns them into a
system message placed in front of the conversation.
"""

from __future__ import annotations

from dataclasses import dataclass

import embeddings
import rag_config
from models import get_db
from rag_models import RagChunk, RagDocument
from vector_store import get_store


@dataclass(frozen=True)
class Source:
    n: int  # 1-based citation number shown to the model as [n]
    document_id: str
    document_name: str
    page: int | None
    chunk_index: int
    score: float
    text: str


def query_from_messages(messages: list[dict]) -> str:
    """Build the search query from the conversation.

    Uses the latest user message. A very short follow-up ("and why?") carries
    no topic by itself, so it is joined with the previous user message.
    """
    user_texts = [
        str(m.get("content") or "").strip()
        for m in messages
        if m.get("role") == "user" and str(m.get("content") or "").strip()
    ]
    if not user_texts:
        return ""
    query = user_texts[-1]
    if len(query.split()) < 4 and len(user_texts) > 1:
        query = f"{user_texts[-2]}\n{query}"
    return query


async def retrieve(
    query: str, top_k: int | None = None, min_score: float | None = None
) -> list[Source]:
    """Return the most relevant chunks for ``query`` (possibly none)."""
    top_k = top_k or rag_config.RAG_TOP_K
    min_score = rag_config.RAG_MIN_SCORE if min_score is None else min_score

    if not query.strip():
        return []

    current_model = embeddings.model_name()
    db = get_db()
    try:
        documents = {
            doc.id: doc
            for doc in db.query(RagDocument)
            .filter(RagDocument.enabled.is_(True), RagDocument.status == "INDEXED")
            .all()
            if doc.embedding_model == current_model
        }
    finally:
        db.close()

    if not documents:
        return []

    vectors = await embeddings.embed([query], is_query=True)
    hits = get_store().search(vectors[0], top_k, list(documents))
    hits = [hit for hit in hits if hit.score >= min_score]
    if not hits:
        return []

    db = get_db()
    try:
        rows = (
            db.query(RagChunk)
            .filter(RagChunk.id.in_([hit.chunk_id for hit in hits]))
            .all()
        )
        chunks = {row.id: row for row in rows}
    finally:
        db.close()

    sources: list[Source] = []
    for hit in hits:
        chunk = chunks.get(hit.chunk_id)
        if chunk is None:  # vector without a chunk row: index drifted, skip it
            continue
        sources.append(
            Source(
                n=len(sources) + 1,
                document_id=hit.document_id,
                document_name=documents[hit.document_id].name,
                page=chunk.page,
                chunk_index=chunk.idx,
                score=round(hit.score, 4),
                text=chunk.text,
            )
        )
    return sources


_INSTRUCTIONS = (
    "Use the numbered excerpts from the user's local documents below to answer. "
    "Cite the excerpts you rely on like [1]. If the excerpts do not contain the "
    "answer, say you could not find it in the documents instead of guessing."
)


def build_context_message(sources: list[Source], max_chars: int | None = None) -> dict:
    """Render ``sources`` as a system message, capped at ``max_chars``."""
    budget = max_chars or rag_config.RAG_MAX_CONTEXT_CHARS
    blocks: list[str] = []
    used = 0

    for source in sources:
        location = source.document_name
        if source.page:
            location += f", page {source.page}"
        block = f"[{source.n}] {location}\n{source.text}"

        remaining = budget - used
        if remaining <= 0:
            break
        if len(block) > remaining:
            if blocks:  # keep whole excerpts; only the first may be trimmed
                break
            block = block[:remaining].rstrip() + "…"
        blocks.append(block)
        used += len(block)

    return {"role": "system", "content": _INSTRUCTIONS + "\n\n" + "\n\n".join(blocks)}


def inject_context(messages: list[dict], sources: list[Source]) -> list[dict]:
    """Return ``messages`` with the retrieved context in the system slot."""
    if not sources:
        return messages

    context = build_context_message(sources)
    if messages and messages[0].get("role") == "system":
        merged = dict(messages[0])
        merged["content"] = f"{messages[0].get('content', '')}\n\n{context['content']}"
        return [merged, *messages[1:]]
    return [context, *messages]


def sources_payload(sources: list[Source], snippet_chars: int = 240) -> list[dict]:
    """JSON-safe source list returned to the UI (snippets, not whole chunks)."""
    return [
        {
            "n": s.n,
            "document_id": s.document_id,
            "document_name": s.document_name,
            "page": s.page,
            "chunk_index": s.chunk_index,
            "score": s.score,
            "snippet": s.text[:snippet_chars] + ("…" if len(s.text) > snippet_chars else ""),
        }
        for s in sources
    ]
