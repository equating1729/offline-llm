"""Knowledge-base and retrieval-augmented chat API.

Everything for the document feature lives under ``/api/documents`` and
``/api/rag``. The RAG chat endpoints retrieve context and then delegate to the
existing chat handlers in ``routes.chat``, so conversation persistence, model
checks and streaming behave exactly as they do for plain chat.
"""

from __future__ import annotations

import json
import logging

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Path,
    UploadFile,
)
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

import documents as service
import embeddings
import rag
import rag_config
from prompt_templates import build_prompt_messages
from embedding_server import EmbeddingServerError, embedding_server
from models import get_db
from rag_models import RagDocument
from routes.chat import ChatRequest, create_chat, create_chat_stream

logger = logging.getLogger("offline_llm.rag_api")


def _prepare() -> None:
    service.prepare()


router = APIRouter(prefix="/api", tags=["documents"], dependencies=[Depends(_prepare)])


# ------------------------------------------------------------------- schemas


class DocumentUpdateRequest(BaseModel):
    enabled: bool


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=rag_config.RAG_TOP_K, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=-1, le=1)


class RagChatRequest(ChatRequest):
    """A normal chat request plus how many excerpts to retrieve."""

    top_k: int = Field(default=rag_config.RAG_TOP_K, ge=1, le=20)


def _http_error(exc: service.DocumentError) -> HTTPException:
    if isinstance(exc, service.DocumentNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, service.DuplicateDocument):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, service.DocumentTooLarge):
        return HTTPException(status_code=413, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------------- documents


@router.get("/documents")
async def list_documents():
    db = get_db()
    try:
        rows = db.query(RagDocument).order_by(RagDocument.created_at.desc()).all()
        return [service.serialize_document(row) for row in rows]
    finally:
        db.close()


@router.post("/documents", status_code=202)
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Store the file and index it in the background (poll ``GET /api/documents``)."""
    data = await file.read(rag_config.MAX_UPLOAD_BYTES + 1)

    db = get_db()
    try:
        try:
            document = service.create_document(db, file.filename, data)
        except service.DocumentError as exc:
            raise _http_error(exc) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Failed to save document")
            raise HTTPException(status_code=500, detail="Could not save the document.") from exc
        payload = service.serialize_document(document)
        document_id = document.id
    finally:
        db.close()

    background_tasks.add_task(service.ingest_document, document_id)
    return payload


@router.delete("/documents")
async def clear_all_documents():
    """Remove every document, chunk and vector."""
    db = get_db()
    try:
        return {"success": True, "deleted": service.clear_documents(db)}
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not clear documents.") from exc
    finally:
        db.close()


@router.post("/documents/search")
async def search_documents(request: SearchRequest):
    """Run retrieval alone. Use it to check search quality without chatting."""
    try:
        sources = await rag.retrieve(request.query, request.top_k, request.min_score)
    except embeddings.EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "query": request.query,
        "results": [
            {
                "n": s.n,
                "document_id": s.document_id,
                "document_name": s.document_name,
                "page": s.page,
                "chunk_index": s.chunk_index,
                "score": s.score,
                "text": s.text,
            }
            for s in sources
        ],
    }


@router.get("/documents/{document_id}")
async def get_document(document_id: str = Path(..., min_length=1), chunks: int = 10):
    db = get_db()
    try:
        try:
            document = service.get_document(db, document_id)
            payload = service.serialize_document(document)
            payload["chunk_preview"] = service.list_chunks(
                db, document_id, limit=max(0, min(chunks, 100))
            )
            return payload
        except service.DocumentError as exc:
            raise _http_error(exc) from exc
    finally:
        db.close()


@router.patch("/documents/{document_id}")
async def update_document(
    request: DocumentUpdateRequest, document_id: str = Path(..., min_length=1)
):
    """Toggle whether a document is used as chat context."""
    db = get_db()
    try:
        try:
            return service.serialize_document(
                service.set_enabled(db, document_id, request.enabled)
            )
        except service.DocumentError as exc:
            raise _http_error(exc) from exc
    finally:
        db.close()


@router.post("/documents/{document_id}/reindex", status_code=202)
async def reindex_document(
    background_tasks: BackgroundTasks, document_id: str = Path(..., min_length=1)
):
    db = get_db()
    try:
        try:
            document = service.start_reindex(db, document_id)
        except service.DocumentError as exc:
            raise _http_error(exc) from exc
        payload = service.serialize_document(document)
    finally:
        db.close()

    background_tasks.add_task(service.ingest_document, document_id)
    return payload


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str = Path(..., min_length=1)):
    db = get_db()
    try:
        try:
            service.delete_document(db, document_id)
        except service.DocumentError as exc:
            raise _http_error(exc) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            raise HTTPException(status_code=500, detail="Could not delete the document.") from exc
        return {"success": True, "deleted_id": document_id}
    finally:
        db.close()


# ----------------------------------------------------------- embedding model


@router.get("/rag/embedding")
async def embedding_status():
    """Embedding model configuration, settings and runtime state."""
    return embedding_server.snapshot()


@router.post("/rag/embedding/load")
async def load_embedding_model():
    """Start the embedding server now instead of on first use."""
    try:
        return await embedding_server.load()
    except EmbeddingServerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/rag/embedding/unload")
async def unload_embedding_model():
    """Stop the embedding server and free its memory."""
    return await embedding_server.unload()


# ------------------------------------------------------------------ RAG chat


async def _augment(request: RagChatRequest) -> tuple[ChatRequest, list[dict]]:
    """Retrieve context and return the request to hand to the plain chat route.

    The retrieved excerpts go into a system message. ``prepare_turn`` saves only
    the final *user* message, so the database keeps the user's own words and
    never the stuffed prompt.
    """
    try:
        sources = await rag.retrieve(
            rag.query_from_messages(request.messages), request.top_k
        )
    except embeddings.EmbeddingError as exc:
        raise HTTPException(
            status_code=503, detail=f"Document search is unavailable: {exc}"
        ) from exc

    if sources:
        messages = rag.inject_context(request.messages, sources)
        messages = build_prompt_messages(messages)
    else:
        messages = request.messages

    return request.model_copy(update={"messages": messages}), rag.sources_payload(sources)


@router.post("/rag/chat")
async def rag_chat(request: RagChatRequest):
    """Chat that answers from the knowledge base. Adds ``sources`` to the reply."""
    inner, sources = await _augment(request)
    result = await create_chat(inner)
    result["sources"] = sources
    return result


@router.post("/rag/chat/stream")
async def rag_chat_stream(request: RagChatRequest):
    """Streaming variant. The first SSE event is ``{"sources": [...]}``."""
    inner, sources = await _augment(request)
    response = await create_chat_stream(inner)

    if sources:
        original = response.body_iterator

        async def with_sources():
            yield f"data: {json.dumps({'sources': sources})}\n\n"
            async for chunk in original:
                yield chunk

        response.body_iterator = with_sources()
    return response
