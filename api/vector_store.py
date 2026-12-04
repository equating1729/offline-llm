"""Vector storage and semantic search.

Two interchangeable backends sit behind the same four methods:

* ``SqliteVectorStore`` (default) keeps float32 vectors in the app database and
  scores them with one numpy matrix product. No extra service and plenty fast
  for thousands of chunks.
* ``ChromaVectorStore`` keeps vectors in an on-disk Chroma collection. Select it
  with ``VECTOR_BACKEND=chroma``.

Both expect vectors that are already L2-normalised, so the dot product is the
cosine similarity. Scores are always "higher is better", in ``[-1, 1]``.

Chroma is always given our own vectors. If you ever call its ``add`` without
embeddings it silently downloads a default model from the internet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np

import rag_config
from models import SessionLocal
from rag_models import RagVector

logger = logging.getLogger("offline_llm.vector_store")


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    document_id: str
    score: float


class VectorStore(Protocol):
    def add(
        self, document_id: str, chunk_ids: list[str], vectors: list[list[float]]
    ) -> None: ...

    def search(
        self, vector: list[float], k: int, document_ids: list[str]
    ) -> list[Hit]: ...

    def delete_document(self, document_id: str) -> None: ...

    def clear(self) -> None: ...


def _unit(vector: list[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 0 else array


class SqliteVectorStore:
    def add(
        self, document_id: str, chunk_ids: list[str], vectors: list[list[float]]
    ) -> None:
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must have the same length")

        rows = [
            RagVector(
                chunk_id=chunk_id,
                document_id=document_id,
                dim=len(vector),
                vector=_unit(vector).tobytes(),
            )
            for chunk_id, vector in zip(chunk_ids, vectors)
        ]
        db = SessionLocal()
        try:
            db.add_all(rows)
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def search(
        self, vector: list[float], k: int, document_ids: list[str]
    ) -> list[Hit]:
        if not document_ids or k <= 0:
            return []

        query = _unit(vector)
        db = SessionLocal()
        try:
            rows = (
                db.query(RagVector.chunk_id, RagVector.document_id, RagVector.vector)
                .filter(
                    RagVector.document_id.in_(document_ids),
                    RagVector.dim == len(query),  # skip vectors from another model
                )
                .all()
            )
        finally:
            db.close()

        if not rows:
            return []

        matrix = np.vstack([np.frombuffer(row.vector, dtype=np.float32) for row in rows])
        scores = matrix @ query
        top = np.argsort(scores)[::-1][:k]
        return [
            Hit(rows[i].chunk_id, rows[i].document_id, float(scores[i])) for i in top
        ]

    def delete_document(self, document_id: str) -> None:
        db = SessionLocal()
        try:
            db.query(RagVector).filter(RagVector.document_id == document_id).delete(
                synchronize_session=False
            )
            db.commit()
        finally:
            db.close()

    def clear(self) -> None:
        db = SessionLocal()
        try:
            db.query(RagVector).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()


class ChromaVectorStore:
    COLLECTION = "documents"

    def __init__(self) -> None:
        import chromadb

        rag_config.ensure_private_dir(rag_config.VECTOR_DB_DIR)
        self._client = chromadb.PersistentClient(path=str(rag_config.VECTOR_DB_DIR))
        self._collection = self._client.get_or_create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def add(
        self, document_id: str, chunk_ids: list[str], vectors: list[list[float]]
    ) -> None:
        if not chunk_ids:
            return
        self._collection.add(
            ids=chunk_ids,
            embeddings=[_unit(v).tolist() for v in vectors],
            metadatas=[{"document_id": document_id} for _ in chunk_ids],
        )

    def search(
        self, vector: list[float], k: int, document_ids: list[str]
    ) -> list[Hit]:
        if not document_ids or k <= 0:
            return []
        try:
            result = self._collection.query(
                query_embeddings=[_unit(vector).tolist()],
                n_results=k,
                where={"document_id": {"$in": document_ids}},
            )
        except Exception as exc:  # noqa: BLE001 - e.g. dimension mismatch, empty index
            logger.warning("Chroma query failed: %s", exc)
            return []

        ids = result["ids"][0]
        distances = result["distances"][0]
        metadatas = result["metadatas"][0]
        # Cosine distance = 1 - cosine similarity.
        return [
            Hit(chunk_id, meta["document_id"], 1.0 - float(distance))
            for chunk_id, distance, meta in zip(ids, distances, metadatas)
        ]

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def clear(self) -> None:
        self._client.delete_collection(self.COLLECTION)
        self._collection = self._client.get_or_create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )


_store: VectorStore | None = None


def get_store() -> VectorStore:
    """Return the process-wide vector store for ``rag_config.VECTOR_BACKEND``."""
    global _store
    if _store is None:
        _store = ChromaVectorStore() if rag_config.VECTOR_BACKEND == "chroma" else SqliteVectorStore()
    return _store


def reset_store() -> None:
    """Forget the cached store (tests switch backends between cases)."""
    global _store
    _store = None
