"""Database tables for the document knowledge base.

The tables hang off the application's existing ``Base``, so ``init_db()`` (run at
startup) creates them together with the conversation and model tables. They are
prefixed ``rag_`` so they cannot clash with anything added elsewhere later.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from models import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class RagDocument(Base):
    """An uploaded source document and its indexing state."""

    __tablename__ = "rag_documents"

    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False)  # original filename shown in the UI
    stored_name = Column(String, nullable=False)  # <id><ext> inside DOCUMENTS_DIR
    ext = Column(String, nullable=False)  # ".pdf", ".txt", ...
    size = Column(Integer, nullable=False, default=0)  # bytes
    sha256 = Column(String, nullable=False, unique=True, index=True)
    status = Column(String, nullable=False, default="PROCESSING")
    error = Column(Text, nullable=True)
    pages = Column(Integer, nullable=True)
    chunk_count = Column(Integer, nullable=False, default=0)
    embedding_model = Column(String, nullable=True)
    enabled = Column(Boolean, nullable=False, default=True)  # "use as context"
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    chunks = relationship(
        "RagChunk", back_populates="document", cascade="all, delete-orphan"
    )


class RagChunk(Base):
    """One retrievable passage of a document."""

    __tablename__ = "rag_chunks"

    id = Column(String, primary_key=True, default=_uuid)
    document_id = Column(
        String,
        ForeignKey("rag_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    idx = Column(Integer, nullable=False)  # 0-based position inside the document
    page = Column(Integer, nullable=True)  # 1-based, PDFs only
    text = Column(Text, nullable=False)

    document = relationship("RagDocument", back_populates="chunks")


class RagVector(Base):
    """Embedding of one chunk, used by the SQLite vector backend."""

    __tablename__ = "rag_vectors"

    chunk_id = Column(String, primary_key=True)
    document_id = Column(String, nullable=False, index=True)
    dim = Column(Integer, nullable=False)
    vector = Column(LargeBinary, nullable=False)  # float32, L2-normalised
