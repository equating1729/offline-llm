"""Test helpers shared by the RAG tests.

Importing this module first also imports ``support`` (temporary database, models
directory, disabled llama-server), exactly like the existing tests do.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import support  # noqa: F401  (must come before any application import)

import rag_config  # noqa: E402


def isolate_storage(testcase) -> Path:
    """Point documents and the vector DB at temp folders for one test."""
    root = Path(tempfile.mkdtemp(prefix="rag-test-", dir=support.TMP_DIR))
    for patcher in (
        patch.object(rag_config, "DOCUMENTS_DIR", root / "documents"),
        patch.object(rag_config, "VECTOR_DB_DIR", root / "vectordb"),
    ):
        patcher.start()
        testcase.addCleanup(patcher.stop)
    return root
