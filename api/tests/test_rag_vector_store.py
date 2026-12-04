"""Both vector backends must behave identically."""

from __future__ import annotations

import importlib.util
import unittest

import rag_support  # noqa: F401  (sets up env before app imports)

import rag_config  # noqa: E402
from models import init_db  # noqa: E402
from rag_helpers import fake_vector  # noqa: E402
from rag_support import isolate_storage  # noqa: E402
from vector_store import ChromaVectorStore, SqliteVectorStore  # noqa: E402


class _StoreContract:
    """Mixin: subclasses provide ``make_store``."""

    def make_store(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def setUp(self) -> None:
        init_db()
        isolate_storage(self)
        self.store = self.make_store()
        self.store.clear()
        self.store.add(
            "doc-a",
            ["a1", "a2"],
            [fake_vector("photosynthesis chlorophyll light"), fake_vector("cats and dogs")],
        )
        self.store.add("doc-b", ["b1"], [fake_vector("photosynthesis in algae")])

    def tearDown(self) -> None:
        self.store.clear()

    def test_search_ranks_by_similarity(self) -> None:
        hits = self.store.search(
            fake_vector("chlorophyll photosynthesis"), 3, ["doc-a", "doc-b"]
        )
        self.assertEqual(hits[0].chunk_id, "a1")
        self.assertEqual(len(hits), 3)
        self.assertGreater(hits[0].score, hits[-1].score)
        self.assertGreater(hits[0].score, 0.5)

    def test_search_can_be_restricted_to_documents(self) -> None:
        hits = self.store.search(fake_vector("photosynthesis"), 5, ["doc-b"])
        self.assertEqual([h.chunk_id for h in hits], ["b1"])
        self.assertEqual(hits[0].document_id, "doc-b")

    def test_k_limits_results(self) -> None:
        hits = self.store.search(fake_vector("photosynthesis"), 1, ["doc-a", "doc-b"])
        self.assertEqual(len(hits), 1)

    def test_no_documents_means_no_results(self) -> None:
        self.assertEqual(self.store.search(fake_vector("x"), 3, []), [])

    def test_delete_document(self) -> None:
        self.store.delete_document("doc-a")
        hits = self.store.search(fake_vector("photosynthesis"), 5, ["doc-a", "doc-b"])
        self.assertEqual({h.document_id for h in hits}, {"doc-b"})

    def test_clear(self) -> None:
        self.store.clear()
        self.assertEqual(
            self.store.search(fake_vector("photosynthesis"), 5, ["doc-a", "doc-b"]), []
        )


class SqliteStoreTests(_StoreContract, unittest.TestCase):
    def make_store(self):
        return SqliteVectorStore()

    def test_vectors_with_another_dimension_are_ignored(self) -> None:
        self.store.add("doc-c", ["c1"], [[1.0, 0.0, 0.0]])  # a different "model"
        hits = self.store.search(fake_vector("photosynthesis"), 10, ["doc-c"])
        self.assertEqual(hits, [])


@unittest.skipUnless(
    importlib.util.find_spec("chromadb"), "chromadb is optional (requirements-chroma.txt)"
)
class ChromaStoreTests(_StoreContract, unittest.TestCase):
    def make_store(self):
        return ChromaVectorStore()  # uses the temp VECTOR_DB_DIR from isolate_storage


if __name__ == "__main__":
    unittest.main()
