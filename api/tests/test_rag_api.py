"""Upload -> index -> search -> RAG chat, with a fake embedder (no model needed).

Starlette's TestClient runs background tasks before ``post`` returns, so a
document is already INDEXED (or ERROR) once the upload call finishes.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

import rag_support  # noqa: F401  (sets up env before app imports)

from fastapi.testclient import TestClient  # noqa: E402

import documents as service  # noqa: E402
import embeddings  # noqa: E402
import rag  # noqa: E402
import rag_config  # noqa: E402
from app import app  # noqa: E402
from models import Message, get_db, init_db  # noqa: E402
from rag_helpers import fake_embed, fake_vector, make_docx, make_pdf  # noqa: E402
from rag_models import RagChunk, RagDocument  # noqa: E402
from rag_support import isolate_storage  # noqa: E402
from vector_store import get_store  # noqa: E402

PLANTS = (
    "Photosynthesis is the process plants use to turn light into chemical energy. "
    "Chlorophyll in the chloroplasts absorbs sunlight and drives the reaction. "
) * 3
CARS = (
    "An internal combustion engine burns fuel inside cylinders to move pistons. "
    "The crankshaft converts piston motion into rotation that drives the wheels. "
) * 3


def _upload(client, name: str, data: bytes):
    return client.post("/api/documents", files={"file": (name, data)})


def _vector_count(document_id: str) -> int:
    return len(get_store().search(fake_vector("probe"), 10_000, [document_id]))


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        init_db()
        cls.client = TestClient(app)

    def setUp(self) -> None:
        isolate_storage(self)
        for patcher in (
            patch.object(embeddings, "embed", fake_embed),
            patch.object(rag_config, "RAG_MIN_SCORE", 0.1),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.assertEqual(self.client.delete("/api/documents").status_code, 200)


class DocumentsApiTests(_Base):
    def test_upload_indexes_a_text_file(self) -> None:
        response = _upload(self.client, "plants.txt", PLANTS.encode())
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()["status"], "PROCESSING")

        doc = self.client.get("/api/documents").json()[0]
        self.assertEqual(doc["name"], "plants.txt")
        self.assertEqual(doc["type"], "TXT")
        self.assertEqual(doc["status"], "INDEXED", doc)
        self.assertGreaterEqual(doc["chunks"], 1)
        self.assertTrue(doc["enabled"])
        self.assertFalse(doc["stale"])

    def test_upload_pdf_keeps_page_numbers(self) -> None:
        pdf = make_pdf(["Page one is about photosynthesis", "Page two is about engines"])
        self.assertEqual(_upload(self.client, "book.pdf", pdf).status_code, 202)
        doc = self.client.get("/api/documents").json()[0]
        self.assertEqual(doc["status"], "INDEXED", doc)
        self.assertEqual(doc["pages"], 2)

        results = self.client.post(
            "/api/documents/search", json={"query": "engines", "top_k": 1}
        ).json()["results"]
        self.assertEqual(results[0]["page"], 2)

    def test_upload_docx(self) -> None:
        data = make_docx(["Chlorophyll absorbs light.", "Plants make sugar from light."])
        self.assertEqual(_upload(self.client, "notes.docx", data).status_code, 202)
        self.assertEqual(self.client.get("/api/documents").json()[0]["status"], "INDEXED")

    def test_duplicate_upload_is_409(self) -> None:
        self.assertEqual(_upload(self.client, "a.txt", PLANTS.encode()).status_code, 202)
        self.assertEqual(_upload(self.client, "copy.txt", PLANTS.encode()).status_code, 409)
        self.assertEqual(len(self.client.get("/api/documents").json()), 1)

    def test_rejects_bad_uploads(self) -> None:
        self.assertEqual(_upload(self.client, "x.exe", b"MZ...").status_code, 400)
        self.assertEqual(_upload(self.client, "empty.txt", b"").status_code, 400)
        with patch.object(rag_config, "MAX_UPLOAD_BYTES", 10):
            self.assertEqual(_upload(self.client, "big.txt", b"x" * 50).status_code, 413)
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_path_traversal_in_filename_is_neutralised(self) -> None:
        response = _upload(self.client, "../../etc/evil.txt", PLANTS.encode())
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["name"], "evil.txt")
        db = get_db()
        try:
            stored = db.query(RagDocument).one().stored_name
        finally:
            db.close()
        self.assertTrue((rag_config.DOCUMENTS_DIR / stored).is_file())

    def test_storage_is_kept_out_of_git_automatically(self) -> None:
        _upload(self.client, "plants.txt", PLANTS.encode())
        self.assertEqual((rag_config.DOCUMENTS_DIR / ".gitignore").read_text(), "*\n")

    def test_unreadable_file_ends_in_error_status(self) -> None:
        _upload(self.client, "blank.txt", b"   \n  ")
        doc = self.client.get("/api/documents").json()[0]
        self.assertEqual(doc["status"], "ERROR")
        self.assertIn("No extractable text", doc["error"])

    def test_embedding_failure_is_reported_then_reindex_recovers(self) -> None:
        failing = AsyncMock(side_effect=embeddings.EmbeddingError("no embedding model"))
        with patch.object(embeddings, "embed", failing):
            _upload(self.client, "plants.txt", PLANTS.encode())
        doc = self.client.get("/api/documents").json()[0]
        self.assertEqual((doc["status"], doc["error"]), ("ERROR", "no embedding model"))

        self.assertEqual(self.client.post(f"/api/documents/{doc['id']}/reindex").status_code, 202)
        self.assertEqual(self.client.get("/api/documents").json()[0]["status"], "INDEXED")

    def test_get_document_includes_chunk_preview(self) -> None:
        doc_id = _upload(self.client, "plants.txt", PLANTS.encode()).json()["id"]
        detail = self.client.get(f"/api/documents/{doc_id}?chunks=2").json()
        self.assertLessEqual(len(detail["chunk_preview"]), 2)
        self.assertIn("Photosynthesis", detail["chunk_preview"][0]["text"])
        self.assertEqual(self.client.get("/api/documents/nope").status_code, 404)

    def test_delete_removes_file_chunks_and_vectors(self) -> None:
        doc_id = _upload(self.client, "plants.txt", PLANTS.encode()).json()["id"]
        db = get_db()
        try:
            stored = db.query(RagDocument).one().stored_name
            self.assertGreater(db.query(RagChunk).count(), 0)
        finally:
            db.close()
        self.assertGreater(_vector_count(doc_id), 0)

        self.assertEqual(self.client.delete(f"/api/documents/{doc_id}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/documents/{doc_id}").status_code, 404)

        db = get_db()
        try:
            self.assertEqual(db.query(RagChunk).count(), 0)
        finally:
            db.close()
        self.assertEqual(_vector_count(doc_id), 0)
        self.assertFalse((rag_config.DOCUMENTS_DIR / stored).exists())

    def test_clear_all(self) -> None:
        _upload(self.client, "a.txt", PLANTS.encode())
        _upload(self.client, "b.txt", CARS.encode())
        self.assertEqual(
            self.client.delete("/api/documents").json(), {"success": True, "deleted": 2}
        )
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_reindex_does_not_duplicate_chunks(self) -> None:
        doc_id = _upload(self.client, "plants.txt", PLANTS.encode()).json()["id"]
        before = self.client.get("/api/documents").json()[0]["chunks"]
        self.client.post(f"/api/documents/{doc_id}/reindex")
        after = self.client.get("/api/documents").json()[0]["chunks"]
        self.assertEqual(before, after)
        db = get_db()
        try:
            self.assertEqual(db.query(RagChunk).count(), after)
        finally:
            db.close()
        self.assertEqual(_vector_count(doc_id), after)

    def test_interrupted_documents_are_flagged_on_first_use(self) -> None:
        doc_id = _upload(self.client, "plants.txt", PLANTS.encode()).json()["id"]
        db = get_db()
        try:
            db.query(RagDocument).filter(RagDocument.id == doc_id).update({"status": "PROCESSING"})
            db.commit()
        finally:
            db.close()

        with patch.object(service, "_prepared", False):  # simulate a fresh process
            doc = self.client.get("/api/documents").json()[0]
        self.assertEqual(doc["status"], "ERROR")
        self.assertIn("interrupted", doc["error"])

    # ----------------------------------------------------------------- search

    def test_search_returns_the_relevant_document_first(self) -> None:
        _upload(self.client, "plants.txt", PLANTS.encode())
        _upload(self.client, "cars.txt", CARS.encode())
        results = self.client.post(
            "/api/documents/search",
            json={"query": "how does chlorophyll absorb sunlight?", "top_k": 3},
        ).json()["results"]
        self.assertEqual(results[0]["document_name"], "plants.txt")
        self.assertEqual(results[0]["n"], 1)
        self.assertGreater(results[0]["score"], 0.1)

    def test_disabled_documents_are_not_searched(self) -> None:
        doc_id = _upload(self.client, "plants.txt", PLANTS.encode()).json()["id"]
        query = {"query": "chlorophyll sunlight"}
        self.assertTrue(self.client.post("/api/documents/search", json=query).json()["results"])

        patched = self.client.patch(f"/api/documents/{doc_id}", json={"enabled": False})
        self.assertFalse(patched.json()["enabled"])
        self.assertEqual(self.client.post("/api/documents/search", json=query).json()["results"], [])

        self.client.patch(f"/api/documents/{doc_id}", json={"enabled": True})
        self.assertTrue(self.client.post("/api/documents/search", json=query).json()["results"])

    def test_documents_from_another_embedding_model_are_stale(self) -> None:
        with patch.object(embeddings, "model_name", return_value="model-a"):
            _upload(self.client, "plants.txt", PLANTS.encode())
        with patch.object(embeddings, "model_name", return_value="model-b"):
            self.assertTrue(self.client.get("/api/documents").json()[0]["stale"])
            results = self.client.post(
                "/api/documents/search", json={"query": "chlorophyll"}
            ).json()["results"]
            self.assertEqual(results, [])

    def test_search_without_embedding_model_is_503(self) -> None:
        _upload(self.client, "plants.txt", PLANTS.encode())
        failing = AsyncMock(side_effect=embeddings.EmbeddingError("no embedding model"))
        with patch.object(embeddings, "embed", failing):
            response = self.client.post("/api/documents/search", json={"query": "chlorophyll"})
        self.assertEqual(response.status_code, 503)

    def test_embedding_endpoints(self) -> None:
        status = self.client.get("/api/rag/embedding").json()
        for key in ("status", "configured", "configured_model", "settings", "warnings"):
            self.assertIn(key, status)
        unloaded = self.client.post("/api/rag/embedding/unload").json()
        self.assertEqual(unloaded["status"], "unloaded")

        with patch.object(rag_config, "EMBEDDING_MODEL_FILE", ""):
            response = self.client.post("/api/rag/embedding/load")
        self.assertEqual(response.status_code, 503)
        self.assertIn("EMBEDDING_MODEL_FILE", response.json()["detail"])


class RagChatTests(_Base):
    def setUp(self) -> None:
        super().setUp()
        _upload(self.client, "plants.txt", PLANTS.encode())
        _upload(self.client, "cars.txt", CARS.encode())

    def _stored(self, conversation_id: str) -> list[tuple[str, str]]:
        db = get_db()
        try:
            rows = db.query(Message).filter(Message.conversation_id == conversation_id).all()
            return sorted((m.role, m.content) for m in rows)
        finally:
            db.close()

    def test_context_is_injected_but_not_stored(self) -> None:
        reply = AsyncMock(
            return_value={"content": "It absorbs light [1].", "usage": {"completion_tokens": 5}, "model": "m"}
        )
        question = "How does chlorophyll absorb sunlight?"
        with patch("routes.chat.chat", reply):
            response = self.client.post(
                "/api/rag/chat", json={"messages": [{"role": "user", "content": question}]}
            )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()

        sent = reply.await_args.kwargs["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertIn("[1] plants.txt", sent[0]["content"])
        self.assertIn("Chlorophyll", sent[0]["content"])
        self.assertEqual(sent[-1], {"role": "user", "content": question})

        self.assertEqual(body["sources"][0]["document_name"], "plants.txt")
        self.assertEqual(
            self._stored(body["conversation_id"]),
            [("assistant", "It absorbs light [1]."), ("user", question)],
        )

    def test_follow_up_continues_the_same_conversation(self) -> None:
        reply = AsyncMock(return_value={"content": "ok", "usage": None, "model": "m"})
        with patch("routes.chat.chat", reply):
            first = self.client.post(
                "/api/rag/chat",
                json={"messages": [{"role": "user", "content": "What is chlorophyll?"}]},
            ).json()
            second = self.client.post(
                "/api/rag/chat",
                json={
                    "conversation_id": first["conversation_id"],
                    "messages": [
                        {"role": "user", "content": "What is chlorophyll?"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "And why does it matter for plants?"},
                    ],
                },
            ).json()
        self.assertEqual(second["conversation_id"], first["conversation_id"])
        users = [c for r, c in self._stored(first["conversation_id"]) if r == "user"]
        self.assertEqual(sorted(users), ["And why does it matter for plants?", "What is chlorophyll?"])

    def test_regenerate_passes_through_to_the_existing_route(self) -> None:
        reply = AsyncMock(return_value={"content": "first", "usage": None, "model": "m"})
        with patch("routes.chat.chat", reply):
            first = self.client.post(
                "/api/rag/chat",
                json={"messages": [{"role": "user", "content": "What is chlorophyll?"}]},
            ).json()
        reply = AsyncMock(return_value={"content": "second", "usage": None, "model": "m"})
        with patch("routes.chat.chat", reply):
            self.client.post(
                "/api/rag/chat",
                json={
                    "conversation_id": first["conversation_id"],
                    "persist_user_message": False,
                    "replace_assistant_index": 0,
                    "messages": [{"role": "user", "content": "What is chlorophyll?"}],
                },
            )
        self.assertEqual(
            self._stored(first["conversation_id"]),
            [("assistant", "second"), ("user", "What is chlorophyll?")],
        )

    def test_plain_chat_endpoint_is_untouched(self) -> None:
        reply = AsyncMock(return_value={"content": "hi", "usage": None, "model": "m"})
        messages = [{"role": "user", "content": "How does chlorophyll absorb sunlight?"}]
        with patch("routes.chat.chat", reply):
            body = self.client.post("/api/chat", json={"messages": messages}).json()
        self.assertEqual(reply.await_args.kwargs["messages"], messages)
        self.assertNotIn("sources", body)

    def test_no_relevant_documents_sends_the_plain_prompt(self) -> None:
        self.client.delete("/api/documents")
        reply = AsyncMock(return_value={"content": "hi", "usage": None, "model": "m"})
        messages = [{"role": "user", "content": "anything at all"}]
        with patch("routes.chat.chat", reply):
            body = self.client.post("/api/rag/chat", json={"messages": messages}).json()
        self.assertEqual(reply.await_args.kwargs["messages"], messages)
        self.assertEqual(body["sources"], [])

    def test_existing_system_message_is_extended_not_duplicated(self) -> None:
        sources = [rag.Source(1, "d", "plants.txt", None, 0, 0.9, "Chlorophyll absorbs light.")]
        merged = rag.inject_context(
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q"}], sources
        )
        self.assertEqual([m["role"] for m in merged], ["system", "user"])
        self.assertTrue(merged[0]["content"].startswith("Be brief."))
        self.assertIn("[1] plants.txt", merged[0]["content"])

    def test_context_budget_is_respected(self) -> None:
        sources = [rag.Source(i, "d", "f.txt", None, i, 0.9, "word " * 200) for i in range(1, 6)]
        message = rag.build_context_message(sources, max_chars=1500)
        self.assertLess(len(message["content"]), 1500 + len(rag._INSTRUCTIONS) + 10)
        self.assertNotIn("[5]", message["content"])

    def test_short_follow_up_reuses_the_previous_question(self) -> None:
        query = rag.query_from_messages(
            [
                {"role": "user", "content": "How does photosynthesis work in plants?"},
                {"role": "assistant", "content": "..."},
                {"role": "user", "content": "and why?"},
            ]
        )
        self.assertIn("photosynthesis", query)
        self.assertIn("and why?", query)

    def test_retrieval_failure_is_503_and_stores_nothing(self) -> None:
        failing = AsyncMock(side_effect=embeddings.EmbeddingError("no embedding model"))
        with patch.object(embeddings, "embed", failing):
            response = self.client.post(
                "/api/rag/chat",
                json={"messages": [{"role": "user", "content": "chlorophyll sunlight?"}]},
            )
        self.assertEqual(response.status_code, 503)
        self.assertIn("Document search is unavailable", response.json()["detail"])
        db = get_db()
        try:
            self.assertEqual(db.query(Message).filter(Message.content == "chlorophyll sunlight?").count(), 0)
        finally:
            db.close()

    def test_streaming_sends_sources_first_and_persists_the_answer(self) -> None:
        seen: dict = {}

        async def fake_stream(messages, **kwargs):
            seen["messages"] = messages
            yield {"content": "Plants "}
            yield {"content": "use light."}
            yield {"done": True}

        question = "How does chlorophyll absorb sunlight?"
        with patch("chat_service.stream_chat", fake_stream):
            response = self.client.post(
                "/api/rag/chat/stream",
                json={"messages": [{"role": "user", "content": question}]},
            )
        self.assertEqual(response.status_code, 200)
        events = [l[5:].strip() for l in response.text.splitlines() if l.startswith("data:")]

        self.assertEqual(json.loads(events[0])["sources"][0]["document_name"], "plants.txt")
        self.assertEqual(json.loads(events[1]), {"content": "Plants "})
        self.assertEqual(events[-1], "[DONE]")
        self.assertEqual(seen["messages"][0]["role"], "system")
        self.assertIn("x-conversation-id", response.headers)
        self.assertEqual(
            self._stored(response.headers["x-conversation-id"]),
            [("assistant", "Plants use light."), ("user", question)],
        )

    def test_streaming_without_matches_has_no_sources_event(self) -> None:
        self.client.delete("/api/documents")

        async def fake_stream(messages, **kwargs):
            yield {"content": "Hi"}
            yield {"done": True}

        with patch("chat_service.stream_chat", fake_stream):
            response = self.client.post(
                "/api/rag/chat/stream",
                json={"messages": [{"role": "user", "content": "hello there friend"}]},
            )
        events = [l[5:].strip() for l in response.text.splitlines() if l.startswith("data:")]
        self.assertEqual(json.loads(events[0]), {"content": "Hi"})


if __name__ == "__main__":
    unittest.main()
