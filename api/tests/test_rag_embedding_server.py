"""Embedding server lifecycle against a stub ``llama-server`` subprocess.

The stub implements ``GET /health`` and ``POST /v1/embeddings`` and records the
command line it was started with, so the real process management (spawn,
readiness wait, ports, restart, shutdown) is exercised without a model.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import rag_support  # noqa: F401  (sets up env before app imports)

import config  # noqa: E402
import embeddings  # noqa: E402
import llama_client  # noqa: E402
import rag_config  # noqa: E402
from embedding_server import EmbeddingServerError, embedding_server  # noqa: E402
from runtime import runtime_manager  # noqa: E402

STUB = textwrap.dedent(
    """\
    #!{python}
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1])
    with open(os.environ["FAKE_LLAMA_ARGS_FILE"], "a") as handle:
        handle.write(json.dumps(args) + "\\n")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({{"status": "ok"}})

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            inputs = json.loads(self.rfile.read(size))["input"]
            # Out of order on purpose: the client must sort by "index".
            data = [
                {{"index": i, "embedding": [float(len(t)), 3.0, 4.0]}}
                for i, t in enumerate(inputs)
            ][::-1]
            self._send({{"data": data}})

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """
)


class EmbeddingServerTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fake-llama-"))
        self.args_file = tmp / "args.jsonl"
        self.args_file.write_text("")
        script = tmp / "fake-llama-server"
        script.write_text(STUB.format(python=sys.executable))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)

        models_dir = Path(os.environ["MODELS_DIR"])
        models_dir.mkdir(parents=True, exist_ok=True)
        self.model_file = models_dir / "embed-test.Q8_0.gguf"
        self.model_file.write_bytes(b"GGUF" + b"\x00" * 32)

        os.environ["FAKE_LLAMA_ARGS_FILE"] = str(self.args_file)
        for patcher in (
            patch.object(config, "LLAMA_SERVER_BIN", str(script)),
            patch.object(config, "MODEL_LOAD_TIMEOUT", 20),
            patch.object(config, "MODEL_GPU_LAYERS", None),
            patch.object(config, "MODEL_THREADS", None),
            patch.object(rag_config, "EMBEDDING_MODEL_FILE", "embed-test.Q8_0.gguf"),
            patch.object(rag_config, "EMBEDDING_BASE_URL", ""),
            patch.object(rag_config, "EMBEDDING_GPU_LAYERS", None),
            patch.object(rag_config, "EMBEDDING_THREADS", None),
            patch.object(rag_config, "EMBEDDING_DOC_PREFIX", ""),
            patch.object(rag_config, "EMBEDDING_QUERY_PREFIX", ""),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        asyncio.run(embedding_server.unload())
        asyncio.run(runtime_manager.unload())

    def _started(self) -> list[list[str]]:
        return [json.loads(l) for l in self.args_file.read_text().splitlines() if l]

    # ------------------------------------------------------------------ tests

    def test_embed_starts_lazily_and_normalises(self) -> None:
        self.assertEqual(embedding_server.snapshot()["status"], "unloaded")

        vectors = asyncio.run(embeddings.embed(["a", "bb"]))

        norm = (1 + 9 + 16) ** 0.5  # stub returns [len(text), 3, 4]
        self.assertAlmostEqual(vectors[0][0], 1 / norm, places=5)
        self.assertAlmostEqual(sum(x * x for x in vectors[1]), 1.0, places=5)

        args = self._started()[0]
        self.assertIn("--embeddings", args)
        self.assertEqual(args[args.index("--pooling") + 1], "mean")
        self.assertEqual(args[args.index("-b") + 1], str(rag_config.EMBEDDING_CONTEXT))
        self.assertEqual(args[args.index("-ub") + 1], str(rag_config.EMBEDDING_CONTEXT))
        self.assertNotIn("--jinja", args)
        self.assertNotIn("-ngl", args)

        snapshot = embedding_server.snapshot()
        self.assertEqual(snapshot["status"], "running")
        self.assertEqual(snapshot["model"], "embed-test.Q8_0")
        self.assertTrue(
            rag_config.EMBEDDING_PORT_START <= snapshot["port"] <= rag_config.EMBEDDING_PORT_END
        )

    def test_server_is_reused_then_unloaded_cleanly(self) -> None:
        async def run():
            await embeddings.embed(["one"])
            first = embedding_server.snapshot()["pid"]
            await embeddings.embed(["two"])
            return first, embedding_server.snapshot()["pid"]

        first, second = asyncio.run(run())
        self.assertEqual(first, second)
        self.assertEqual(len(self._started()), 1)

        asyncio.run(embedding_server.unload())
        self.assertEqual(embedding_server.snapshot()["status"], "unloaded")
        with self.assertRaises(ProcessLookupError):
            os.kill(first, 0)

    def test_explicit_load_and_unload(self) -> None:
        snapshot = asyncio.run(embedding_server.load())
        self.assertEqual(snapshot["status"], "running")
        self.assertTrue(snapshot["base_url"].startswith("http://127.0.0.1:"))
        asyncio.run(embedding_server.unload())
        self.assertIsNone(embedding_server.snapshot()["base_url"])

    def test_restarts_after_the_process_dies(self) -> None:
        async def run():
            await embeddings.embed(["warm up"])
            pid = embedding_server.snapshot()["pid"]
            os.kill(pid, signal.SIGKILL)
            await asyncio.sleep(0.3)
            await embeddings.embed(["after crash"])
            return pid, embedding_server.snapshot()["pid"]

        old, new = asyncio.run(run())
        self.assertNotEqual(old, new)
        self.assertEqual(len(self._started()), 2)

    def test_batches_respect_batch_size(self) -> None:
        with patch.object(rag_config, "EMBEDDING_BATCH_SIZE", 2):
            vectors = asyncio.run(embeddings.embed(list("abcde")))
        self.assertEqual(len(vectors), 5)

    def test_prefixes_apply_to_queries_and_documents(self) -> None:
        async def run():
            with patch.object(rag_config, "EMBEDDING_QUERY_PREFIX", "search_query: "):
                query = await embeddings.embed(["x"], is_query=True)
                document = await embeddings.embed(["x"])
            return query[0][0], document[0][0]

        query_first, doc_first = asyncio.run(run())
        self.assertNotAlmostEqual(query_first, doc_first, places=3)  # stub encodes length

    def test_resource_settings_reach_the_command_line(self) -> None:
        with patch.object(rag_config, "EMBEDDING_GPU_LAYERS", 99), patch.object(
            rag_config, "EMBEDDING_THREADS", 3
        ), patch.object(rag_config, "EMBEDDING_CONTEXT", 256), patch.object(
            rag_config, "EMBEDDING_POOLING", "cls"
        ):
            asyncio.run(embedding_server.load())
        args = self._started()[0]
        self.assertEqual(args[args.index("-ngl") + 1], "99")
        self.assertEqual(args[args.index("-t") + 1], "3")
        self.assertEqual(args[args.index("-c") + 1], "256")
        self.assertEqual(args[args.index("--pooling") + 1], "cls")

    def test_falls_back_to_the_chat_models_resource_settings(self) -> None:
        with patch.object(config, "MODEL_GPU_LAYERS", 7), patch.object(config, "MODEL_THREADS", 5):
            asyncio.run(embedding_server.load())
        args = self._started()[0]
        self.assertEqual(args[args.index("-ngl") + 1], "7")
        self.assertEqual(args[args.index("-t") + 1], "5")

    def test_chat_runtime_is_not_disturbed(self) -> None:
        async def run():
            chat = await runtime_manager.load(
                model_id="chat-1",
                name="chat",
                path=str(self.model_file),
                quant="Q8_0",
                context=2048,
            )
            chat_url = llama_client.get_base_url()
            await embeddings.embed(["hello"])
            return chat, chat_url

        chat, chat_url = asyncio.run(run())
        self.assertEqual(llama_client.get_base_url(), chat_url)
        self.assertNotEqual(chat["port"], embedding_server.snapshot()["port"])
        self.assertEqual(runtime_manager.snapshot()["status"], "running")

        chat_args = [a for a in self._started() if "--jinja" in a]
        self.assertEqual(len(chat_args), 1)
        self.assertNotIn("--embeddings", chat_args[0])

        asyncio.run(embedding_server.unload())  # unloading one must not stop the other
        self.assertEqual(runtime_manager.snapshot()["status"], "running")

    def test_external_server_is_used_without_starting_a_process(self) -> None:
        asyncio.run(embedding_server.load())  # a stub we can point at
        url = embedding_server.snapshot()["base_url"]
        asyncio.run(embedding_server.unload())  # make sure nothing managed remains
        self.args_file.write_text("")

        async def run():
            # Start a standalone stub on its own and treat it as "external".
            import subprocess

            port = 8290
            proc = subprocess.Popen(
                [config.LLAMA_SERVER_BIN, "--port", str(port)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                await asyncio.sleep(0.8)
                with patch.object(rag_config, "EMBEDDING_BASE_URL", f"http://127.0.0.1:{port}"):
                    vectors = await embeddings.embed(["external"])
                    return vectors, embedding_server.snapshot()
            finally:
                proc.terminate()
                proc.wait(5)

        vectors, snapshot = asyncio.run(run())
        self.assertEqual(len(vectors), 1)
        self.assertEqual(snapshot["status"], "unloaded")  # nothing managed by us
        self.assertTrue(snapshot["external"])
        self.assertIsNotNone(url)

    def test_missing_configuration_is_a_clear_error(self) -> None:
        with patch.object(rag_config, "EMBEDDING_MODEL_FILE", ""):
            with self.assertRaises(embeddings.EmbeddingError) as ctx:
                asyncio.run(embeddings.embed(["x"]))
        self.assertIn("EMBEDDING_MODEL_FILE", str(ctx.exception))

    def test_missing_model_file_is_a_clear_error(self) -> None:
        with patch.object(rag_config, "EMBEDDING_MODEL_FILE", "nope.gguf"):
            with self.assertRaises(embeddings.EmbeddingError) as ctx:
                asyncio.run(embeddings.embed(["x"]))
        self.assertIn("does not exist", str(ctx.exception))
        self.assertEqual(self._started(), [])  # no process was launched

    def test_file_that_is_not_gguf_is_rejected_before_launch(self) -> None:
        (self.model_file.parent / "fake.gguf").write_bytes(b"not a gguf at all")
        with patch.object(rag_config, "EMBEDDING_MODEL_FILE", "fake.gguf"):
            with self.assertRaises(embeddings.EmbeddingError) as ctx:
                asyncio.run(embeddings.embed(["x"]))
        self.assertIn("bad magic bytes", str(ctx.exception))
        self.assertEqual(self._started(), [])

    def test_missing_binary_is_a_clear_error(self) -> None:
        with patch.object(config, "LLAMA_SERVER_BIN", "/nonexistent/llama-server"):
            with self.assertRaises(EmbeddingServerError) as ctx:
                asyncio.run(embedding_server.load())
        self.assertIn("llama-server binary not found", str(ctx.exception))

    def test_failed_start_reports_the_log_tail(self) -> None:
        bad = Path(tempfile.mkdtemp()) / "crashing-llama"
        bad.write_text("#!/bin/sh\necho 'boom: bad model' >&2\nexit 3\n")
        bad.chmod(0o755)
        with patch.object(config, "LLAMA_SERVER_BIN", str(bad)):
            with self.assertRaises(EmbeddingServerError) as ctx:
                asyncio.run(embedding_server.load())
        self.assertIn("exited with code 3", str(ctx.exception))
        self.assertIn("boom: bad model", str(ctx.exception))
        self.assertEqual(embedding_server.snapshot()["status"], "error")

    def test_snapshot_warns_when_chunks_exceed_the_embedding_window(self) -> None:
        with patch.object(rag_config, "CHUNK_SIZE", 2000), patch.object(
            rag_config, "EMBEDDING_CONTEXT", 128
        ):
            warnings = embedding_server.snapshot()["warnings"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("CHUNK_SIZE", warnings[0])


if __name__ == "__main__":
    unittest.main()
