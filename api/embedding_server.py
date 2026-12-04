"""Managed llama-server for the embedding model.

Mirrors the conventions of ``runtime.RuntimeManager`` (free port, wait for
``/health``, terminate the whole process group) but is independent of it: the
chat model and the embedding model are separate processes with separate
lifecycles, ports and settings, and neither can disturb the other.

The server is started lazily the first time something needs a vector and then
stays loaded until it is unloaded or the application exits.

Settings (see ``rag_config``): ``EMBEDDING_MODEL_FILE``, ``EMBEDDING_CONTEXT``,
``EMBEDDING_POOLING``, ``EMBEDDING_GPU_LAYERS``, ``EMBEDDING_THREADS`` and the
``EMBEDDING_PORT_START``/``EMBEDDING_PORT_END`` range. ``EMBEDDING_BASE_URL``
skips process management and uses a server you run yourself.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import shutil
import signal
import socket
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

import config
import rag_config
from registry import InvalidModelFile, resolve_model_path, validate_gguf_file

logger = logging.getLogger("offline_llm.embedding_server")

_POSIX = os.name == "posix"


class EmbeddingServerError(Exception):
    """The embedding server is not configured or could not be started."""


@dataclass
class EmbeddingState:
    status: str = "unloaded"  # unloaded | starting | running | stopping | error
    model: str | None = None
    port: int | None = None
    pid: int | None = None
    base_url: str | None = None
    started_at: str | None = None
    error: str | None = None


def _find_free_port(start: int, end: int) -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise EmbeddingServerError(f"No free port available in range {start}-{end}.")


def _read_log_tail(path: Path, lines: int = 25) -> str:
    try:
        content = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def _signal_process(process: subprocess.Popen[bytes], *, force: bool) -> None:
    """Stop the process (and its children on POSIX)."""
    if _POSIX:
        sig = signal.SIGKILL if force else signal.SIGTERM
        try:
            os.killpg(os.getpgid(process.pid), sig)
            return
        except (ProcessLookupError, PermissionError):
            pass
    process.kill() if force else process.terminate()


class EmbeddingServer:
    def __init__(self) -> None:
        self._state = EmbeddingState()
        self._process: subprocess.Popen[bytes] | None = None
        self._log_file = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ state

    @staticmethod
    def configured() -> bool:
        return bool(rag_config.EMBEDDING_BASE_URL or rag_config.EMBEDDING_MODEL_FILE)

    @staticmethod
    def model_name() -> str | None:
        """Identifier stored with each document so stale indexes can be spotted."""
        if rag_config.EMBEDDING_BASE_URL:
            return rag_config.EMBEDDING_BASE_URL
        if rag_config.EMBEDDING_MODEL_FILE:
            return Path(rag_config.EMBEDDING_MODEL_FILE).stem
        return None

    def snapshot(self) -> dict[str, Any]:
        data = asdict(self._state)
        data["configured"] = self.configured()
        data["configured_model"] = self.model_name()
        data["external"] = bool(rag_config.EMBEDDING_BASE_URL)
        data["settings"] = {
            "context": rag_config.EMBEDDING_CONTEXT,
            "pooling": rag_config.EMBEDDING_POOLING,
            "batch_size": rag_config.EMBEDDING_BATCH_SIZE,
            "gpu_layers": self._gpu_layers(),
            "threads": self._threads(),
        }
        data["warnings"] = rag_config.chunk_budget_warnings()
        return data

    def _alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @staticmethod
    def _gpu_layers() -> int | None:
        value = rag_config.EMBEDDING_GPU_LAYERS
        return value if value is not None else config.MODEL_GPU_LAYERS

    @staticmethod
    def _threads() -> int | None:
        value = rag_config.EMBEDDING_THREADS
        return value if value is not None else config.MODEL_THREADS

    def _build_command(self, binary: str, model_path: Path, port: int) -> list[str]:
        context = str(rag_config.EMBEDDING_CONTEXT)
        command = [
            binary,
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            context,
            "--embeddings",
            "--pooling",
            rag_config.EMBEDDING_POOLING,
            # Every chunk must fit in one physical batch. llama-server's default
            # (512) rejects longer inputs, so -b/-ub follow the context size.
            "-b",
            context,
            "-ub",
            context,
        ]
        gpu_layers = self._gpu_layers()
        if gpu_layers is not None:
            command.extend(["-ngl", str(gpu_layers)])
        threads = self._threads()
        if threads is not None:
            command.extend(["-t", str(threads)])
        return command

    # ------------------------------------------------------------------- start

    async def ensure_running(self) -> str:
        """Return the base URL of a ready embedding server, starting one if needed."""
        if rag_config.EMBEDDING_BASE_URL:
            return rag_config.EMBEDDING_BASE_URL

        if self._state.status == "running" and self._alive() and self._state.base_url:
            return self._state.base_url

        snapshot = await self.load()
        return snapshot["base_url"]

    async def load(self) -> dict[str, Any]:
        """Start the embedding server (no-op if it is already running)."""
        if rag_config.EMBEDDING_BASE_URL:
            return self.snapshot() | {"base_url": rag_config.EMBEDDING_BASE_URL}

        if not rag_config.EMBEDDING_MODEL_FILE:
            raise EmbeddingServerError(
                "No embedding model configured. Put a GGUF embedding model in the "
                "models directory and set EMBEDDING_MODEL_FILE (or EMBEDDING_BASE_URL)."
            )

        async with self._lock:
            if self._state.status == "running" and self._alive():
                return self.snapshot()

            if self._process is not None:  # died on its own: clean up first
                await self._stop_locked()

            try:
                model_path = resolve_model_path(rag_config.EMBEDDING_MODEL_FILE)
                validate_gguf_file(model_path)  # exists, is a real GGUF
            except InvalidModelFile as exc:
                raise EmbeddingServerError(
                    f"Embedding model file problem: {exc}"
                ) from exc

            binary = shutil.which(config.LLAMA_SERVER_BIN) or (
                config.LLAMA_SERVER_BIN
                if Path(config.LLAMA_SERVER_BIN).is_file()
                else None
            )
            if binary is None:
                raise EmbeddingServerError(
                    f"llama-server binary not found: {config.LLAMA_SERVER_BIN!r}. "
                    "Install llama.cpp or set LLAMA_SERVER_BIN."
                )

            port = _find_free_port(
                rag_config.EMBEDDING_PORT_START, rag_config.EMBEDDING_PORT_END
            )
            config.MODEL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = config.MODEL_LOG_DIR / f"llama-embedding-{port}.log"
            command = self._build_command(binary, model_path, port)

            self._state = EmbeddingState(status="starting", model=model_path.stem, port=port)
            logger.info("Starting embedding llama-server on port %s: %s", port, " ".join(command))

            try:
                self._log_file = open(log_path, "wb")  # noqa: SIM115 - closed on stop
                self._process = subprocess.Popen(  # noqa: S603
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=_POSIX,
                )
            except OSError as exc:
                self._cleanup_failed_start()
                self._state = EmbeddingState(status="error", error=str(exc))
                raise EmbeddingServerError(f"Could not launch llama-server: {exc}") from exc

            self._state.pid = self._process.pid
            ready, detail = await self._wait_until_ready(self._process, port)

            if not ready:
                tail = _read_log_tail(log_path)
                await self._stop_locked()
                message = f"Embedding server did not become ready: {detail}"
                if tail:
                    message += f"\n--- llama-server log ({log_path.name}) ---\n{tail}"
                self._state = EmbeddingState(status="error", error=message)
                raise EmbeddingServerError(message)

            self._state.status = "running"
            self._state.base_url = f"http://127.0.0.1:{port}"
            self._state.started_at = datetime.now(timezone.utc).isoformat()
            self._state.error = None
            return self.snapshot()

    async def _wait_until_ready(
        self, process: subprocess.Popen[bytes], port: int
    ) -> tuple[bool, str]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + config.MODEL_LOAD_TIMEOUT
        url = f"http://127.0.0.1:{port}/health"
        timeout = httpx.Timeout(connect=1.0, read=2.0, write=2.0, pool=1.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            while True:
                if process.poll() is not None:
                    return False, f"process exited with code {process.returncode}"
                try:
                    if (await client.get(url)).status_code == 200:
                        return True, "ready"
                except httpx.HTTPError:
                    pass
                if loop.time() >= deadline:
                    return False, f"timed out after {config.MODEL_LOAD_TIMEOUT}s"
                await asyncio.sleep(0.4)

    # -------------------------------------------------------------------- stop

    async def unload(self) -> dict[str, Any]:
        """Stop the embedding server. Safe to call when nothing is running."""
        async with self._lock:
            await self._stop_locked()
            self._state = EmbeddingState()
            return self.snapshot()

    async def _stop_locked(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            self._state.status = "stopping"
            _signal_process(process, force=False)
            try:
                await asyncio.to_thread(process.wait, config.MODEL_STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.warning("Embedding server pid %s did not stop; killing", process.pid)
                _signal_process(process, force=True)
                await asyncio.to_thread(process.wait, 5)
        self._cleanup_failed_start()

    def _cleanup_failed_start(self) -> None:
        self._process = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    async def shutdown(self) -> None:
        try:
            await self.unload()
        except Exception:  # pragma: no cover - shutdown must never raise
            logger.exception("Failed to stop the embedding server")

    def sync_shutdown(self) -> None:
        """atexit hook: make sure no orphaned llama-server outlives the app."""
        process = self._process
        if process is not None and process.poll() is None:
            _signal_process(process, force=False)
            try:
                process.wait(timeout=config.MODEL_STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                _signal_process(process, force=True)


embedding_server = EmbeddingServer()
atexit.register(embedding_server.sync_shutdown)
