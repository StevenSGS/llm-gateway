"""The loopback proxy: one port, three protocols, a backend started on demand.

Design notes kept short because the code below is the reference:

- One asyncio server on loopback. Every request either passes through untouched
  (OpenAI chat completions), is translated before and after (Responses and
  Anthropic messages), or is answered locally (/v1/models, health, status).
- The backend is started by `backend.command` on the first request that needs
  it and stopped after `backend.idle_seconds` without traffic. An empty command
  means somebody else owns the process, so the proxy only probes the port.
- A flock on a state directory file keeps a second proxy instance from starting
  and reporting the same port twice.
- Streaming is relayed, never buffered: the session libraries on both sides emit
  deltas that a client renders while the model is still generating.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from . import catalog
from .backend import Backend, BackendError, probe
from .translate import anthropic, responses

MAX_HEAD = 64 * 1024
CHUNK = 64 * 1024
HOP_BY_HOP = {
    "host", "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "content-length", "expect",
}

TEXT_PATHS = {"/health", "/props", "/slots", "/metrics", "/v1/models"}
CHAT_PATH = "/v1/chat/completions"
RESPONSES_PATH = "/v1/responses"
MESSAGES_PATH = "/v1/messages"
COUNT_TOKENS_PATH = "/v1/messages/count_tokens"


def log(message):
    sys.stderr.write("%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), message))
    sys.stderr.flush()


class Supervisor:
    """Owns the backend process, or watches one owned by somebody else."""

    def __init__(self, config, state_dir):
        self.config = config
        self.state_dir = Path(state_dir)
        self.state_file = self.state_dir / "state.json"
        self.lock_file = self.state_dir / "lock"
        self.backend = Backend(config.backend.url, config.backend.api_key,
                               config.backend.request_timeout)
        self.proc = None
        self.started = 0.0
        self.last_activity = time.time()
        self.inflight = 0
        self._lock = asyncio.Lock()

    # -- state ------------------------------------------------------------
    def read_state(self):
        try:
            return json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return {}

    def write_state(self, **fields):
        state = self.read_state()
        state.update(fields)
        state["updated"] = time.time()
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            os.replace(tmp, self.state_file)
        except OSError:
            pass

    def busy(self):
        return self.inflight > 0 or (self.proc is not None and self.proc.poll() is None)

    def status(self):
        state = self.read_state()
        alive = self.proc is not None and self.proc.poll() is None
        return {
            "proxy": self.config.proxy.base_url,
            "backend": self.config.backend.url,
            "backend_managed": bool(self.config.backend.command),
            "backend_running": alive or probe(self.config.backend.url),
            "models": catalog.backend_ids(self.models_cached()),
            "inflight": self.inflight,
            "idle_seconds": int(time.time() - self.last_activity),
            "state": "busy" if self.inflight else ("ready" if alive else "idle"),
            "pid": state.get("pid"),
        }

    def models_cached(self):
        try:
            return self.backend.models(timeout=1.5).get("data", [])
        except (BackendError, OSError, ValueError):
            return []

    # -- process ----------------------------------------------------------
    def _start(self):
        command = list(self.config.backend.command)
        if not command:
            raise BackendError("no backend command configured and nothing listening")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        logfile = open(self.state_dir / "backend.log", "ab")
        log("starting backend: %s" % " ".join(command))
        try:
            self.proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=logfile,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        except OSError as error:
            logfile.close()
            raise BackendError("backend command failed to start: %s" % error) from None
        finally:
            logfile.close()
        self.started = time.time()
        self.write_state(pid=self.proc.pid, started=self.started)

    def _stop(self):
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            self.write_state(pid=None, state="idle")
            return
        log("stopping backend pid=%d" % proc.pid)
        try:
            proc.terminate()
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), 9)
            except OSError:
                pass
        except OSError:
            pass
        self.write_state(pid=None, state="idle")

    async def ensure(self):
        """Return a reachable backend, starting one when allowed to."""
        async with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                self.last_activity = time.time()
                return self.backend
            if probe(self.config.backend.url):
                self.last_activity = time.time()
                return self.backend
            if not self.config.backend.command:
                raise BackendError(
                    "backend not reachable at %s; set backend.command to have it started"
                    % self.config.backend.url)
            await asyncio.to_thread(self._start)
            deadline = time.time() + self.config.backend.start_timeout
            while time.time() < deadline:
                if await asyncio.to_thread(
                        self.backend.health, self.config.backend.health_path, 2.0):
                    log("backend ready pid=%s" % (self.proc.pid if self.proc else "?"))
                    self.write_state(state="ready")
                    self.last_activity = time.time()
                    return self.backend
                if self.proc is not None and self.proc.poll() is not None:
                    await asyncio.to_thread(self._stop)
                    raise BackendError("backend exited before becoming healthy")
                await asyncio.sleep(0.5)
            await asyncio.to_thread(self._stop)
            raise BackendError("backend did not become healthy in %ds"
                               % int(self.config.backend.start_timeout))

    # -- idle -------------------------------------------------------------
    async def watchdog(self, tick=10.0):
        while True:
            await asyncio.sleep(tick)
            if self.proc is None or self.proc.poll() is not None:
                continue
            if self.inflight:
                self.last_activity = time.time()
                continue
            idle = time.time() - self.last_activity
            if idle < self.config.backend.idle_seconds:
                self.write_state(state="ready", idle=int(idle))
                continue
            log("idle for %ds, unloading" % int(idle))
            if not await asyncio.to_thread(self.backend.unload):
                log("backend does not expose /models/unload; stopping it")
                await asyncio.to_thread(self._stop)
                continue
            self.started = 0.0
            self.write_state(state="idle", idle=0)


class Handler:
    """One HTTP/1.1 request at a time, no keep-alive."""

    def __init__(self, supervisor):
        self.sup = supervisor
        self.config = supervisor.config

    async def __call__(self, reader, writer):
        try:
            await self.handle(reader, writer)
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        except Exception as error:  # noqa: BLE001 - a proxy must not die per request
            log("request failed: %r" % error)
            try:
                await send_json(writer, 500, responses.error_response(str(error)))
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def handle(self, reader, writer):
        head = await read_until(reader, b"\r\n\r\n", MAX_HEAD)
        if not head:
            return
        request = parse_head(head)
        if request is None:
            await send_json(writer, 400, {"error": {"message": "malformed request"}})
            return
        method, target, version, headers = request
        path = urllib.parse.urlsplit(target.decode("latin-1")).path or "/"
        body = await read_body(reader, headers)

        if self.config.proxy.require_token and not self._authorized(headers):
            await send_json(writer, 401, {"error": {"message": "missing or invalid token"}})
            return

        try:
            await self.route(method, path, target, headers, body, writer)
        except BackendError as error:
            payload = responses.error_response(str(error), "upstream_error")
            await send_json(writer, error.status, payload, path)

    def _authorized(self, headers):
        expected = self.config.proxy.token
        supplied = header(headers, b"authorization") or b""
        if supplied.lower().startswith(b"bearer "):
            supplied = supplied[7:]
        api_key = header(headers, b"x-api-key") or b""
        return supplied.decode("latin-1") == expected or api_key.decode("latin-1") == expected

    async def route(self, method, path, target, headers, body, writer):
        clean = path.rstrip("/")
        if clean in ("/health", "/healthz"):
            await send_json(writer, 200, {"status": "ok"})
            return
        if clean in ("/status", "/v1/status") and method == "GET":
            await send_json(writer, 200, self.sup.status())
            return
        if clean in ("/v1/models", "/models"):
            upstream = await asyncio.to_thread(self.sup.models_cached)
            await send_json(writer, 200, catalog.listing(self.config, upstream))
            return
        if clean == COUNT_TOKENS_PATH:
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, ValueError):
                await send_json(writer, 400, anthropic.error_body("body is not valid JSON"))
                return
            await send_json(writer, 200, anthropic.count_tokens(payload))
            return
        if clean == RESPONSES_PATH:
            await self.responses(method, headers, body, writer)
            return
        if clean == MESSAGES_PATH:
            await self.anthropic(method, headers, body, writer)
            return
        await self.passthrough(method, target, headers, body, writer)

    # -- passthrough ------------------------------------------------------
    async def passthrough(self, method, target, headers, body, writer):
        backend = await self.sup.ensure()
        self.sup.inflight += 1
        connection = backend._connection()
        try:
            payload = body
            request_headers = {k.decode("latin-1"): v.decode("latin-1")
                               for k, v in headers
                               if k.decode("latin-1").lower() not in HOP_BY_HOP}
            request_headers["Accept-Encoding"] = "identity"
            if backend.api_key:
                request_headers["Authorization"] = "Bearer " + backend.api_key
            connection.request(method.decode("latin-1"), target.decode("latin-1"),
                               body=payload if payload else None,
                               headers=request_headers)
            response = connection.getresponse()
            writer.write(("HTTP/1.1 %d %s\r\n" % (response.status, response.reason)).encode())
            for name, value in response.getheaders():
                if name.lower() in ("transfer-encoding", "connection", "content-length"):
                    continue
                writer.write(("%s: %s\r\n" % (name, value)).encode("latin-1"))
            chunked = response.getheader("Transfer-Encoding", "").lower() == "chunked"
            if chunked:
                writer.write(b"Transfer-Encoding: chunked\r\n")
                writer.write(b"Connection: close\r\n\r\n")
                await writer.drain()
                await relay(response, writer, chunked)
            else:
                # http.client has already decoded any chunking, so the length
                # has to come from the body that is actually about to be sent.
                payload = response.read()
                writer.write(b"Content-Length: %d\r\n" % len(payload))
                writer.write(b"Connection: close\r\n\r\n")
                await writer.drain()
                writer.write(payload)
                await writer.drain()
        finally:
            self.sup.inflight = max(0, self.sup.inflight - 1)
            self.sup.last_activity = time.time()
            connection.close()

    # -- Responses --------------------------------------------------------
    async def responses(self, method, headers, body, writer):
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, ValueError):
            await send_json(writer, 400, responses.error_response("body is not valid JSON"))
            return
        requested = payload.get("model")
        if not catalog.known(requested, self.config, self.sup.models_cached()):
            await send_json(writer, 400, responses.error_response(
                "unknown model: %s" % requested))
            return
        try:
            chat_body = responses.responses_to_chat(
                payload, self.config.models.map, self.config.models.default)
        except ValueError as error:
            await send_json(writer, 400, responses.error_response(str(error)))
            return

        backend = await self.sup.ensure()
        self.sup.inflight += 1
        try:
            if chat_body.get("stream"):
                await self._responses_stream(backend, chat_body, requested, writer)
            else:
                chat = await asyncio.to_thread(backend.chat, chat_body)
                await send_json(writer, 200,
                                responses.chat_to_responses(chat, requested))
        finally:
            self.sup.inflight = max(0, self.sup.inflight - 1)
            self.sup.last_activity = time.time()

    async def _responses_stream(self, backend, chat_body, requested, writer):
        events = responses.ResponsesStream(requested)
        await start_sse(writer)
        for name, data in events.start():
            await write_sse(writer, name, data)
        try:
            async for chunk in iter_stream(backend, chat_body):
                for name, data in events.feed(chunk):
                    await write_sse(writer, name, data)
            usage = {"prompt_tokens": 0,
                     "completion_tokens": max(1, len("".join(events.text)) // 4)}
            for name, data in events.finish_events(usage):
                await write_sse(writer, name, data)
        except BackendError as error:
            await write_sse(writer, "response.failed", {
                "type": "response.failed",
                "response": {"status": "failed", "error": {"message": str(error)}},
            })
        await end_sse(writer)

    # -- Anthropic --------------------------------------------------------
    async def anthropic(self, method, headers, body, writer):
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, ValueError):
            await send_json(writer, 400, anthropic.error_body("body is not valid JSON"))
            return
        requested = payload.get("model")
        if not catalog.known(requested, self.config, self.sup.models_cached()):
            await send_json(writer, 400, anthropic.error_body(
                "unknown model: %s" % requested, "invalid_request_error"))
            return
        try:
            chat_body = anthropic.messages_to_chat(
                payload, self.config.models.map, self.config.models.default)
        except ValueError as error:
            await send_json(writer, 400, anthropic.error_body(str(error), "invalid_request_error"))
            return

        backend = await self.sup.ensure()
        self.sup.inflight += 1
        try:
            if payload.get("stream"):
                await self._anthropic_stream(backend, chat_body, requested, writer)
            else:
                chat = await asyncio.to_thread(backend.chat, chat_body)
                await send_json(writer, 200, anthropic.chat_to_message(chat, requested))
        finally:
            self.sup.inflight = max(0, self.sup.inflight - 1)
            self.sup.last_activity = time.time()

    async def _anthropic_stream(self, backend, chat_body, requested, writer):
        stream = anthropic.MessageStream(requested)
        await start_sse(writer)
        try:
            async for chunk in iter_stream(backend, chat_body):
                for name, data in stream.feed(chunk):
                    await write_sse(writer, name, data)
            for name, data in stream.finish_events({}):
                await write_sse(writer, name, data)
        except BackendError as error:
            await write_sse(writer, "error", anthropic.error_body(str(error)))
        await end_sse(writer)


async def read_until(reader, marker, limit):
    try:
        return await reader.readuntil(marker)
    except asyncio.IncompleteReadError as error:
        return error.partial or b""
    except asyncio.LimitOverrunError:
        return b""


def parse_head(head):
    lines = head.split(b"\r\n")
    if not lines or not lines[0]:
        return None
    parts = lines[0].split(b" ")
    if len(parts) < 2:
        return None
    method = parts[0]
    target = parts[1]
    version = parts[2] if len(parts) > 2 else b"HTTP/1.1"
    headers = []
    for line in lines[1:]:
        if not line:
            break
        if b":" in line:
            name, value = line.split(b":", 1)
            headers.append((name.strip(), value.strip()))
    return method, target, version, headers


def header(headers, name):
    for key, value in headers:
        if key.lower() == name:
            return value
    return None


async def read_body(reader, headers):
    length = header(headers, b"content-length")
    if length is not None:
        remaining = int(length)
        chunks = []
        while remaining > 0:
            chunk = await reader.read(min(CHUNK, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
    encoding = header(headers, b"transfer-encoding")
    if encoding and b"chunked" in encoding.lower():
        return await read_chunked(reader)
    return b""


async def read_chunked(reader):
    out = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            break
        try:
            size = int(line.split(b";")[0].strip(), 16)
        except ValueError:
            break
        if size == 0:
            await reader.readline()
            break
        out += await reader.readexactly(size)
        await reader.readline()
    return bytes(out)


async def send_json(writer, status, payload):
    body = json.dumps(payload).encode()
    writer.write(("HTTP/1.1 %d %s\r\n" % (status, _reason(status))).encode())
    writer.write(b"Content-Type: application/json\r\n")
    writer.write(b"Content-Length: " + str(len(body)).encode() + b"\r\n")
    writer.write(b"Connection: close\r\n\r\n" + body)
    await writer.drain()


def _reason(status):
    return {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
            500: "Internal Server Error", 502: "Bad Gateway",
            503: "Service Unavailable"}.get(status, "OK" if status < 300 else "Error")


async def start_sse(writer):
    writer.write(b"HTTP/1.1 200 OK\r\n")
    writer.write(b"Content-Type: text/event-stream\r\n")
    writer.write(b"Cache-Control: no-cache\r\n")
    writer.write(b"Transfer-Encoding: chunked\r\n")
    writer.write(b"Connection: close\r\n\r\n")
    await writer.drain()


async def write_sse(writer, event, data):
    payload = ("event: %s\ndata: %s\n\n" % (event, json.dumps(data))).encode()
    writer.write(b"%x\r\n" % len(payload) + payload + b"\r\n")
    await writer.drain()


async def end_sse(writer):
    writer.write(b"0\r\n\r\n")
    await writer.drain()


async def iter_stream(backend, chat_body):
    """Yield upstream SSE chunks without blocking the event loop."""
    queue = asyncio.Queue(maxsize=16)
    loop = asyncio.get_running_loop()
    done = object()

    def pump():
        try:
            for chunk in backend.stream_chat(chat_body):
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        except Exception as error:  # noqa: BLE001 - forwarded to the client
            loop.call_soon_threadsafe(queue.put_nowait, error)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, done)

    task = asyncio.create_task(asyncio.to_thread(pump))
    try:
        while True:
            item = await queue.get()
            if item is done:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        await task


async def relay(response, writer, chunked):
    """Copy an upstream body to the client, re-chunking when needed."""
    while True:
        chunk = response.read1(CHUNK) if hasattr(response, "read1") else response.read(CHUNK)
        if not chunk:
            break
        if chunked:
            writer.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
        else:
            writer.write(chunk)
        await writer.drain()
    if chunked:
        writer.write(b"0\r\n\r\n")
        await writer.drain()


class Proxy:
    def __init__(self, config):
        self.config = config
        self.supervisor = Supervisor(config, config_path_state())
        self.handler = Handler(self.supervisor)
        self.server = None
        self.watchdog = None

    async def start(self):
        self.server = await asyncio.start_server(
            self.handler, self.config.proxy.host, self.config.proxy.port,
            reuse_address=True)
        return self.server

    async def serve(self):
        await self.start()
        self.watchdog = asyncio.create_task(self.supervisor.watchdog())
        try:
            await self.server.serve_forever()
        finally:
            self.watchdog.cancel()
            self.server.close()
            await self.server.wait_closed()
            await asyncio.to_thread(self.supervisor._stop)


def config_path_state():
    from .config import state_dir
    return state_dir()


def acquire_lock(state_path):
    """Hold an exclusive flock for the proxy lifetime. Returns the file object."""
    Path(state_path).mkdir(parents=True, exist_ok=True)
    handle = open(Path(state_path) / "lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.write(str(os.getpid()))
    handle.flush()
    return handle
