"""End-to-end tests for the proxy against a fake OpenAI-compatible backend.

These exist because three real bugs shipped undetected: a config attribute read
from the wrong level, a bytes method handed to http.client, and a hardcoded
Content-Length of zero that dropped every response body. Unit tests on the
translators could not see any of them, because all three live in the wiring.
"""

import asyncio
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmgw.config import from_mapping  # noqa: E402
from llmgw.proxy import Proxy  # noqa: E402


class FakeBackend(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible server. Records what it was asked for."""

    received = []

    def log_message(self, *args):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/models"):
            self._send({"object": "list", "data": [{"id": "real-model"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        FakeBackend.received.append(request)
        self._send({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": request.get("model", "?"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "backend reply"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class StrictProxy:
    """A second proxy in its own loop, for tests that need different config."""

    def __init__(self, config):
        self.config = config
        self.port = config.proxy.port

    def __enter__(self):
        self.proxy = Proxy(self.config)
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self._serve, daemon=True).start()
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.port), 0.2):
                    return "http://127.0.0.1:%d" % self.port
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("proxy did not start")

    def _serve(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self.proxy.serve())

    def __exit__(self, *exc):
        if self.proxy.server:
            self.loop.call_soon_threadsafe(self.proxy.server.close)
        return False


def http_json(url, payload=None, method=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url, data=data, method=method or ("POST" if data else "GET"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as error:
        raw = error.read()
        return error.code, json.loads(raw) if raw else None


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend_port = free_port()
        cls.backend = ThreadingHTTPServer(("127.0.0.1", cls.backend_port), FakeBackend)
        threading.Thread(target=cls.backend.serve_forever, daemon=True).start()

        cls.proxy_port = free_port()
        cls.config = from_mapping({
            "proxy": {"host": "127.0.0.1", "port": cls.proxy_port},
            "backend": {"url": "http://127.0.0.1:%d/v1" % cls.backend_port,
                        "health_path": "/models", "idle_seconds": 0},
            "models": {"default": "real-model",
                       "map": {"codex-model": "real-model",
                               "claude-model": "real-model"}},
        })
        cls.proxy = Proxy(cls.config)
        cls.loop = asyncio.new_event_loop()
        cls.thread = threading.Thread(target=cls._serve, daemon=True)
        cls.thread.start()
        cls._wait_ready()

    @classmethod
    def _serve(cls):
        asyncio.set_event_loop(cls.loop)
        cls.loop.run_until_complete(cls.proxy.serve())

    @classmethod
    def _wait_ready(cls):
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", cls.proxy_port), 0.2):
                    return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("proxy did not start")

    @classmethod
    def tearDownClass(cls):
        if cls.proxy.server:
            cls.loop.call_soon_threadsafe(cls.proxy.server.close)
        cls.backend.shutdown()
        cls.backend.server_close()

    def base(self):
        return "http://127.0.0.1:%d" % self.proxy_port

    # -- catalog -----------------------------------------------------------

    def test_models_lists_the_catalog(self):
        status, body = http_json(self.base() + "/v1/models")
        self.assertEqual(status, 200)
        ids = {entry["id"] for entry in body["data"]}
        self.assertIn("codex-model", ids)
        self.assertIn("claude-model", ids)

    # -- passthrough -------------------------------------------------------

    def test_chat_completions_returns_the_backend_body(self):
        """Regression: the proxy used to answer 200 with Content-Length 0."""
        status, body = http_json(self.base() + "/v1/chat/completions", {
            "model": "real-model",
            "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "backend reply")

    # -- Responses ---------------------------------------------------------

    def test_responses_endpoint_translates_and_answers(self):
        status, body = http_json(self.base() + "/v1/responses", {
            "model": "codex-model",
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": "hello"}]}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "response")
        text = body["output"][0]["content"][0]["text"]
        self.assertEqual(text, "backend reply")

    def test_responses_rejects_an_unknown_model_when_strict(self):
        """Leniency is the default, so rejection is only promised under strict."""
        strict = from_mapping({
            "proxy": {"host": "127.0.0.1", "port": free_port()},
            "backend": {"url": "http://127.0.0.1:%d/v1" % self.backend_port,
                        "health_path": "/models", "idle_seconds": 0},
            "models": {"default": "real-model", "strict": True},
        })
        with StrictProxy(strict) as base:
            status, body = http_json(base + "/v1/responses", {
                "model": "not-a-model", "input": [],
            })
        self.assertEqual(status, 400)
        self.assertIn("error", body)

    # -- Anthropic ---------------------------------------------------------

    def test_messages_endpoint_translates_and_answers(self):
        status, body = http_json(self.base() + "/v1/messages", {
            "model": "claude-model",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["type"], "message")
        self.assertEqual(body["content"][0]["text"], "backend reply")

    def test_messages_sends_a_system_message_first(self):
        """The original failure: a system message placed after the user turn."""
        FakeBackend.received.clear()
        http_json(self.base() + "/v1/messages", {
            "model": "claude-model",
            "max_tokens": 32,
            "system": "be brief",
            "messages": [{"role": "user", "content": "hello"}],
        })
        sent = FakeBackend.received[-1]["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual(sent[0]["content"], "be brief")

    def test_messages_rejects_an_unknown_model_when_strict(self):
        strict = from_mapping({
            "proxy": {"host": "127.0.0.1", "port": free_port()},
            "backend": {"url": "http://127.0.0.1:%d/v1" % self.backend_port,
                        "health_path": "/models", "idle_seconds": 0},
            "models": {"default": "real-model", "strict": True},
        })
        with StrictProxy(strict) as base:
            status, body = http_json(base + "/v1/messages", {
                "model": "not-a-model", "max_tokens": 8, "messages": [],
            })
        self.assertEqual(status, 400)
        self.assertIn("error", body)

    # -- misc --------------------------------------------------------------

    def test_health_is_always_ok(self):
        status, body = http_json(self.base() + "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_unknown_route_is_not_invented(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(self.base() + "/v1/does-not-exist", timeout=5)
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()


if __name__ == "__main__":
    unittest.main()
