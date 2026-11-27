#!/usr/bin/env python3
"""Núcleo de la demostración: backend OpenAI falso + proxy real.

Levanta los dos en hilos y deja que el script de la captura haga las peticiones
por HTTP, para que lo que se vea sea tráfico real y no una simulación.
"""
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from llmgw.config import from_mapping  # noqa: E402
from llmgw.proxy import Proxy  # noqa: E402
import asyncio  # noqa: E402

BACKEND_PORT = 18480
PROXY_PORT = 18477


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json({"object": "list", "data": [
            {"id": "demo-model"}, {"id": "demo-small"}]})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        self._json({
            "id": "chatcmpl-demo", "object": "chat.completion",
            "model": req.get("model", "?"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant",
                                     "content": "respuesta del backend para " + req.get("model", "?")}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        })


def main():
    backend = ThreadingHTTPServer(("127.0.0.1", BACKEND_PORT), Fake)
    threading.Thread(target=backend.serve_forever, daemon=True).start()

    config = from_mapping({
        "proxy": {"host": "127.0.0.1", "port": PROXY_PORT},
        "backend": {"url": "http://127.0.0.1:%d/v1" % BACKEND_PORT,
                    "health_path": "/v1/models", "idle_seconds": 0},
        "models": {"default": "demo-model",
                   "map": {"demo-codex": "demo-model", "demo-claude": "demo-small"}},
    })
    proxy = Proxy(config)
    loop = asyncio.new_event_loop()

    def serve():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(proxy.serve())

    threading.Thread(target=serve, daemon=True).start()
    time.sleep(1)

    cfg = Path("/tmp/opencode/lg-demo/config.toml")
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        "[proxy]\nhost = \"127.0.0.1\"\nport = %d\n\n"
        "[backend]\nurl = \"http://127.0.0.1:%d/v1\"\nhealth_path = \"/v1/models\"\nidle_seconds = 0\n\n"
        "[models]\ndefault = \"demo-model\"\nmap = { \"demo-codex\" = \"demo-model\", \"demo-claude\" = \"demo-small\" }\n"
        % (PROXY_PORT, BACKEND_PORT))

    print("READY")
    sys.stdout.flush()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
