"""Client for an OpenAI-compatible backend.

Nothing here knows about llama.cpp, vLLM, Ollama or LM Studio: the contract is
/v1/chat/completions, /v1/models and an optional /models/unload. Anything that
honours those three works.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request


class BackendError(Exception):
    """The backend refused the request or could not be reached."""

    def __init__(self, message, status=502, body=None):
        super().__init__(message)
        self.status = status
        self.body = body


class Backend:
    def __init__(self, url, api_key="", timeout=1800.0):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("backend url must be http or https")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.prefix = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def __repr__(self):
        return "Backend(%s://%s:%d%s)" % (self.scheme, self.host, self.port, self.prefix)

    @property
    def base_url(self):
        return "%s://%s:%d%s" % (self.scheme, self.host, self.port, self.prefix)

    def _connection(self, timeout=None):
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=timeout or self.timeout,
                context=ssl.create_default_context())
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)

    def _path(self, path):
        return self.prefix + path

    def _headers(self, body=False):
        headers = {"Accept": "application/json"}
        if body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def _open(self, method, path, body=None, timeout=None):
        payload = json.dumps(body).encode() if body is not None else None
        connection = self._connection(timeout)
        try:
            connection.request(method, self._path(path), body=payload,
                               headers=self._headers(body is not None))
            return connection, connection.getresponse()
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            raise BackendError("backend unavailable: %s" % error) from None

    def _read_json(self, response, connection):
        try:
            raw = response.read()
        finally:
            connection.close()
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise BackendError("backend returned a non-JSON body", 502, raw) from None

    def health(self, path="/health", timeout=2.0):
        connection = self._connection(timeout)
        try:
            connection.request("GET", self._path(path), headers={"Accept": "*/*"})
            response = connection.getresponse()
            response.read()
            return response.status < 500
        except (OSError, http.client.HTTPException):
            return False
        finally:
            connection.close()

    def models(self, timeout=5.0):
        connection, response = self._open("GET", "/models", timeout=timeout)
        if response.status >= 400:
            connection.close()
            raise BackendError("backend listed no models", response.status)
        return self._read_json(response, connection)

    def unload(self, model=None):
        body = {"model": model} if model else {}
        try:
            connection, response = self._open("POST", "/models/unload", body, timeout=30)
        except BackendError:
            return False
        try:
            response.read()
            return response.status < 400
        finally:
            connection.close()

    def chat(self, body):
        """One non-streaming completion. Returns the decoded JSON object."""
        connection, response = self._open("POST", "/chat/completions", body)
        if response.status >= 400:
            raw = response.read()
            connection.close()
            raise BackendError(
                _upstream_message(raw) or "backend returned %d" % response.status,
                response.status, raw)
        return self._read_json(response, connection)

    def stream_chat(self, body):
        """Yield decoded SSE objects from a streaming completion."""
        body = dict(body)
        body["stream"] = True
        connection, response = self._open("POST", "/chat/completions", body)
        if response.status >= 400:
            raw = response.read()
            connection.close()
            raise BackendError(
                _upstream_message(raw) or "backend returned %d" % response.status,
                response.status, raw)
        try:
            while True:
                line = response.readline()
                if not line:
                    break
                line = line.strip()
                if not line or line.startswith(b":"):
                    continue
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    chunk = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if isinstance(chunk, dict) and chunk.get("error"):
                    raise BackendError(str(chunk["error"].get("message", chunk["error"])))
                yield chunk
        finally:
            connection.close()


def _upstream_message(raw):
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw.decode("utf-8", "replace")[:400]
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return error.get("message")
        if isinstance(error, str):
            return error
        if data.get("message"):
            return str(data["message"])
    return raw.decode("utf-8", "replace")[:400]


def probe(url, timeout=1.0):
    """True when something accepts TCP connections at url's host and port."""
    parsed = urllib.parse.urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname or "127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def fetch(url, headers=None, timeout=5.0):
    """Small GET helper for the health endpoint used during startup."""
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except (urllib.error.URLError, OSError):
        return 0, b""
