"""Translation between the OpenAI Responses API and Chat Completions.

Codex speaks /v1/responses. Local servers speak /v1/chat/completions. The two
differ in three places that matter: the conversation is a flat list of typed
items instead of role messages, tool calls are top level objects instead of
nested under a message, and system prompts arrive as `instructions` or as
scattered `developer` items.

The last one is the reason this module exists. Chat templates that only allow a
single system message at position zero reject the request with "System message
must be at the beginning" as soon as a client sends developer items out of
order. Every system and developer text is therefore collected and merged into
one leading message.
"""

from __future__ import annotations

import json
import time
import uuid

TEXT_PARTS = {"input_text", "output_text", "text", "summary_text"}
IMAGE_PARTS = {"input_image", "image_url"}


def _uid(prefix="msg"):
    return "%s_%s" % (prefix, uuid.uuid4().hex[:24])


def _text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(part)
            continue
        if not isinstance(part, dict):
            continue
        if part.get("type") in TEXT_PARTS:
            out.append(part.get("text") or "")
        elif part.get("type") in IMAGE_PARTS:
            url = part.get("image_url") or part.get("url") or ""
            if isinstance(url, dict):
                url = url.get("url", "")
            if url:
                out.append("[image: %s]" % url)
    return "\n".join(chunk for chunk in out if chunk)


def _content_parts(content):
    """Chat content for an item, as a string or a list of parts when images exist."""
    if isinstance(content, str) or content is None:
        return content or ""
    parts = []
    images = False
    for part in content if isinstance(content, list) else [content]:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in TEXT_PARTS:
            parts.append({"type": "text", "text": part.get("text") or ""})
        elif kind in IMAGE_PARTS:
            url = part.get("image_url") or part.get("url") or ""
            if isinstance(url, dict):
                url = url.get("url", "")
            parts.append({"type": "image_url", "image_url": {"url": url}})
            images = True
    if not images:
        return "\n".join(part["text"] for part in parts if part["type"] == "text")
    return parts


def _finish_reason_to_status(reason):
    if reason == "length":
        return "incomplete"
    return "completed"


def responses_to_chat(payload, model_map=None, default_model="local-model"):
    """Build a /v1/chat/completions body from a /v1/responses body."""
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")

    model_map = model_map or {}
    requested = payload.get("model") or default_model
    model = model_map.get(requested, requested)

    system_parts = []
    instructions = payload.get("instructions")
    if instructions:
        system_parts.append(_text_of(instructions))

    messages = []
    items = payload.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list):
        raise ValueError("input must be a string or a list of items")

    for item in items:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue

        kind = item.get("type")
        if kind == "reasoning":
            continue
        if kind in ("function_call", "custom_tool_call"):
            call = {
                "id": item.get("call_id") or item.get("id") or _uid("call"),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments") or item.get("input") or "{}",
                },
            }
            messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            continue
        if kind in ("function_call_output", "custom_tool_call_output"):
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id") or "",
                "content": _text_of(item.get("output")),
            })
            continue

        role = item.get("role")
        if role in ("system", "developer"):
            text = _text_of(item.get("content"))
            if text:
                system_parts.append(text)
            continue
        if role not in ("user", "assistant"):
            continue

        content = _content_parts(item.get("content"))
        message = {"role": role, "content": content}
        if role == "assistant":
            calls = []
            for call in item.get("tool_calls") or []:
                function = call.get("function") or {}
                calls.append({
                    "id": call.get("id") or _uid("call"),
                    "type": "function",
                    "function": {
                        "name": function.get("name", ""),
                        "arguments": function.get("arguments") or "{}",
                    },
                })
            if calls:
                message["tool_calls"] = calls
                if not content:
                    message["content"] = None
        messages.append(message)

    if system_parts:
        merged = "\n\n".join(part for part in system_parts if part)
        messages.insert(0, {"role": "system", "content": merged})

    body = {"model": model, "messages": messages}
    if payload.get("max_output_tokens"):
        body["max_tokens"] = payload["max_output_tokens"]
    if payload.get("temperature") is not None:
        body["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        body["top_p"] = payload["top_p"]
    if payload.get("stream"):
        body["stream"] = True

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        converted = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") != "function" or "name" not in tool:
                continue
            function = {"name": tool["name"]}
            if tool.get("description"):
                function["description"] = tool["description"]
            function["parameters"] = tool.get("parameters") or {"type": "object", "properties": {}}
            converted.append({"type": "function", "function": function})
        if converted:
            body["tools"] = converted
            choice = payload.get("tool_choice")
            if choice in ("auto", "required", "none"):
                body["tool_choice"] = choice
            elif isinstance(choice, dict) and choice.get("name"):
                body["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
    return body


def chat_to_responses(chat, requested_model=None, response_id=None):
    """Build a /v1/responses body from a /v1/chat/completions body."""
    if not isinstance(chat, dict):
        raise ValueError("upstream response must be a JSON object")
    choice = (chat.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish = choice.get("finish_reason") or "stop"

    output = []
    reasoning = message.get("reasoning_content")
    if reasoning:
        output.append({
            "type": "reasoning",
            "id": _uid("rs"),
            "summary": [{"type": "summary_text", "text": reasoning}],
        })

    text = message.get("content") or ""
    if text:
        output.append({
            "type": "message",
            "id": _uid("msg"),
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })

    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        output.append({
            "type": "function_call",
            "id": _uid("fc"),
            "call_id": call.get("id") or _uid("call"),
            "name": function.get("name", ""),
            "arguments": function.get("arguments") or "{}",
            "status": "completed",
        })

    usage = chat.get("usage") or {}
    return {
        "id": response_id or _uid("resp"),
        "object": "response",
        "created_at": int(chat.get("created") or time.time()),
        "status": _finish_reason_to_status(finish),
        "model": requested_model or chat.get("model", ""),
        "output": output,
        "output_text": text,
        "parallel_tool_calls": False,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
    }


class ResponsesStream:
    """Turns chat completion deltas into Responses API events."""

    def __init__(self, requested_model=None):
        self.model = requested_model or ""
        self.id = _uid("resp")
        self.created_at = int(time.time())
        self.text = []
        self.reasoning = []
        self.calls = {}
        self.order = []
        self.finish = "stop"

    def _envelope(self, status):
        return {
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": self.model,
            "output": [],
        }

    def start(self):
        return [
            ("response.created", {"type": "response.created", "response": self._envelope("in_progress")}),
            ("response.in_progress", {"type": "response.in_progress", "response": self._envelope("in_progress")}),
        ]

    def feed(self, chunk):
        events = []
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                self.finish = choice["finish_reason"]
            piece = delta.get("reasoning_content")
            if piece:
                self.reasoning.append(piece)
                events.append(("response.reasoning_summary_text.delta",
                               {"type": "response.reasoning_summary_text.delta",
                                "delta": piece, "output_index": 0, "summary_index": 0}))
            piece = delta.get("content")
            if piece:
                self.text.append(piece)
                events.append(("response.output_text.delta",
                               {"type": "response.output_text.delta", "delta": piece,
                                "output_index": 0, "content_index": 0}))
            for call in delta.get("tool_calls") or []:
                index = call.get("index", len(self.calls))
                entry = self.calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if call.get("id"):
                    entry["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    entry["name"] += function["name"]
                if function.get("arguments"):
                    entry["arguments"] += function["arguments"]
                    events.append(("response.function_call_arguments.delta",
                                   {"type": "response.function_call_arguments.delta",
                                    "delta": function["arguments"],
                                    "output_index": 0, "item_id": entry["id"]}))
        return events

    def finish_events(self, usage=None):
        text = "".join(self.text)
        output = []
        if self.reasoning:
            output.append({
                "type": "reasoning",
                "id": _uid("rs"),
                "summary": [{"type": "summary_text", "text": "".join(self.reasoning)}],
            })
        if text:
            output.append({
                "type": "message",
                "id": _uid("msg"),
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            })
        for index in sorted(self.calls):
            entry = self.calls[index]
            output.append({
                "type": "function_call",
                "id": _uid("fc"),
                "call_id": entry["id"] or _uid("call"),
                "name": entry["name"],
                "arguments": entry["arguments"] or "{}",
                "status": "completed",
            })
        usage = usage or {}
        final = self._envelope(_finish_reason_to_status(self.finish))
        final["output"] = output
        final["output_text"] = text
        final["usage"] = {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
        return [("response.completed", {"type": "response.completed", "response": final})]


def error_response(message, code="invalid_request_error"):
    return {"error": {"message": message, "type": code, "code": code}}


def parse_sse_line(line):
    """Return (event, data) for one SSE line, or None when it carries nothing."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    line = line.strip()
    if not line or line.startswith(":"):
        return None
    if line.startswith("data:"):
        payload = line[5:].strip()
        if payload == "[DONE]":
            return None
        try:
            return "data", json.loads(payload)
        except ValueError:
            return None
    return None
