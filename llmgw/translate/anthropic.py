"""Translation between the Anthropic Messages API and Chat Completions.

Claude Code speaks /v1/messages. Local servers speak /v1/chat/completions. The
shapes are close but the ordering rules are not: Anthropic keeps tool results
inside a user turn, mixes text and tool_use in one assistant turn, and carries
reasoning as `thinking` blocks. Chat templates want system text first and each
tool result as its own `tool` message before any user text.

The system text is collected into one leading message for the same reason as in
the Responses translator: several chat templates reject a system message that
appears anywhere but position zero.
"""

from __future__ import annotations

import json
import time
import uuid

STOP_REASONS = {
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "stop": "end_turn",
}


def _uid(prefix):
    return "%s_%s" % (prefix, uuid.uuid4().hex[:24])


def _blocks_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for block in content if isinstance(content, list) else [content]:
        if isinstance(block, str):
            out.append(block)
            continue
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            out.append(block.get("text") or "")
        elif kind == "tool_result":
            out.append(_blocks_text(block.get("content")))
        elif kind == "image" and block.get("source", {}).get("type") == "url":
            out.append("[image: %s]" % block["source"].get("url", ""))
    return "\n".join(chunk for chunk in out if chunk)


def _system_text(system):
    if not system:
        return ""
    if isinstance(system, str):
        return system
    return "\n".join(
        block.get("text") or ""
        for block in system
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _image_parts(content):
    parts = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict) or block.get("type") != "image":
            continue
        source = block.get("source") or {}
        if source.get("type") == "base64" and source.get("data"):
            url = "data:%s;base64,%s" % (source.get("media_type", "image/png"), source["data"])
        else:
            url = source.get("url") or ""
        if url:
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def messages_to_chat(payload, model_map=None, default_model="local-model",
                     temperature=None, top_p=None, max_tokens=8192):
    """Build a /v1/chat/completions body from a /v1/messages body."""
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    messages_in = payload.get("messages")
    if messages_in is None:
        messages_in = []
    if not isinstance(messages_in, list):
        raise ValueError("messages must be a list")

    model_map = model_map or {}
    requested = payload.get("model") or default_model
    model = model_map.get(requested, requested)

    messages = []
    system = _system_text(payload.get("system"))
    if system:
        messages.append({"role": "system", "content": system})

    for message in messages_in:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")

        if role == "user":
            if isinstance(content, str):
                messages.append({"role": "user", "content": content})
                continue
            if not isinstance(content, list):
                messages.append({"role": "user", "content": ""})
                continue
            # Tool results must precede the user text of the same turn: a chat
            # template refuses a `tool` message that follows a plain user one.
            tool_messages = []
            text_parts = []
            for block in content:
                if not isinstance(block, dict):
                    text_parts.append(str(block))
                    continue
                kind = block.get("type")
                if kind == "tool_result":
                    tool_messages.append({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id") or "",
                        "content": _blocks_text(block.get("content")),
                    })
                elif kind == "text":
                    text_parts.append(block.get("text") or "")
                elif kind == "image":
                    continue
                else:
                    text = _blocks_text(block)
                    if text:
                        text_parts.append(text)
            messages.extend(tool_messages)
            images = _image_parts(content)
            text = "\n".join(part for part in text_parts if part)
            if images:
                parts = [{"type": "text", "text": text}] if text else []
                messages.append({"role": "user", "content": parts + images})
            elif text or not tool_messages:
                messages.append({"role": "user", "content": text})
            continue

        if role == "assistant":
            if isinstance(content, str):
                messages.append({"role": "assistant", "content": content})
                continue
            text_parts = []
            tool_calls = []
            for block in content or []:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text":
                    text_parts.append(block.get("text") or "")
                elif kind == "tool_use":
                    tool_calls.append({
                        "id": block.get("id") or _uid("call"),
                        "type": "function",
                        "function": {
                            "name": block.get("name") or "",
                            "arguments": json.dumps(block.get("input") or {}),
                        },
                    })
                # `thinking` and `redacted_thinking` have no chat equivalent and
                # are dropped rather than flattened into the visible answer.
            text = "\n".join(part for part in text_parts if part)
            message = {"role": "assistant", "content": text}
            if tool_calls:
                message["tool_calls"] = tool_calls
                if not text:
                    message["content"] = None
            messages.append(message)
            continue

        if role == "system":
            text = _blocks_text(content)
            if text:
                messages.append({"role": "system", "content": text})

    body = {
        "model": model,
        "messages": messages,
        "max_tokens": payload.get("max_tokens") or max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        converted = []
        for tool in tools:
            if not isinstance(tool, dict) or "name" not in tool:
                continue
            if tool.get("type") not in (None, "custom", "tool"):
                continue
            function = {"name": tool["name"]}
            if tool.get("description"):
                function["description"] = tool["description"]
            function["parameters"] = tool.get("input_schema") or {
                "type": "object", "properties": {}
            }
            converted.append({"type": "function", "function": function})
        if converted:
            body["tools"] = converted
            choice = payload.get("tool_choice")
            body["tool_choice"] = "auto"
            if isinstance(choice, dict):
                kind = choice.get("type")
                if kind == "any":
                    body["tool_choice"] = "required"
                elif kind == "auto":
                    body["tool_choice"] = "auto"
                elif kind == "none":
                    body["tool_choice"] = "none"
                elif kind == "tool" and choice.get("name"):
                    body["tool_choice"] = {
                        "type": "function", "function": {"name": choice["name"]}
                    }
    return body


def chat_to_message(chat, requested_model=None, message_id=None):
    """Build a /v1/messages body from a /v1/chat/completions body."""
    if not isinstance(chat, dict):
        raise ValueError("upstream response must be a JSON object")
    choice = (chat.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish = choice.get("finish_reason") or "stop"
    usage = chat.get("usage") or {}

    blocks = []
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning, "signature": ""})

    text = message.get("content") or ""
    if isinstance(text, list):
        text = _blocks_text(text)
    if text:
        blocks.append({"type": "text", "text": text})

    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments") or "{}"
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except ValueError:
            arguments = {"raw": raw}
        blocks.append({
            "type": "tool_use",
            "id": call.get("id") or _uid("toolu"),
            "name": function.get("name") or "",
            "input": arguments,
        })

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    return {
        "id": message_id or _uid("msg"),
        "type": "message",
        "role": "assistant",
        "content": blocks,
        "model": requested_model or chat.get("model", ""),
        "stop_reason": STOP_REASONS.get(finish, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


class MessageStream:
    """Turns chat completion deltas into Anthropic streaming events."""

    def __init__(self, requested_model=None, message_id=None):
        self.id = message_id or _uid("msg")
        self.model = requested_model or ""
        self.blocks = []
        self.open = None
        self.finish = "stop"
        self.open_tools = {}
        self.started = False

    def _event(self, name, data):
        return (name, data)

    def start(self):
        self.started = True
        return [self._event("message_start", {
            "type": "message_start",
            "message": {
                "id": self.id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        })]

    def _noop(self):
        # The API requires one ping while the model is still loading.
        return [self._event("ping", {"type": "ping"})]

    def _open_block(self, kind, extra=None):
        index = len(self.blocks)
        block = {"type": kind}
        if extra:
            block.update(extra)
        self.blocks.append(block)
        if self.open is not None:
            events = [self._event("content_block_stop", {
                "type": "content_block_stop", "index": self.open})]
        else:
            events = []
        self.open = index
        events.append(self._event("content_block_start", {
            "type": "content_block_start", "index": index, "content_block": block}))
        return events

    def feed(self, chunk):
        events = []
        if not self.started:
            events.extend(self.start())
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                self.finish = choice["finish_reason"]

            reasoning = delta.get("reasoning_content")
            if reasoning:
                if self.open is None or self.blocks[self.open]["type"] != "thinking":
                    events.extend(self._open_block("thinking", {"thinking": ""}))
                events.append(self._event("content_block_delta", {
                    "type": "content_block_delta", "index": self.open,
                    "delta": {"type": "thinking_delta", "thinking": reasoning}}))

            piece = delta.get("content")
            if piece:
                if self.open is None or self.blocks[self.open]["type"] != "text":
                    events.extend(self._open_block("text", {"text": ""}))
                events.append(self._event("content_block_delta", {
                    "type": "content_block_delta", "index": self.open,
                    "delta": {"type": "text_delta", "text": piece}}))

            for call in delta.get("tool_calls") or []:
                slot = call.get("index", len(self.open_tools))
                if slot not in self.open_tools:
                    function = call.get("function") or {}
                    events.extend(self._open_block("tool_use", {
                        "id": call.get("id") or _uid("toolu"),
                        "name": function.get("name") or "",
                        "input": {},
                    }))
                    self.open_tools[slot] = self.open
                elif call.get("function", {}).get("name") and not self.blocks[self.open_tools[slot]]["name"]:
                    self.blocks[self.open_tools[slot]]["name"] = call["function"]["name"]
                arguments = (call.get("function") or {}).get("arguments")
                if arguments:
                    events.append(self._event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": self.open_tools[slot],
                        "delta": {"type": "input_json_delta", "partial_json": arguments},
                    }))
        return events

    def finish_events(self, usage=None):
        events = []
        if not self.started:
            events.extend(self.start())
        if self.open is not None:
            events.append(self._event("content_block_stop", {
                "type": "content_block_stop", "index": self.open}))
            self.open = None
        usage = usage or {}
        events.append(self._event("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": STOP_REASONS.get(self.finish, "end_turn"),
                      "stop_sequence": None},
            "usage": {"output_tokens": int(usage.get("completion_tokens") or 0)},
        }))
        events.append(self._event("message_stop", {"type": "message_stop"}))
        return events


def count_tokens(payload):
    """Rough token estimate for /v1/messages/count_tokens.

    Four characters per token is wrong on purpose: exactness would need the
    tokenizer, and clients only use the number to decide when to compact.
    """
    if isinstance(payload, dict):
        messages = payload.get("messages") or []
        text = json.dumps(messages, ensure_ascii=False)
        system = _system_text(payload.get("system"))
        if system:
            text = system + text
    else:
        text = str(payload or "")
    return {"input_tokens": max(1, len(text) // 4)}


def error_body(message, kind="api_error"):
    return {"type": "error", "error": {"type": kind, "message": message}}


def created_at():
    return int(time.time())
