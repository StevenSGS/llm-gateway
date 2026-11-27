"""Translator unit tests. No network, no backend, no GPU."""

import json
import unittest

from llmgw.translate import anthropic, responses


class ResponsesToChatTest(unittest.TestCase):
    def test_simple_user_message(self):
        body = responses.responses_to_chat({
            "model": "local-model",
            "input": "hello",
        })
        self.assertEqual(body["model"], "local-model")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])

    def test_instructions_become_system_message(self):
        body = responses.responses_to_chat({
            "model": "m",
            "instructions": "be terse",
            "input": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(body["messages"][0], {"role": "system", "content": "be terse"})
        self.assertEqual(body["messages"][1]["role"], "user")

    def test_developer_items_merge_into_one_leading_system_message(self):
        # The case that started this project: several developer items, one of
        # them never at position zero, rejected by strict chat templates.
        body = responses.responses_to_chat({
            "model": "m",
            "input": [
                {"role": "developer", "content": [{"type": "input_text", "text": "base"}]},
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"role": "developer", "content": [{"type": "input_text", "text": "skills"}]},
            ],
        })
        roles = [message["role"] for message in body["messages"]]
        self.assertEqual(roles, ["system", "user"])
        self.assertIn("base", body["messages"][0]["content"])
        self.assertIn("skills", body["messages"][0]["content"])

    def test_system_and_developer_are_merged_once(self):
        body = responses.responses_to_chat({
            "model": "m",
            "instructions": "top",
            "input": [{"role": "system", "content": "second"}],
        })
        systems = [m for m in body["messages"] if m["role"] == "system"]
        self.assertEqual(len(systems), 1)
        self.assertEqual(systems[0]["content"], "top\n\nsecond")

    def test_model_alias_is_resolved(self):
        body = responses.responses_to_chat(
            {"model": "alias", "input": "hi"}, model_map={"alias": "real"})
        self.assertEqual(body["model"], "real")

    def test_unmapped_model_is_kept_verbatim(self):
        body = responses.responses_to_chat(
            {"model": "unknown-model", "input": "hi"}, model_map={"alias": "real"})
        self.assertEqual(body["model"], "unknown-model")

    def test_missing_model_falls_back_to_default(self):
        body = responses.responses_to_chat({"input": "hi"}, default_model="fallback")
        self.assertEqual(body["model"], "fallback")

    def test_function_call_items_become_tool_messages(self):
        body = responses.responses_to_chat({
            "model": "m",
            "input": [
                {"role": "user", "content": "list files"},
                {"type": "function_call", "call_id": "c1", "name": "ls", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
            ],
        })
        assistant = body["messages"][1]
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "ls")
        self.assertIsNone(assistant["content"])
        tool = body["messages"][2]
        self.assertEqual(tool["role"], "tool")
        self.assertEqual(tool["tool_call_id"], "c1")
        self.assertEqual(tool["content"], "a.txt")

    def test_reasoning_items_are_dropped(self):
        body = responses.responses_to_chat({
            "model": "m",
            "input": [
                {"type": "reasoning", "summary": []},
                {"role": "user", "content": "hi"},
            ],
        })
        self.assertEqual(len(body["messages"]), 1)

    def test_function_tools_are_converted(self):
        body = responses.responses_to_chat({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "ls", "parameters": {"type": "object"}},
                      {"type": "web_search"}],
        })
        self.assertEqual(len(body["tools"]), 1)
        self.assertEqual(body["tools"][0]["function"]["name"], "ls")

    def test_max_output_tokens_maps_to_max_tokens(self):
        body = responses.responses_to_chat({"model": "m", "input": "hi",
                                            "max_output_tokens": 42})
        self.assertEqual(body["max_tokens"], 42)

    def test_invalid_payload_raises(self):
        with self.assertRaises(ValueError):
            responses.responses_to_chat("not an object")
        with self.assertRaises(ValueError):
            responses.responses_to_chat({"model": "m", "input": 5})


class ChatToResponsesTest(unittest.TestCase):
    def test_text_answer(self):
        out = responses.chat_to_responses({
            "model": "real",
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        }, requested_model="alias")
        self.assertEqual(out["model"], "alias")
        self.assertEqual(out["status"], "completed")
        self.assertEqual(out["output"][0]["content"][0]["text"], "hello")
        self.assertEqual(out["usage"]["input_tokens"], 3)

    def test_tool_call_answer(self):
        out = responses.chat_to_responses({
            "choices": [{
                "message": {"content": None, "tool_calls": [
                    {"id": "c1", "function": {"name": "ls", "arguments": '{"p":"/"}'}}]},
                "finish_reason": "tool_calls",
            }],
        })
        item = out["output"][0]
        self.assertEqual(item["type"], "function_call")
        self.assertEqual(item["call_id"], "c1")
        self.assertEqual(json.loads(item["arguments"]), {"p": "/"})

    def test_length_finish_reason_is_incomplete(self):
        out = responses.chat_to_responses({
            "choices": [{"message": {"content": "x"}, "finish_reason": "length"}]})
        self.assertEqual(out["status"], "incomplete")

    def test_reasoning_content_becomes_reasoning_item(self):
        out = responses.chat_to_responses({
            "choices": [{"message": {"content": "a", "reasoning_content": "why"}}]})
        self.assertEqual(out["output"][0]["type"], "reasoning")

    def test_invalid_upstream_raises(self):
        with self.assertRaises(ValueError):
            responses.chat_to_responses([])


class ResponsesStreamTest(unittest.TestCase):
    def test_created_events_come_first(self):
        stream = responses.ResponsesStream("alias")
        events = stream.start()
        self.assertEqual([name for name, _ in events],
                         ["response.created", "response.in_progress"])

    def test_text_delta_is_relayed(self):
        stream = responses.ResponsesStream("alias")
        stream.start()
        events = stream.feed({"choices": [{"delta": {"content": "he"}}]})
        self.assertEqual(events[0][0], "response.output_text.delta")
        self.assertEqual(events[0][1]["delta"], "he")

    def test_tool_call_deltas_accumulate(self):
        stream = responses.ResponsesStream("alias")
        stream.start()
        stream.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "ls", "arguments": '{"p"'}}]}}]})
        stream.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": ':"/"}'}}]}}]})
        name, data = stream.finish_events({})[0]
        self.assertEqual(name, "response.completed")
        call = data["response"]["output"][0]
        self.assertEqual(call["name"], "ls")
        self.assertEqual(json.loads(call["arguments"]), {"p": "/"})

    def test_finish_reports_usage(self):
        stream = responses.ResponsesStream("alias")
        stream.start()
        stream.feed({"choices": [{"delta": {"content": "abcd"}}]})
        _, data = stream.finish_events({"prompt_tokens": 1, "completion_tokens": 2})[0]
        self.assertEqual(data["response"]["usage"]["output_tokens"], 2)


class AnthropicMessagesToChatTest(unittest.TestCase):
    def test_simple_message(self):
        body = anthropic.messages_to_chat({
            "model": "alias",
            "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(body["model"], "alias")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])

    def test_system_and_user(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "system": "be terse",
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(body["messages"][0], {"role": "system", "content": "be terse"})
        self.assertEqual(body["messages"][1]["role"], "user")

    def test_system_blocks_are_flattened(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "system": [{"type": "text", "text": "one"},
                       {"type": "text", "text": "two"}],
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(body["messages"][0]["content"], "one\ntwo")

    def test_system_is_always_first_after_tool_turns(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "system": "head",
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "ls", "input": {"p": "/"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "a.txt"}]},
            ],
        })
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][2]["tool_calls"][0]["id"], "t1")
        self.assertEqual(body["messages"][3]["role"], "tool")

    def test_tool_result_comes_before_user_text(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "and now?"},
                    {"type": "tool_result", "tool_use_id": "t1", "content": "done"},
                ],
            }],
        })
        roles = [message["role"] for message in body["messages"]]
        self.assertEqual(roles, ["tool", "user"])

    def test_tool_use_arguments_are_json(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "read",
                 "input": {"path": "/etc/hosts"}}]}],
        })
        call = body["messages"][0]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "/etc/hosts"})
        self.assertIsNone(body["messages"][0]["content"])

    def test_thinking_blocks_are_not_flattened_into_the_answer(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "secret reasoning"},
                {"type": "text", "text": "visible"}]}],
        })
        self.assertEqual(body["messages"][0]["content"], "visible")

    def test_tool_definitions_use_input_schema(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "ls", "description": "list",
                       "input_schema": {"type": "object", "properties": {}}}],
        })
        tool = body["tools"][0]["function"]
        self.assertEqual(tool["name"], "ls")
        self.assertEqual(tool["parameters"]["type"], "object")
        self.assertEqual(body["tool_choice"], "auto")

    def test_tool_choice_any_becomes_required(self):
        body = anthropic.messages_to_chat({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "ls", "input_schema": {}}],
            "tool_choice": {"type": "any"},
        })
        self.assertEqual(body["tool_choice"], "required")

    def test_model_alias_is_resolved(self):
        body = anthropic.messages_to_chat(
            {"model": "alias", "messages": []}, model_map={"alias": "real"})
        self.assertEqual(body["model"], "real")

    def test_unmapped_model_is_kept(self):
        body = anthropic.messages_to_chat(
            {"model": "other", "messages": []}, model_map={"alias": "real"})
        self.assertEqual(body["model"], "other")

    def test_invalid_payload_raises(self):
        with self.assertRaises(ValueError):
            anthropic.messages_to_chat({"model": "m", "messages": "not a list"})


class ChatToMessageTest(unittest.TestCase):
    def test_text_answer(self):
        out = anthropic.chat_to_message({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 4},
        }, requested_model="alias")
        self.assertEqual(out["model"], "alias")
        self.assertEqual(out["content"][0]["type"], "text")
        self.assertEqual(out["stop_reason"], "end_turn")
        self.assertEqual(out["usage"]["input_tokens"], 2)

    def test_tool_call_becomes_tool_use(self):
        out = anthropic.chat_to_message({
            "choices": [{
                "message": {"content": "", "tool_calls": [
                    {"id": "t1", "function": {"name": "ls", "arguments": '{"p":"/"}'}}]},
                "finish_reason": "tool_calls",
            }],
        })
        block = out["content"][0]
        self.assertEqual(block["type"], "tool_use")
        self.assertEqual(block["input"], {"p": "/"})
        self.assertEqual(out["stop_reason"], "tool_use")

    def test_broken_tool_arguments_do_not_crash(self):
        out = anthropic.chat_to_message({
            "choices": [{"message": {"tool_calls": [
                {"id": "t1", "function": {"name": "ls", "arguments": "{broken"}}]}}]})
        self.assertEqual(out["content"][0]["input"], {"raw": "{broken"})

    def test_reasoning_becomes_thinking_block(self):
        out = anthropic.chat_to_message({
            "choices": [{"message": {"content": "a", "reasoning_content": "why"}}]})
        self.assertEqual(out["content"][0]["type"], "thinking")

    def test_length_finish_reason(self):
        out = anthropic.chat_to_message({
            "choices": [{"message": {"content": "x"}, "finish_reason": "length"}]})
        self.assertEqual(out["stop_reason"], "max_tokens")

    def test_empty_answer_still_has_a_block(self):
        out = anthropic.chat_to_message({"choices": [{"message": {}}]})
        self.assertEqual(out["content"], [{"type": "text", "text": ""}])

    def test_invalid_upstream_raises(self):
        with self.assertRaises(ValueError):
            anthropic.chat_to_message("nope")


class MessageStreamTest(unittest.TestCase):
    def test_message_start_opens_the_stream(self):
        stream = anthropic.MessageStream("alias")
        events = stream.start()
        self.assertEqual(events[0][0], "message_start")
        self.assertEqual(events[0][1]["message"]["model"], "alias")

    def test_text_delta_opens_a_text_block(self):
        stream = anthropic.MessageStream("alias")
        events = stream.feed({"choices": [{"delta": {"content": "he"}}]})
        names = [name for name, _ in events]
        self.assertIn("content_block_start", names)
        self.assertIn("content_block_delta", names)
        delta = events[-1][1]
        self.assertEqual(delta["delta"]["type"], "text_delta")

    def test_tool_call_delta_opens_a_tool_use_block(self):
        stream = anthropic.MessageStream("alias")
        stream.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "t1", "function": {"name": "ls", "arguments": "{"}}]}}]})
        name, data = stream.finish_events({})[1]
        self.assertEqual(name, "message_delta")
        self.assertEqual(data["delta"]["stop_reason"], "end_turn")
        self.assertEqual(stream.blocks[0]["type"], "tool_use")

    def test_finish_closes_the_open_block_and_reports_usage(self):
        stream = anthropic.MessageStream("alias")
        stream.start()
        stream.feed({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]})
        names = [name for name, _ in stream.finish_events({"completion_tokens": 7})]
        self.assertEqual(names, ["content_block_stop", "message_delta", "message_stop"])
        delta = stream.finish_events({"completion_tokens": 7})[-2][1]
        self.assertEqual(delta["usage"]["output_tokens"], 7)

    def test_longest_finish_reason_wins(self):
        stream = anthropic.MessageStream("alias")
        stream.feed({"choices": [{"delta": {}, "finish_reason": "length"}]})
        _, data = stream.finish_events({})[-2]
        self.assertEqual(data["delta"]["stop_reason"], "max_tokens")


class CountTokensTest(unittest.TestCase):
    def test_estimate_is_positive(self):
        self.assertGreaterEqual(anthropic.count_tokens({"messages": []})["input_tokens"], 1)

    def test_longer_text_estimates_more(self):
        short = anthropic.count_tokens({"messages": [{"role": "user", "content": "a"}]})
        long = anthropic.count_tokens(
            {"messages": [{"role": "user", "content": "a" * 400}]})
        self.assertGreater(long["input_tokens"], short["input_tokens"])

    def test_system_counts(self):
        without = anthropic.count_tokens({"messages": []})
        with_system = anthropic.count_tokens({"system": "x" * 400, "messages": []})
        self.assertGreater(with_system["input_tokens"], without["input_tokens"])


if __name__ == "__main__":
    unittest.main()
