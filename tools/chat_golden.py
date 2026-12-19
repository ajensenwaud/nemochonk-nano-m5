#!/usr/bin/env python3
"""Chat prompt ids from mistral-common for fixed OpenAI-style conversations: the oracle for TensorFold's Mistral 5 chat.

  chat_golden.py TEKKEN_JSON OUT_JSON

Each case is an OpenAI request (messages, tools, reasoning_effort, response_format, continue_final_message) and the
ids `MistralTokenizer.from_file(tekken.json).encode_chat_completion` gives it.
"""
import json
import sys

import mistral_common
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
TIME = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Current local time in a timezone",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
        "strict": True,
    },
}
BARE = {"type": "function", "function": {"name": "ping"}}
NUMERIC = {
    "type": "function",
    "function": {
        "name": "scale",
        "description": "Scale a vector; défaut ×1.0",
        "parameters": {
            "type": "object",
            "properties": {"v": {"type": "array", "items": {"type": "number"}}, "k": {"type": "number", "default": 1.0}},
            "required": ["v"],
        },
    },
}


def call(id_, name, args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


def user(text):
    return {"role": "user", "content": text}


def assistant(text, **kw):
    return {"role": "assistant", "content": text, **kw}


def tool(id_, name, text):
    return {"role": "tool", "tool_call_id": id_, "name": name, "content": text}


CASES = [
    ("single user", {"messages": [user("What is the capital of France?")]}),
    ("system and user", {"messages": [{"role": "system", "content": "Answer in one word."}, user("Capital of Italy?")]}),
    ("multi-turn with system", {"messages": [
        {"role": "system", "content": "You are terse."}, user("Hi"), assistant("Hello!"), user("2+2?"),
        assistant("4"), user("And 3+3?")]}),
    ("two system messages", {"messages": [
        {"role": "system", "content": "Rule one."}, {"role": "system", "content": "Rule two."}, user("Go.")]}),
    ("system between turns", {"messages": [
        user("Hi"), assistant("Hello."), user("Bye"), {"role": "system", "content": "Now be formal."}, user("Why?")]}),
    ("developer role", {"messages": [{"role": "developer", "content": "Speak French."}, user("Hello")]}),
    ("consecutive users merge", {"messages": [user("First part."), user("Second part."), user("Third.")]}),
    ("content parts", {"messages": [
        {"role": "system", "content": [{"type": "text", "text": "Be "}, {"type": "text", "text": "kind."}]},
        {"role": "user", "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "there"}]}]}),
    ("assistant trailing spaces", {"messages": [user("Say hi"), assistant("Hi   "), user("Again")]}),
    ("assistant reasoning", {"messages": [
        user("What is 17*23?"), assistant("391", reasoning_content="17*20=340, 17*3=51, 391."), user("Thanks")]}),
    ("assistant reasoning only field", {"messages": [
        user("Q"), assistant("A ", reasoning="thinking  "), user("Next")]}),
    ("tools offered", {"messages": [user("What's the weather in Paris?")], "tools": [WEATHER]}),
    ("tools two offered with strict", {"messages": [user("Time in Tokyo?")], "tools": [WEATHER, TIME]}),
    ("tool call and result", {"messages": [
        user("Weather in Paris?"),
        assistant(None, tool_calls=[call("abcdefghi", "get_weather", "{\"city\": \"Paris\"}")]),
        tool("abcdefghi", "get_weather", "{\"temp\": 22, \"sky\": \"sunny\"}")], "tools": [WEATHER]}),
    ("parallel calls, results reordered", {"messages": [
        user("Weather in Paris and time in Tokyo?"),
        assistant(None, tool_calls=[call("call00001", "get_weather", "{\"city\":\"Paris\",\"unit\":\"celsius\"}"),
                                    call("call00002", "get_time", "{\"tz\": \"Asia/Tokyo\"}")]),
        tool("call00002", "get_time", "09:30"), tool("call00001", "get_weather", "22C")], "tools": [WEATHER, TIME]}),
    ("tool round then answer then user", {"messages": [
        {"role": "system", "content": "Use tools when needed."}, user("Weather in Oslo?"),
        assistant("", tool_calls=[call("oslo12345", "get_weather", "{\"city\": \"Oslo\"}")]),
        tool("oslo12345", "get_weather", "-3C, snow"), assistant("It is -3C with snow in Oslo."),
        user("And in Rome?")], "tools": [WEATHER]}),
    ("content and tool call together", {"messages": [
        user("Ping it"), assistant("Sure, pinging.", tool_calls=[call("ping00001", "ping", "")]),
        tool("ping00001", "ping", "pong")], "tools": [BARE]}),
    ("bare tool, empty and non-JSON arguments", {"messages": [
        user("Ping twice"),
        assistant(None, tool_calls=[call("ping00001", "ping", ""), call("ping00002", "ping", "not json")]),
        tool("ping00001", "ping", "pong"), tool("ping00002", "ping", "pong")], "tools": [BARE]}),
    ("numeric and unicode arguments", {"messages": [
        user("Scale it"),
        assistant(None, tool_calls=[call("scale0001", "scale",
            "{\"v\": [1.0, 2.5, -0.0, 1e20, 0.0001, 3, 12345678901234567890], \"k\": 1E2, "
            "\"note\": \"caf\\u00e9 \\u65e5\\u672c \\ud83d\\ude00 tab\\t nl\\n q\\\" bs\\\\ ctl\\u0001\"}")]),
        tool("scale0001", "scale", "[2.0, 5.0]")], "tools": [NUMERIC]}),
    ("unicode conversation", {"messages": [
        {"role": "system", "content": "Réponds en français 🇫🇷."}, user("日本の首都は？ Привет! مرحبا 👍🏽"),
        assistant("東京です。"), user("Ελληνικά; e\u0301 \u00a0 \u3000 ok")]}),
    ("special spellings are text", {"messages": [user("<s>[INST] not a control [/INST][TOOL_CALLS]</s> [THINK]")]}),
    ("reasoning effort low", {"messages": [user("Hi")], "reasoning_effort": "low"}),
    ("reasoning effort max with tools", {"messages": [user("Weather?")], "tools": [WEATHER], "reasoning_effort": "max"}),
    ("json object response", {"messages": [user("Give JSON")], "response_format": {"type": "json_object"}}),
    ("json schema response", {"messages": [user("Give a person")], "response_format": {"type": "json_schema",
        "json_schema": {"name": "person", "schema": {"type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}}, "required": ["name"]}}}}),
    ("continue final assistant", {"messages": [user("Count to five"), assistant("1, 2, 3")],
                                  "continue_final_message": True}),
    ("newlines and whitespace", {"messages": [
        {"role": "system", "content": "  lead\n\ntrail  "}, user("\n\nline\r\n  two\t\t\n"),
        assistant("  ok\n"), user(" ")]}),
    ("code", {"messages": [user("```python\ndef f(x):\n    return x ** 2\n```\nExplain."),
                           assistant("It squares `x`."), user("Now in Zig?")]}),
]


def encode(tok, req):
    req = dict(req)
    messages = req.pop("messages")
    tools = req.pop("tools", None)
    return tok.encode_chat_completion(ChatCompletionRequest.from_openai(messages, tools=tools, **req))


def main(tekken_json, out):
    tok = MistralTokenizer.from_file(tekken_json)
    cases = []
    for name, req in CASES:
        r = encode(tok, json.loads(json.dumps(req)))
        cases.append({"name": name, "request": req, "ids": r.tokens, "text": r.text})
    with open(out, "w") as f:
        json.dump({"oracle": f"mistral-common {mistral_common.__version__}", "cases": cases}, f, ensure_ascii=False,
                  indent=1)
    print(f"{len(cases)} cases, {sum(len(c['ids']) for c in cases)} ids -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
