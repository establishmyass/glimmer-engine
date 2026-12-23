"""Check stateless Responses requests, input counts and named SSE events."""

import argparse
import json

from api import call, server

PATH = "/v1/responses"


def stream(port, **payload):
    with call(port, PATH, dict(payload, stream=True), stream=True) as r:
        events = []
        name = None
        for line in r:
            if not line.strip() or line.startswith(b":"):
                continue
            if line.strip() == b"data: [DONE]":
                break
            if line.startswith(b"event: "):
                assert not name
                name = line[7:].strip().decode()
            else:
                assert line.startswith(b"data: ")
                obj = json.loads(line[6:])
                assert obj["type"] == name and obj["sequence_number"] == len(events)
                events.append(obj)
                name = None
        else:
            raise AssertionError("Missing end marker")
        assert [e["type"] for e in events[:2]] == ["response.created", "response.in_progress"]
        assert events[-1]["type"] in {"response.incomplete", "response.completed"}
        resp = events[-1]["response"]
        assert resp["output"] == [e["item"] for e in events if e["type"] == "response.output_item.done"]
        assert resp["id"] == events[0]["response"]["id"]
        assert resp["status"] == events[-1]["type"].split(".")[1]
        return resp, events


def check_inputs(port):
    request = {
        "model": "glimmer",
        "instructions": "Be concise.",
        "input": "What is the capital of France? Answer with the city name only.",
        "store": False,
        "reasoning": {"effort": "low"},
        "temperature": 0,
        "direct": True,
        "max_output_tokens": 60,
    }

    def count(data):
        reply = call(port, PATH + "/input_tokens", data)
        assert reply["object"] == "response.input_tokens"
        return reply["input_tokens"]

    prompt = count(request)
    structured = dict(
        request,
        input=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": request["input"]}],
            }
        ],
    )
    assert count(structured) == prompt
    chat = {
        "messages": [
            {"role": "developer", "content": request["instructions"]},
            {"role": "user", "content": request["input"]},
        ],
        "reasoning_effort": "low",
        "direct": True,
    }
    assert call(port, "/api/tokenize", chat)["count"] == prompt
    schema = {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}
    assert count(dict(request, text={"format": schema})) > prompt
    tools = [{"type": "function", "name": "read", "parameters": {"type": "object", "properties": {}}}]
    history = [
        {"role": "user", "content": "Read two files."},
        {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "b", "output": "file b"},
        {
            "type": "function_call_output",
            "call_id": "a",
            "output": [{"type": "input_text", "text": "file a"}],
        },
    ]
    assert count(dict(request, tools=tools, input=history)) > prompt
    assert count(dict(request, store=True)) == prompt
    for opts in (
        {"input": []},
        {"input": history[-1:]},
        {"input": [{"type": "garbage"}]},
        {"background": True},
        {"previous_response_id": "resp_abc"},
        {"tools": [{"type": "web_search"}]},
        {"reasoning": {"effort": "fake"}},
        {"input": [{"role": "tool", "content": "test"}]},
    ):
        assert "error" in call(port, PATH + "/input_tokens", dict(request, **opts), expect=400)
    print("Stateless input translation, multiple function calls, counts and validation passed.")
    return request, structured, prompt


def check_output(port, request, structured, prompt):
    r, events = stream(port, **request)
    assert r["reasoning"]["effort"] == "low"
    assert r["status"] == "completed" and not r["store"]
    assert r["usage"]["input_tokens"] == prompt
    text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert r["output"][0]["content"][0]["text"] == text and text.strip(" .\n") == "Paris"
    same = call(port, PATH, structured)
    assert same["usage"]["input_tokens_details"]["cached_tokens"] == prompt
    assert same["output"][0]["content"][0]["text"] == text
    short, _ = stream(port, **dict(request, max_output_tokens=1))
    assert (
        short["status"] == "incomplete" and short["incomplete_details"]["reason"] == "max_output_tokens"
    )
    assert short["usage"]["output_tokens"] == 1
    omitted = dict(request)
    del omitted["reasoning"]
    assert call(port, PATH, omitted)["reasoning"]["effort"] is None
    print("Streaming, nonstreaming, cached replay and incomplete responses passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--inputs-only", action="store_true")
    a = parser.parse_args()
    with server("--start-unloaded", executable=a.executable) as port:
        params = check_inputs(port)
        assert call(port, "/api/status")["state"] == "unloaded"
        if not a.inputs_only:
            check_output(port, *params)
