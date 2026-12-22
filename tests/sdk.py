"""Exercise a local Glimmer server via the OpenAI Python client. No cloud requests."""

import argparse
import json

from openai import OpenAI, __version__

try:
    import httpx2 as http
except ImportError:
    import httpx as http

from api import server


def test(client, list_only):
    models = client.models.list()
    assert models.data[0].id == "Muse-Glimmer-1.5-30B-INT4"
    assert client.models.retrieve("glimmer").id == models.data[0].id
    print("OpenAI SDK", __version__, "model discovery passed", flush=True)
    if list_only:
        return
    kwargs = {
        "model": "glimmer",
        "temperature": 0,
        "max_completion_tokens": 100,
        "reasoning_effort": "low",
        "extra_body": {"direct": True},
        "messages": [{"role": "user", "content": "Name the capital of France. Only the name."}],
    }
    result = client.chat.completions.create(**kwargs)
    assert result.choices[0].message.content.strip(". \n") == "Paris"
    assert result.usage.completion_tokens_details.reasoning_tokens == 0
    with client.chat.completions.create(
        **kwargs, stream=True, stream_options={"include_usage": True}
    ) as stream:
        parts = list(stream)
    content = "".join(p.choices[0].delta.content or "" for p in parts if p.choices)
    assert content == result.choices[0].message.content
    assert parts[-1].usage.prompt_tokens_details.cached_tokens > 0
    assert parts[-2].choices[0].finish_reason == "stop"
    raw = client.completions.create(
        model="glimmer", temperature=0, prompt="The capital of France is", max_tokens=1
    )
    assert raw.choices[0].text == " Paris"
    print("Streaming, nonstreaming, usage, prefix cache and text completion passed.", flush=True)
    tool = {
        "name": "weather",
        "description": "Get current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
    reply = client.chat.completions.create(
        model="glimmer",
        temperature=0,
        reasoning_effort="low",
        messages=[
            {"role": "user", "content": "Use the weather function to look up the weather in Paris."}
        ],
        max_completion_tokens=300,
        tools=[{"type": "function", "function": tool}],
        tool_choice="auto",
    )
    assert reply.choices[0].finish_reason == "tool_calls"
    call = reply.choices[0].message.tool_calls[0]
    assert call.function.name == "weather" and json.loads(call.function.arguments)["city"] == "Paris"
    print("Structured tool call passed. No tool was executed.")
    config = {
        "model": "glimmer",
        "temperature": 0,
        "max_output_tokens": 300,
        "reasoning": {"effort": "low"},
        "store": False,
    }
    request = dict(config, input=kwargs["messages"], extra_body={"direct": True})
    client.chat.completions.create(**kwargs)
    reply = client.responses.create(**request)
    assert reply.status == "completed" and reply.output_text == content
    assert reply.usage.input_tokens_details.cached_tokens == reply.usage.input_tokens
    with client.responses.stream(**request) as events:
        parts = [e.delta for e in events if e.type == "response.output_text.delta"]
        assert events.get_final_response().output_text == "".join(parts) == content
    items = [{"role": "user", "content": "Use the weather function to look up the weather in Paris."}]
    config["tools"] = [{"type": "function", **tool}]
    with client.responses.stream(**config, input=items) as events:
        args = [e.delta for e in events if e.type == "response.function_call_arguments.delta"]
        result = events.get_final_response()
    function = next(item for item in result.output if item.type == "function_call")
    assert function.name == "weather"
    assert json.loads(function.arguments) == json.loads("".join(args)) == {"city": "Paris"}
    items.extend(item.model_dump(exclude_none=True) for item in result.output)
    items.append({"type": "function_call_output", "call_id": function.call_id, "output": "Sunny, 23 C"})
    response = client.responses.create(**config, input=items)
    assert response.status == "completed" and "23" in response.output_text, response.output_text
    assert response.usage.input_tokens_details.cached_tokens >= result.usage.input_tokens
    print("Responses API text, Chat prefix reuse and function round trip passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--executable", default="build/glimmer")
    args = parser.parse_args()
    with (
        server("--start-unloaded", executable=args.executable) as port,
        OpenAI(
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="local",
            timeout=90,
            max_retries=0,
            http_client=http.Client(trust_env=False),
            organization="",
            project="",
        ) as client,
    ):
        test(client, args.list_only)
