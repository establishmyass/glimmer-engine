"""Loopback integration tests with a real server and a real GPU. Python stdlib only."""

import contextlib
import http.client
import json
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor


@contextlib.contextmanager
def server(*args, executable="build/glimmer", reference=True):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Keep benchmark baselines reproducible and test listeners private.
    command = [executable, "serve", "--host", "127.0.0.1", "--port", str(port)]
    if reference and "--fast-prefill" not in args:
        command.append("--no-fast-prefill")
    process = subprocess.Popen([*command, *args])
    try:
        for i in range(300):
            if process.poll() is not None:
                raise RuntimeError("Server exited before ready")
            try:
                if call(port, "/health")["status"] == "ok":
                    break
            except (OSError, http.client.HTTPException):
                time.sleep(0.1)
        else:
            raise TimeoutError("Server did not become ready")
        yield port
    finally:
        process.terminate()
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
        assert process.returncode == 0, process.returncode


def call(
    port, path, payload=None, headers=None, expect=200, stream=False, chunked=False, timeout=90
):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps(payload).encode() if payload is not None else None
    if chunked:
        body = iter([body[:5], body[5:]])
    conn.request(
        "GET" if payload is None else "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json", **(headers or {})},
        encode_chunked=chunked,
    )
    r = conn.getresponse()
    if r.status != expect:
        raise ValueError((r.status, expect, r.read()[:400]))
    if stream:
        return r
    resp = r.read()
    return json.loads(resp) if "application/json" in r.headers["Content-Type"] else resp


def chat(text, **options):
    return {
        "messages": [{"role": "user", "content": text}],
        "model": "glimmer",
        "temperature": 0,
        "max_tokens": 128,
        "reasoning_effort": "low",
        "current_date": "2026-12-19",
        **options,
    }


def read_stream(r):
    chunks = []
    for line in r:
        if not line.strip() or line.startswith(b":"):
            continue
        assert line.startswith(b"data: "), line
        if line.strip() == b"data: [DONE]":
            return chunks
        obj = json.loads(line[6:])
        assert "error" not in obj, obj
        chunks.append(obj)
    raise ValueError("No [DONE]")


def test(port):
    path = "/v1/chat/completions"
    q = "What is the capital of France? Answer with the city name only."
    model = call(port, "/v1/models")["data"][0]
    assert model["id"].endswith("-INT4")
    assert call(port, "/v1/models/?list=1")["data"][0] == model
    for alias in ("glimmer", "muse-glimmer-1.5-30b", model["id"], "meta-models%2F" + model["id"]):
        assert call(port, "/v1/models/" + alias) == model
    assert "error" in call(port, "/v1/models/unknown", expect=404)
    assert b"Glimmer" in call(port, "/")
    assert call(port, "/api/tokenize", chat(q))["count"] == 166
    count = call(port, "/api/tokenize", chat(q, direct=True, return_tokens=False))
    assert list(count) == ["count"] and count["count"] > 166
    for query, expected in [
        ({}, 400),
        (chat(q, model="other"), 404),
        (chat(q, temperature=-1), 400),
        (chat(q, max_tokens=0), 400),
        (chat(q, reasoning_effort="wrong"), 400),
        (chat(q, n=2), 400),
        (chat(q, stop=""), 400),
        (chat(q, tool_choice="required"), 400),
        (chat(q, tool_choice="invalid"), 400),
        (chat(q, draft="unknown"), 400),
        (chat(q, draft_nodes=33), 400),
        (chat(q, sparse_prefill="false"), 400),
        (chat(q, fast_prefill="false"), 400),
        (chat(q, sampler="invalid"), 400),
        (chat(q, max_tokens=2**35), 400),
        (chat(q, response_format={"type": "unsupported"}), 400),
    ]:
        assert "error" in call(port, path, query, expect=expected)
    assert call(port, "/api/tokenize", chat(q), {"Host": "example.org"})["count"] == 166
    assert call(port, "/api/tokenize", chat(q), {"Host": f"127.0.0.2:{port}"})["count"] == 166
    assert call(port, "/api/tokenize", chat(q), {"Origin": "https://example.org"})["count"] == 166
    opt_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    opt_conn.request("OPTIONS", path, headers={"Origin": "https://example.org"})
    opt_resp = opt_conn.getresponse()
    opt_resp.read()
    assert opt_resp.status == 204 and opt_resp.headers.get("Access-Control-Allow-Origin") == "*"
    # Verify persistent HTTP/1.1 Keep-Alive reuses one TCP socket across GET, POST, and SSE stream.
    opt_conn.request("GET", "/v1/models")
    m_resp = opt_conn.getresponse()
    assert m_resp.status == 200 and json.loads(m_resp.read())["data"][0] == model
    fd1 = opt_conn.sock.fileno()
    opt_conn.request(
        "POST",
        "/api/tokenize",
        body=json.dumps(chat(q)).encode(),
        headers={"Content-Type": "application/json"},
    )
    t_resp = opt_conn.getresponse()
    assert t_resp.status == 200 and json.loads(t_resp.read())["count"] == 166
    assert opt_conn.sock.fileno() == fd1
    opt_conn.close()
    assert "error" in call(port, path, chat(q), {"Content-Type": "text/plain"}, 415)
    assert "error" in call(port, "/missing", expect=404)
    a = call(port, path, chat(q), chunked=True)
    assert a["choices"][0]["message"]["content"].strip(". \n") == "Paris", a
    assert a["usage"]["prompt_tokens"] == 166
    timer = a["timings"]
    assert timer["queue_ms"] >= 0 and timer["load_ms"] == 0
    assert 0 < timer["first_token_ms"] <= timer["first_text_ms"] <= timer["elapsed_ms"]
    print("Chat and validation passed", flush=True)
    chunks = read_stream(
        call(port, path, chat(q, stream=True, stream_options={"include_usage": True}), stream=True)
    )
    text = "".join(
        item["choices"][0]["delta"].get("content", "") for item in chunks if item["choices"]
    )
    assert text == a["choices"][0]["message"]["content"], chunks
    assert chunks[-1]["usage"]["completion_tokens"] == a["usage"]["completion_tokens"]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 166
    direct = call(port, path, chat(q, direct=True, max_completion_tokens=15))
    assert direct["usage"]["prompt_tokens"] == count["count"]
    assert direct["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0
    assert "Paris" in direct["choices"][0]["message"]["content"]
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
    }
    structured = call(
        port,
        path,
        chat(
            "Return the integer sum of 19 and 23 in the answer field. Reply with only JSON.",
            direct=True,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "sum", "schema": schema},
            },
        ),
    )
    assert json.loads(structured["choices"][0]["message"]["content"]) == {"answer": 42}
    payload = {"prompt": "The capital of France is", "temperature": 0, "max_tokens": 1}
    assert call(port, "/v1/completions", payload)["choices"][0]["text"] == " Paris"
    chunks = read_stream(call(port, "/v1/completions", dict(payload, stream=True), stream=True))
    assert chunks[0]["choices"][0]["text"] == " Paris"
    cut = call(port, "/v1/completions", dict(payload, stop="ris"))
    assert cut["choices"][0]["text"] == " Pa", cut
    assert (
        call(port, "/v1/completions", dict(payload, prompt=[200000, 954, 7963, 323, 11698, 373]))[
            "choices"
        ][0]["text"]
        == " Paris"
    )
    # Match a stop that straddles tokens. An unfinished prefix must stay
    # buffered until the whole stop is confirmed or ruled out.
    multi = dict(payload, prompt="1, 2, 3, 4, 5, 6, 7, 8,", max_tokens=12)
    text = call(port, "/v1/completions", multi)["choices"][0]["text"]
    assert len(text) >= 9
    cut = call(port, "/v1/completions", dict(multi, stop=text[2:9]))
    assert cut["choices"][0]["text"] == text[:2], cut
    print("Streaming, raw completion, stop strings and prefix reuse passed", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Get current weather in a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "units"],
                },
            },
        }
    ]
    toolreq = chat(
        "Use the weather function to find the current temperature in Paris in Celsius.",
        tools=tools,
        max_tokens=300,
    )
    ignored = call(port, "/api/tokenize", chat(q, tools=tools, tool_choice="none"))
    assert ignored["count"] == 166
    req_choice = call(port, "/api/tokenize", chat(q, tools=tools, tool_choice="required"))
    assert req_choice["count"] > 166
    named_choice = call(
        port,
        "/api/tokenize",
        chat(q, tools=tools, tool_choice={"type": "function", "function": {"name": "weather"}}),
    )
    assert named_choice["count"] == req_choice["count"]
    reply = call(port, path, toolreq)
    msg = reply["choices"][0]["message"]
    assert reply["choices"][0]["finish_reason"] == "tool_calls", msg
    tc = msg["tool_calls"][0]
    assert tc["function"]["name"] == "weather"
    assert json.loads(tc["function"]["arguments"]) == {"city": "Paris", "units": "celsius"}
    calls = read_stream(call(port, path, dict(toolreq, stream=True), stream=True))
    assert calls[-1]["choices"][0]["finish_reason"] == "tool_calls"
    streamed = calls[-2]["choices"][0]["delta"]["tool_calls"][0]
    assert streamed["function"] == tc["function"] and streamed["index"] == 0
    toolreq["messages"] += [
        msg,
        {"role": "tool", "tool_call_id": tc["id"], "content": '{"temperature_celsius":17}'},
    ]
    final = call(port, path, toolreq)
    assert "17" in final["choices"][0]["message"]["content"], final
    print("Tool call and reply passed", flush=True)
    # Closing a streaming response should let a new request run promptly.
    r = call(
        port, path, chat("Write 800 lines of Java.", stream=True, max_tokens=3500), stream=True
    )
    assert r.readline().startswith(b"data: ")
    r.close()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(
            pool.map(
                lambda text: call(port, path, chat(text, direct=True)),
                [q, q.replace("France", "Italy")],
            )
        )
    assert time.monotonic() - start < 12
    for reply, answer in zip(replies, ["Paris", "Rome"]):
        assert answer in reply["choices"][0]["message"]["content"], reply
    print("Disconnect and concurrent requests passed", flush=True)


if __name__ == "__main__":
    with server() as port:
        test(port)
