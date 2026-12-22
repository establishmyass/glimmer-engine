import time

from api import call, chat, server
from long_context import wait_for_idle

with server("--start-unloaded", reference=False) as port:

    def state():
        s = call(port, "/api/status")
        print(s["state"], s.get("device"), s.get("vram_free", 0) // 1048576, "MiB free", flush=True)
        return s

    initial = state()
    assert initial["state"] == "unloaded" and initial["context"] == 262144
    assert initial["reasoning_effort"] is None
    assert initial["host"] == "127.0.0.1" and initial["port"] == port
    assert initial["idle_timeout"] == 0
    assert not initial["idle_cache"] and not initial["sparse_prefill"] and not initial["ram_cache"]
    assert initial["fast_prefill"]
    assert initial["ram_cache_bytes"] == initial["ram_cache_tokens"] == 0
    assert call(port, "/v1/models")["data"][0]["context_length"] == 262144
    for invalid in (0, 1048577, 2**35):
        call(port, "/api/engine", {"action": "context", "context": invalid}, expect=400)
    assert state()["context"] == 262144
    for action in ["load", "clear", "unload"]:
        a = call(port, "/api/engine", {"action": action})
        assert state()["state"] == ("unloaded" if action == "unload" else "loaded")
    s = state()
    if s.get("vram_free"):
        assert s["vram_free"] + 1024**3 > initial["vram_free"]
    resp = call(port, "/v1/chat/completions", chat("The capital of France? One word.", direct=True))
    assert "Paris" in resp["choices"][0]["message"]["content"]
    assert state()["cached_tokens"] > 100
    cached = state()["cached_tokens"]
    for context in (1048576, 262144, 100):
        resized = call(port, "/api/engine", {"action": "context", "context": context})
        assert resized["state"] == "loaded" and resized["context"] == context
        assert resized["cached_tokens"] == (cached if context >= cached else 0)
        assert call(port, "/v1/models/glimmer")["context_length"] == context
        assert call(port, "/v1/models")["data"][0]["context_length"] == context
        if context >= cached:
            repeat = call(
                port, "/v1/chat/completions", chat("The capital of France? One word.", direct=True)
            )
            assert repeat["choices"] == resp["choices"]
            usage = repeat["usage"]
            assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]
    print("Live context changes preserve fitting prefixes and discard oversized caches.")
    call(port, "/api/engine", {"action": "clear"})
    assert state()["cached_tokens"] == 0
    call(port, "/api/engine", {"action": "unload"})
    assert state()["state"] == "unloaded"
    resized = call(port, "/api/engine", {"action": "context", "context": 1048576})
    assert resized["context"] == 1048576 and resized["state"] == "unloaded"

with server("--start-unloaded", "--effort", "low") as port:
    assert call(port, "/api/status")["reasoning_effort"] == "low"
    assert not call(port, "/api/status")["fast_prefill"]
    messages = chat("What is the capital of Italy? Reply with the name.", max_tokens=64)
    del messages["reasoning_effort"]
    default = call(port, "/api/tokenize", messages)
    assert default == call(port, "/api/tokenize", dict(messages, reasoning_effort="low"))
    assert default == call(port, "/api/tokenize", dict(messages, reasoning_effort=None))
    assert default != call(port, "/api/tokenize", dict(messages, reasoning_effort="xhigh"))
    first = call(port, "/v1/chat/completions", messages)
    assert first["usage"]["prompt_tokens"] == default["count"]
    repeated = call(port, "/v1/chat/completions", dict(messages, reasoning_effort="low"))
    assert repeated["usage"]["prompt_tokens_details"]["cached_tokens"] == default["count"]
    assert repeated["choices"] == first["choices"]
    print("Server effort override, tokenization and reuse passed.")

# Polling the monitor must not keep GPU allocations alive.
with server("--start-unloaded", "--idle-timeout", "2") as port:
    ready = call(port, "/api/engine", {"action": "load"})
    assert ready["idle_timeout"] == 2 and ready["state"] == "loaded"
    for i in range(50):
        status = call(port, "/health")
        if status["state"] == "unloaded":
            break
        time.sleep(0.2)
    else:
        raise TimeoutError("Idle release did not run")
    assert call(port, "/v1/chat/completions", chat("The capital of Italy? One word.", direct=True))[
        "choices"
    ][0]["message"]["content"].startswith("Rome")
    print("Idle release and automatic reload passed.")

for option, capacity in (("1M", 1048576), ("256K", 262144), ("65536", 65536)):
    with server("--start-unloaded", "--context", option) as port:
        assert call(port, "/api/status")["context"] == capacity
        assert call(port, "/v1/models")["data"][0]["context_length"] == capacity
print("Default, short names and custom token capacities passed.")

# Opt-in RAM retention only applies to automatic release. An explicit
# clear, unload or smaller capacity must also invalidate a parked prefix.
with server("--idle-timeout", "1", "--idle-cache", "--draft", "off") as port:
    data = {"prompt": [317] * 8250, "max_tokens": 1, "temperature": 0}
    for payload in ({"action": "clear"}, {"action": "unload"}, {"action": "context", "context": 4096}):
        answer = call(port, "/v1/completions", data)
        assert answer["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        wait_for_idle(port, 8250)
        status = call(port, "/api/engine", payload)
        assert status["state"] == "unloaded"
        assert status["idle_cache_tokens"] == status["idle_cache_bytes"] == 0
    print("Explicit invalidation of a parked prompt passed.")
