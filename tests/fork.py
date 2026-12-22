"""Check copy-on-write prompts, slot reuse and incompatible cache settings."""

import argparse

from api import call, chat, server

RAW = "/v1/completions"


def exercise(port):
    original = [155 + (i * 31 + i // 13) % 1011 for i in range(34117)]

    def request(key, ids, source="", user="project", fast=False):
        return {
            "model": "glimmer",
            "prompt": ids,
            "temperature": 0,
            "max_tokens": 13,
            "prompt_cache_key": key,
            "prompt_cache_source": source,
            "user": user,
            "fast_prefill": fast,
        }

    def run(*args, hit=0, fork=0, **kwargs):
        response = call(port, RAW, request(*args, **kwargs))
        assert response["usage"]["prompt_tokens_details"]["cached_tokens"] == hit, response
        assert response["timings"]["forked_tokens"] == fork, response
        return response["choices"]

    def clear():
        state = call(port, "/api/engine", {"action": "clear"})
        assert state["cached_tokens"] == state["shared_kv_bytes"] == 0

    # A fork needs an explicit destination and cannot cross user scopes.
    for dest, src in [("", "base"), ("base", "base"), ("new", "a" * 257)]:
        assert call(port, RAW, request(dest, [1025], src), expect=400)["error"]
    cold = run("base", original)
    n = len(original)
    assert run("branch", original, "base", hit=n, fork=n) == cold
    shared = call(port, "/health")["shared_kv_bytes"]
    assert shared > 0
    assert run("branch", original, "base", user="other") == cold
    assert run("unrelated", original, "absent") == cold
    # Changing the original well before the common tail resumes at a
    # checkpoint inside its first page. Readers keep the earlier values.
    changed = original.copy()
    changed[25197] = 31234
    new = run("base", changed, hit=24576)
    assert call(port, "/health")["shared_kv_bytes"] == 0
    append = original + [22, 73, 91, 3118]
    kept = run("branch", append, hit=n)
    clear()
    assert run("fresh-edit", changed) == new
    assert run("fresh-append", append) == kept
    clear()

    assert run("base", original) == cold
    # A new branch can use a local-window checkpoint in the source. The
    # target recomputes draft features and the mismatched precision tail.
    edited = run("edit", changed, "base", hit=24576, fork=24576)
    assert edited == new
    fast = run("fast", original, "base", fast=True, hit=16384, fork=16384)
    assert run("control", original, fast=True) == fast
    assert run("base", original, hit=n) == cold
    clear()

    # Only the submitted prompt can be inherited. Send the source through
    # the Responses adapter and the child through Chat Completions.
    text = "One more line of ordinary text.\n" * 1350
    args = chat(text + "Reply with a single integer.", direct=True, max_tokens=12, user="project")
    payload = dict(args, prompt_cache_key="origin")
    payload["input"] = payload.pop("messages")[0]["content"]
    result = call(port, "/v1/responses", payload)
    count = result["usage"]["input_tokens"]
    child = call(
        port,
        "/v1/chat/completions",
        dict(args, prompt_cache_source="origin"),
        {"X-Glimmer-Session": "child"},
    )
    assert child["timings"]["forked_tokens"] == count > 8192, (result, child)
    clear()
    print("Forked replies, source edits, precision changes, user scopes and HTTP adapters passed.")


def eviction(port):
    body = {
        "prompt": [114 + i % 147 for i in range(27519)],
        "temperature": 0,
        "max_tokens": 12,
        "prompt_cache_key": "one",
    }
    reference = call(port, RAW, body)
    branch = dict(body, prompt_cache_key="two", prompt_cache_source="one")
    b = call(port, RAW, branch)
    assert b["choices"] == reference["choices"]
    assert b["timings"]["forked_tokens"] == len(body["prompt"])
    assert call(port, "/health")["shared_kv_bytes"] > 0
    # Evict the source. Reuse the child, then restore the source from RAM.
    call(port, RAW, dict(body, prompt_cache_key="three", prompt=[1046, 112, 99]))
    assert call(port, "/health")["shared_kv_bytes"] == 0
    assert call(port, RAW, branch)["choices"] == reference["choices"]
    restored = call(port, RAW, body)
    assert restored["timings"]["ram_cache_tokens"] == len(body["prompt"])
    assert restored["choices"] == reference["choices"]
    print("Evicting and restoring the parent leaves its child valid.")


def takeover(port):
    body = {
        "prompt": [317] * 9001,
        "temperature": 0,
        "max_tokens": 12,
        "prompt_cache_key": "parent",
    }
    original = call(port, RAW, body)
    branch = dict(body, prompt_cache_key="child", prompt_cache_source="parent")
    result = call(port, RAW, branch)
    assert result["choices"] == original["choices"]
    assert result["timings"]["forked_tokens"] == 9001
    assert call(port, "/health")["shared_kv_bytes"] == 0
    # A cancelled or failed transfer must never expose a stale request's
    # completion as a cache hit under the next key.
    failed = dict(body, prompt_cache_source="child", prompt=[-12])
    assert call(port, RAW, failed, expect=400)["error"]
    assert call(port, RAW, body)["choices"] == original["choices"]
    print("A branch can inherit the prompt in the final available slot.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    args = parser.parse_args()
    with server("--context", "64K", "--ram-slots", "0", executable=args.executable) as port:
        exercise(port)
    with server("--parallel", "2", "--context", "64K", executable=args.executable) as port:
        eviction(port)
    with server("--parallel", "1", "--ram-slots", "0", executable=args.executable) as port:
        takeover(port)


if __name__ == "__main__":
    main()
