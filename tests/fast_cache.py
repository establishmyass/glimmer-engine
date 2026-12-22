"""Exercise mixed prefill selection, mode changes and replay on the loopback API."""

import argparse

from api import call, server


def check(port):
    status = call(port, "/api/status")
    assert status["fast_prefill"] and status["ram_cache"] and not status["sparse_prefill"]
    path = "/v1/completions"
    body = {
        "model": "glimmer",
        "max_tokens": 1,
        "temperature": 0,
        "draft": "off",
    }
    prefix = [200000] + [1234 + i * 97 % 15000 for i in range(47000)]

    def request(ids, expected, fast, sparse=0, restored=0, **opts):
        result = call(port, path, dict(body, prompt=ids, **opts))
        timing = result["timings"]
        assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == expected, result
        assert (
            timing["fast_prefill_tokens"] == fast and timing["sparse_prefill_tokens"] == sparse
        ), timing
        assert timing["ram_cache_tokens"] == restored, timing
        return result["choices"][0]["text"]

    # Raw prompts end on an 8,192-token checkpoint boundary. The text
    # decoder still has all keys and recomputes the final question in BF16.
    small = prefix[:26623]
    request(small, 0, 0)
    plain = request(prefix, 26623, 0, fast_prefill=False)
    assert request(prefix, len(prefix), 0, fast_prefill=False) == plain
    mixed = request(prefix, 16384, 24576)
    assert request(prefix, len(prefix), 24576, fast_prefill=True) == mixed
    both = request(prefix, 32768, 24576, 8192, sparse_prefill=True)
    assert request(prefix, len(prefix), 24576, 8192, sparse_prefill=True) == both
    assert request(prefix, 32768, 24576) == mixed
    request([12, 13, 14], 0, 0)
    assert call(port, "/api/status")["ram_cache_tokens"] == len(prefix)
    assert request(prefix, len(prefix), 24576, restored=len(prefix)) == mixed
    # A small edit can cross a checkpoint without a second model pass.
    # Verify the new final scores against an exact replay.
    boundary = 49152
    extended = prefix + [42] * (boundary + 18 - len(prefix))
    request(extended[:-36], len(prefix), 24576)
    edit = call(port, path, dict(body, prompt=extended))
    assert edit["usage"]["prompt_tokens_details"]["cached_tokens"] == boundary - 18, edit
    assert edit["timings"]["prompt_steps"] == 1, edit
    replay = call(port, path, dict(body, prompt=extended))
    assert replay["timings"]["prompt_steps"] == 0 and replay["choices"] == edit["choices"]
    request([1, 2, 3], 0, 0)
    assert request(prefix, 16384, 0, restored=16384, fast_prefill=False) == plain
    assert call(port, "/api/status")["fast_prefill"]
    for value in ["false", 1, []]:
        call(port, path, dict(body, prompt=prefix[:30], fast_prefill=value), expect=400)
    print("Mode changes, shared prefix, repeated logits and alternate RAM slot passed.")


def check_chat(port):
    call(port, "/api/engine", {"action": "clear"})
    messages = [{"role": "user", "content": " registry" * 24000}]
    body = {
        "model": "glimmer",
        "messages": messages,
        "max_tokens": 1,
        "direct": True,
        "draft": "off",
        "temperature": 0,
        "current_date": "2026-12-21",
    }

    def ask(**options):
        data = dict(body, **options)
        ids = call(port, "/api/tokenize", data)["tokens"]
        result = call(port, "/v1/chat/completions", data)
        assert result["usage"]["prompt_tokens"] == len(ids)
        cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
        return ids, cached, result["timings"]["fast_prefill_tokens"], result["choices"]

    ids, cached, count, _ = ask()
    assert 23000 < len(ids) < 26624 and cached == count == 0
    messages += [
        {"role": "tool", "name": "read_file", "content": " entry" * 4096},
        {"role": "tool", "name": "read_file", "content": " test" * 1300},
        {"role": "user", "content": "Next file?"},
    ]
    extended, cached, count, answer = ask()
    assert cached >= len(ids) - 8, "Crossing the threshold changed a previous user turn"
    assert 4608 <= count <= 5376 and count % 128 == 0, count
    assert ask()[1:] == (len(extended), count, answer)
    messages[-2]["content"] = " test" * 1024 + " latest" * 276
    edits, cached, after, answer = ask()
    assert len(extended) - 512 < cached < len(extended) and after == count
    # A fresh pass must be identical even if the hit landed inside a
    # mixed-precision block with fewer than 128 positions remaining.
    call(port, "/api/engine", {"action": "clear"})
    assert ask()[1:] == (0, count, answer)
    _, cached, plain, _ = ask(fast_prefill=False)
    assert plain == 0 and cached < len(ids) + 128
    _, cached, restored, replay = ask()
    assert cached < len(ids) + 128 and restored == count and replay == answer
    messages.append({"role": "user", "content": " next" * 1536})
    assert ask()[1] >= len(edits) - 8
    print("Tool spans, a partial edit, threshold crossing and reference replay passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    args = parser.parse_args()
    with server("--fast-prefill", "--ram-cache", executable=args.executable) as port:
        check(port)
        check_chat(port)
