"""Retrieve a record from before the local window in a real, uncached prompt."""

import argparse
import json
import time

from api import call, chat, server


def wait_for_idle(port, tokens):
    for _ in range(150):
        status = call(port, "/api/status")
        if status["state"] == "unloaded":
            assert status["idle_cache"] and status["idle_cache_tokens"] == tokens
            assert status["idle_cache_bytes"] > tokens * 4160 and not status["cached_tokens"]
            print(
                f"Preserved {tokens:,} text positions in {status['idle_cache_bytes'] / 2**20:,.1f} MiB "
                "of RAM after automatic GPU release.",
                flush=True,
            )
            return status
        time.sleep(0.1)
    raise TimeoutError("No idle release")


def retrieve(port, size, grow=False, boundary=False, idle=False, switch=False):
    config = call(port, "/api/status")
    capacity = config["context"]
    if switch and not 44000 <= size <= 100000:
        raise ValueError("Use --tokens between 44000 and 100000 for --switch")
    if boundary and not 128 <= capacity - size <= 4096:
        raise ValueError("Use --tokens between 128 and 4,096 positions below the initial capacity")
    key = "The access phrase for the blue archive is marigold. Remember this exact word.\n"
    line = "Inventory entry. All routine inspection records passed without changes.\n"
    question = (
        "\nWhat was the access phrase for the blue archive at the beginning? Answer with just that word."
    )

    def count(text):
        return call(port, "/api/tokenize", chat(text, direct=True, return_tokens=False))["count"]

    base = count(key + question)
    per_line = round((count(key + line * 100 + question) - base) / 100)
    repeats = max(0, (size - base) // per_line)
    payload = chat(
        key + line * repeats + question,
        max_tokens=128,
        direct=True,
        stream=True,
        glimmer_events=True,
        stream_options={"include_usage": True},
    )
    print(f"Target {size:,} tokens, {repeats:,} records.", flush=True)
    started = time.monotonic()
    stream = call(port, "/v1/chat/completions", payload, stream=True, timeout=7200)
    progress = 0
    answer = ""
    first_text = None
    final = None
    for event in stream:
        if not event.strip() or event.startswith(b":"):
            continue
        if event.strip() == b"data: [DONE]":
            break
        obj = json.loads(event.removeprefix(b"data: "))
        assert "error" not in obj, obj
        if "glimmer" in obj:
            status = obj["glimmer"]
            if status["stage"] == "prompt" and status["current"] >= progress + 32768:
                progress = status["current"]
                print(
                    f"{progress:,} of {status['total']:,} in {time.monotonic() - started:.1f} s",
                    flush=True,
                )
        elif obj.get("choices"):
            answer += obj["choices"][0]["delta"].get("content", "")
            if answer and first_text is None:
                first_text = time.monotonic() - started
        elif "usage" in obj:
            final = obj
    else:
        raise ValueError("Interrupted stream")
    assert final
    actual = final["usage"]["prompt_tokens"]
    print(
        actual,
        repr(answer),
        final["timings"],
        "first text",
        first_text,
        "elapsed",
        time.monotonic() - started,
        flush=True,
    )
    assert final["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    sparse = config["sparse_prefill"]
    assert bool(final["timings"]["sparse_prefill_tokens"]) == (sparse and actual >= 43008)
    assert abs(actual - size) <= 20 and answer.strip(" .\r\n").casefold() == "marigold"
    if idle:
        wait_for_idle(port, actual)
    if grow:
        before = call(port, "/api/status")
        started = time.monotonic()
        after = call(port, "/api/engine", {"action": "context", "context": 1048576})
        key_name = "idle_cache_tokens" if idle else "cached_tokens"
        assert after["context"] == 1048576 and after[key_name] == before[key_name] > 0
        print(f"Grew to 1M with {key_name} intact in {1000 * (time.monotonic() - started):.1f} ms")
    # Reuse the complete prompt with the other decode path. A changed
    # question must force the edited suffix through the model again.
    for question_text in (question, question.replace("just", "only")):
        started = time.monotonic()
        repeat = call(
            port,
            "/v1/chat/completions",
            chat(key + line * repeats + question_text, direct=True, max_tokens=32, draft="off"),
            timeout=7200,
        )
        result = repeat["choices"][0]["message"]["content"]
        cached = repeat["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert result.strip(" .\r\n").casefold() == "marigold", result
        if question_text == question:
            assert cached == actual
            if idle:
                assert repeat["timings"]["load_ms"] > 0
                status = call(port, "/api/status")
                assert status["idle_cache_bytes"] == status["idle_cache_tokens"] == 0
        else:
            assert actual - 32 <= cached < actual
        print(
            f"Reused {cached:,} tokens, {result!r}, first text in "
            f"{repeat['timings']['first_text_ms']:.2f} ms, "
            f"total {time.monotonic() - started:.3f} s",
            flush=True,
        )
    if switch:
        previous = sparse
        for mode in (not sparse, not sparse, None):
            req = chat(key + line * repeats + question, direct=True, max_tokens=32, draft="off")
            if mode is not None:
                req["sparse_prefill"] = mode
            reply = call(port, "/v1/chat/completions", req)
            assert reply["choices"][0]["message"]["content"].strip(" .\r\n").casefold() == "marigold"
            expected = sparse if mode is None else mode
            assert bool(reply["timings"]["sparse_prefill_tokens"]) == expected
            assert call(port, "/api/status")["sparse_prefill"] == sparse
            cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert cached == (actual if previous == expected else 32768)
            previous = expected
        print("Per-request mode changes preserved exactly the compatible prompt rows.", flush=True)
    if boundary:
        if grow:
            restored = call(port, "/api/engine", {"action": "context", "context": capacity})
            assert restored["context"] == capacity and restored["cached_tokens"] >= actual - 32
        # Keep the same prefix and fill the gap with ordinary token IDs.
        # A request for more than one output token should be clipped to fit.
        ids = call(port, "/api/tokenize", chat(key + line * repeats + question, direct=True))["tokens"]
        assert len(ids) == actual
        ids += [872] * (capacity - 1 - actual)
        request = {"prompt": ids, "temperature": 0, "max_tokens": 8, "draft": "off"}
        usage = call(port, "/v1/completions", request, timeout=120)["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] >= actual - 32
        assert usage["total_tokens"] == capacity and usage["completion_tokens"] == 1
        ids.append(872)
        rejected = call(port, "/v1/completions", request, expect=400)
        assert f"Prompt has {capacity} tokens" in rejected["error"]["message"]
        print(f"Used {capacity - 1:,} input + 1 output positions. No-room request rejected.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--context", help="Engine capacity, e.g. 1M. Defaults to the server setting.")
    parser.add_argument("--grow", action="store_true", help="Grow the live cache to 1M before replay")
    parser.add_argument("--boundary", action="store_true", help="Also exercise the final reply position")
    parser.add_argument("--sparse-prefill", action="store_true")
    parser.add_argument("--fast-prefill", action="store_true")
    parser.add_argument("--switch", action="store_true", help="Exercise request-level prefill modes")
    parser.add_argument(
        "--idle", action="store_true", help="Resume a long text prefix after idle unload"
    )
    args = parser.parse_args()
    options = ("--context", args.context) if args.context else ()
    if args.sparse_prefill:
        options += ("--sparse-prefill",)
    if args.fast_prefill:
        options += ("--fast-prefill",)
    if args.idle:
        options += ("--idle-cache", "--idle-timeout", "2")
    with server(*options) as port:
        assert call(port, "/api/status")["sparse_prefill"] == args.sparse_prefill
        retrieve(port, args.tokens, args.grow, args.boundary, args.idle, args.switch)
