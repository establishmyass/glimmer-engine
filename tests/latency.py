"""Measure time to visible content and streaming gaps on the loopback API."""

import argparse
import hashlib
import itertools
import json
import math
import statistics
import sys
import time

from api import call, chat, server


def scenario(port, size):
    question = (
        "Write a Python function lower_bound(values, target) using binary search. "
        "Include a docstring and three assert statements. Return just one Python code block."
    )
    if size:
        # Generate ordinary text and count with the actual server tokenizer.
        # The resulting prompt can be a few tokens above or below the requested size.
        def count(text):
            req = chat(text, direct=True, return_tokens=False)
            return call(port, "/api/tokenize", req)["count"]

        line = "The station completed a routine equipment check without incident.\n"
        suffix = "\nEnd of log. Independent question. " + question
        base = count(suffix)
        extra = count(line * 100 + suffix) - base
        question = line * max(0, (size - base) * 100 // extra) + suffix
    return chat(
        question,
        direct=True,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=129,
        seed=203,
    )


def measure(port, payload, *, allow_empty=False, include_text=False):
    start = time.perf_counter()
    reply = call(port, "/v1/chat/completions", payload, stream=True, timeout=7200)
    elapsed = []
    text = ""
    report = None
    finish = None
    for line in reply:
        if not line.strip() or line.startswith(b":"):
            continue
        if line.strip() == b"data: [DONE]":
            break
        event = json.loads(line.removeprefix(b"data: "))
        assert "error" not in event, event
        if "glimmer" in event:  # Progress notifications carry no choice.
            continue
        if event["choices"]:
            finish = event["choices"][0].get("finish_reason") or finish
            content = event["choices"][0]["delta"].get("content", "")
            if content:
                text += content
                elapsed.append(1000 * (time.perf_counter() - start))
        elif event.get("usage"):
            report = event
    else:
        raise RuntimeError("Stream ended without [DONE]")
    total = 1000 * (time.perf_counter() - start)
    assert report and finish
    if not allow_empty:
        assert len(elapsed) > 1 and text.strip()
    gaps = sorted(b - a for a, b in itertools.pairwise(elapsed))
    usage = report["usage"]
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "cached": usage["prompt_tokens_details"]["cached_tokens"],
        "output_tokens": usage["completion_tokens"],
        "reasoning_tokens": usage["completion_tokens_details"]["reasoning_tokens"],
        "finish": finish,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        **({"text": text} if include_text else {}),
        "content_events": len(elapsed),
        "first_ms": elapsed[0] if elapsed else None,
        "gap_p95_ms": gaps[math.ceil(len(gaps) * 0.95) - 1] if gaps else None,
        "gap_max_ms": gaps[-1] if gaps else None,
        "elapsed_ms": total,
        "timings": report["timings"],
    }


def benchmark(args):
    with server("--start-unloaded", "--context", str(args.context), executable=args.executable) as port:
        # Model pages may be resident in the OS page cache. "reload" only
        # means the engine and weights have been released from the GPU.
        for size in args.lengths:
            payload = scenario(port, size)
            answer = None

            def trial(phase, request=payload):
                nonlocal answer
                if phase == "reload":
                    call(port, "/api/engine", {"action": "unload"})
                elif phase in ("warmup", "uncached"):
                    call(port, "/api/engine", {"action": "clear"})
                run = measure(port, request)
                if answer is None:
                    answer = run["sha256"]
                assert run["sha256"] == answer, "Greedy completion changed"
                if phase == "reused":
                    assert run["cached"] >= run["prompt_tokens"] - 1
                else:
                    assert run["cached"] == 0
                if phase != "warmup":
                    print(json.dumps({"phase": phase, **run}), flush=True)
                return run

            if size == 0:
                for _ in range(args.reloads):
                    trial("reload")
            trial("warmup")
            for phase in ("uncached", "reused"):
                results = [trial(phase) for _ in range(args.rounds)]
                first = statistics.median(row["first_ms"] for row in results)
                print(
                    f"{phase} {results[0]['prompt_tokens']} tokens, "
                    f"first visible text in {first:.1f} ms",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--reloads", type=int, default=3)
    parser.add_argument("--lengths", nargs="+", type=int, default=[0, 4096])
    args = parser.parse_args()
    if args.rounds <= 0 or args.reloads < 0 or any(n < 0 for n in args.lengths):
        parser.error("Specify positive rounds, nonnegative reloads and lengths")
    benchmark(args)
