"""Compare streamed replies across eight workloads and a growing background document."""

import argparse
import json
import sys

from api import call, chat, server
from latency import measure
from records import corpus

CASES = (
    (
        "Python",
        0,
        (
            "Implement a non-recursive topological sort in Python, taking an edge list and raising a "
            "custom error on a cycle. Include tests for empty and disconnected graphs."
        ),
    ),
    (
        "SQL",
        0,
        (
            "Write PostgreSQL for a pet shelter with applicants, animals and accepted applications. "
            "Include queries for the number of adoptions in each month."
        ),
    ),
    (
        "TypeScript",
        0,
        (
            "Create a TypeScript hook for a React component to observe the size of an element. "
            "Explain cleanup and error handling with an example."
        ),
    ),
    (
        "JSON",
        1,
        (
            "Give me 12 places to trade science fiction books in a fantasy town. Just a JSON array "
            "of objects with fields id, neighborhood, shop_name, specialty and description."
        ),
    ),
    (
        "Explanation",
        1,
        (
            "How does a piano work? Walk through a key press from the pianist's finger to a listener's "
            "ear. Explain the use of the different pedals as well."
        ),
    ),
    (
        "Planning",
        1,
        (
            "Help me develop a packing list for a retreat with 18 colleagues next month in a mountain "
            "town in Austria. Lodging is provided. Give quantities and explain your reasoning."
        ),
    ),
    (
        "Story",
        1,
        (
            "Write a short bedtime story with a stray cat, a little yellow umbrella, and a city that "
            "floats on water. Include dialogue."
        ),
    ),
    (
        "German",
        1,
        (
            "Beschreibe in drei Absätzen, wie sich ein langsamer Spaziergang am Meer anfühlt, "
            "wenn es kurz nach Sonnenaufgang windig ist."
        ),
    ),
)


def request(background, task, temperature):
    return chat(
        background + "\nEnd of inspection records. Independent question.\n" + task,
        temperature=temperature,
        direct=True,
        sampler="gumbel",
        seed=203,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=384,
    )


def benchmark(port, levels):
    lines = [line for line in corpus(52000).splitlines(keepends=True) if line.startswith("Record ")]

    def count(length):
        req = request("".join(lines[:length]), CASES[0][2], 0)
        req["return_tokens"] = False
        return call(port, "/api/tokenize", req)["count"]

    overhead = count(0)
    rate = (count(1000) - overhead) / 1000
    previous = 0
    fast = call(port, "/api/status").get("fast_prefill", False)
    for level in levels:
        n = round((level - overhead) / rate)
        for _ in range(5):
            tokens = count(n)
            if abs(tokens - level) <= 32:
                break
            n += round((level - tokens) / rate)
        else:
            raise ValueError("Could not size the background")
        print(f"Testing near {level:,} prompt tokens", file=sys.stderr)
        background = "".join(lines[:n])
        previous = pairs(port, background, level, previous, fast)


def pairs(port, background, level, previous, fast, output=None, sparse=False):
    """Compare the same continuations after loading a long prefix once."""
    for index, (task, temperature, prompt) in enumerate(CASES):
        body = request(background, prompt, temperature)
        if sparse:
            body["sparse_prefill"] = True
        reference = None
        for mode in ("off", "auto") if index % 2 else ("auto", "off"):
            result = measure(port, dict(body, draft=mode))
            fingerprint = result["sha256"], result["output_tokens"]
            if reference is None:
                reference = fingerprint
            assert reference == fingerprint, (level, task, "drafting changed the reply")
            assert abs(result["prompt_tokens"] - level) < 128
            # Extending a single message can move its dense tail. If this
            # predates the ring, allow replay from the previous checkpoint.
            reserved = 16384 if fast and level > previous + 128 else 128
            assert result["cached"] >= previous - reserved
            assert bool(result["timings"]["draft_blocks"]) == (mode == "auto")
            assert bool(result["timings"]["sparse_prefill_tokens"]) == sparse
            previous = result["prompt_tokens"]
            print(
                json.dumps(dict(level=level, task=task, temperature=temperature, draft=mode, **result)),
                flush=True,
                file=output,
            )
    return previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32768, 65536, 131072, 196608, 261120])
    parser.add_argument("--fast-prefill", action="store_true")
    args = parser.parse_args()
    if not (512 <= min(args.lengths) and max(args.lengths) <= 1047552):
        parser.error("Use lengths from 512 to 1047552")
    levels = sorted(set(args.lengths))
    options = ("--fast-prefill",) if args.fast_prefill else ()
    with server("--context", "256K" if levels[-1] < 261632 else "1M", *options) as api:
        benchmark(api, levels)
