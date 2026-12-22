"""Compare concurrent HTTP requests, time to first visible text and aggregate throughput.

Runs on a temporary loopback port. Every client has its own synthetic document.
Use the same executable settings and arguments for each side of a comparison.
"""

import argparse
import json
import math
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from api import call, server
from latency import measure
from workloads import CASES, request


def documents(port, length, count, tokens, draft, *, lengths=None):
    samples = []
    for i in range(count):
        label, temp, task = CASES[i % len(CASES)]
        # Disjoint prefixes make an accidental cache switch visible.
        prefix = f"Archive number {i}. Read this station log first.\n"
        line = f"Station {i} has completed its routine equipment check.\n"

        def body(n, task=task, temp=temp, prefix=prefix, line=line, i=i):
            return dict(
                request(prefix + line * n, task, temp),
                prompt_cache_key=f"bench-{i}",
                max_tokens=tokens,
                draft=draft,
            )

        def size(n, body=body):
            return call(port, "/api/tokenize", dict(body(n), return_tokens=False))["count"]

        base = size(0)
        target = lengths[i] if lengths else length
        repetitions = max(0, round((target - base) * 100 / (size(100) - base)))
        samples.append((label, body(repetitions)))
    return samples


def run_group(pool, port, samples, phase, serial=False, validate=None):
    count = len(samples)
    start = None if serial else threading.Barrier(count + 1, timeout=30)

    def client(sample):
        name, body = sample
        if start:
            start.wait()
        return {"task": name, **measure(port, body)}

    jobs = [] if serial else [pool.submit(client, s) for s in samples]
    begin = time.perf_counter()
    if start:
        start.wait()
        results = [job.result() for job in jobs]
    else:
        results = [client(sample) for sample in samples]
    elapsed = time.perf_counter() - begin
    state = call(port, "/health")
    total = sum(x["output_tokens"] for x in results)
    first = [x["first_ms"] for x in results]
    report = {
        "phase": phase,
        "serial": serial,
        "clients": count,
        "elapsed_ms": 1000 * elapsed,
        "output_tokens": total,
        "aggregate_tps": total / elapsed,
        "first_median_ms": statistics.median(first),
        "first_p95_ms": sorted(first)[math.ceil(count * 0.95) - 1],
        "free_mib": state.get("vram_free", 0) >> 20,
        "kv_mib": state.get("kv_bytes", 0) >> 20,
        "shared_kv_mib": state.get("shared_kv_bytes", 0) >> 20,
        "requests": results,
    }
    if validate:
        validate(report)
    print(json.dumps(report), flush=True)
    print(
        f"{phase:7} {count} clients, {total} tokens, {total / elapsed:.1f} tok/s, "
        f"last first text {max(first):.1f} ms, {report['free_mib']} MiB free",
        file=sys.stderr,
        flush=True,
    )
    return [(r["sha256"], r["finish"], r["output_tokens"]) for r in results]


def edited(samples, turn):
    # Reuse the documents while changing the end of each request. All
    # streams see fresh input. The subsequent serial check reuses that
    # prompt and must sample the same text.
    updated = []
    for i, (name, body) in enumerate(samples):
        message = body["messages"][0]
        suffix = (
            f"\nRevision {turn * len(samples) + i}. "
            "Keep all earlier requirements. Be precise and include concrete details."
        )
        updated.append(
            (name, dict(body, messages=[dict(message, content=message["content"] + suffix)]))
        )
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--context", default="256K")
    parser.add_argument("--length", type=int, default=16384)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument(
        "--first-length",
        type=int,
        help="Give the first client a different document length, e.g. 1047552 with --context 1M.",
    )
    variants.add_argument(
        "--lengths", type=int, nargs="+", help="One prompt length per client, in task order."
    )
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Repeat groups after cold prefill. Set 0 for cold only.",
    )
    parser.add_argument(
        "--edits", type=int, default=0, help="Run extra rounds with fresh prompt suffixes."
    )
    parser.add_argument("--parallel", type=int)
    parser.add_argument(
        "--serial-control",
        action="store_true",
        help="Also time warm clients one at a time, retaining every client's cache.",
    )
    parser.add_argument("--draft", choices=["off", "auto", "on"], default="auto")
    args = parser.parse_args()
    extra = ["--parallel", str(args.parallel)] if args.parallel else []
    if (
        min(*args.clients, args.tokens) < 1
        or min(args.length, args.edits, args.rounds, args.first_length or 0) < 0
        or (args.lengths and (len(args.lengths) != max(args.clients) or min(args.lengths) < 1))
    ):
        parser.error("Check the lengths, client counts and number of rounds.")
    with (
        server(
            "--context", args.context, "--fast-prefill", *extra, executable=args.executable
        ) as port,
        ThreadPoolExecutor(max_workers=max(args.clients)) as pool,
    ):
        samples = documents(
            port, args.length, max(args.clients), args.tokens, args.draft, lengths=args.lengths
        )
        if args.first_length is not None:
            samples[0] = documents(port, args.first_length, 1, args.tokens, args.draft)[0]
        warm = documents(port, 1024, 1, 32, args.draft)
        measure(port, warm[0][1])
        reference = []
        for count in sorted(set(args.clients)):
            call(port, "/api/engine", {"action": "clear"})
            current = run_group(pool, port, samples[:count], "cold")
            assert current[: len(reference)] == reference, "Output changed with concurrency"
            reference = current
            for _ in range(args.rounds):
                repeat = run_group(pool, port, samples[:count], "repeat")
                assert repeat == reference, "Identical requests produced different output"
                if args.serial_control and count > 1:
                    sequential = run_group(pool, port, samples[:count], "serial", serial=True)
                    assert sequential == reference, "Serial replies diverged from the batch"
            for i in range(args.edits):
                current = edited(samples[:count], i)
                parallel = run_group(pool, port, current, "edit")
                sequential = run_group(pool, port, current, "replay", serial=True)
                assert sequential == parallel, "Follow-up diverged from the individual replay"


if __name__ == "__main__":
    main()
