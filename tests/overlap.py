"""Time a document arriving during other streams, optionally on top of a long chat."""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from api import call, server
from latency import measure
from parallel import until
from serving import documents


def signature(r):
    return r["prompt_tokens"], r["sha256"], r["output_tokens"], r["finish"]


def run(port, args):
    chats = documents(port, args.warm_length, max(args.clients), args.tokens, "auto")
    _, doc = documents(port, args.length, 4, args.doc_tokens, "auto")[-1]
    if args.prefix:
        _, prefix = documents(port, args.prefix, 4, 1, "auto")[-1]
        doc["messages"] = [
            *prefix["messages"],
            {"role": "assistant", "content": "Ready for the next document."},
            *doc["messages"],
        ]
    expected = [signature(measure(port, body)) for _, body in chats]
    control = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count in args.clients:
            # A previous run with fewer clients may have evicted one
            # of these named sessions. Refresh outside the timed region.
            for _, body in chats[:count]:
                measure(port, dict(body, max_tokens=16))
            for trial in range(args.rounds):
                # Pay for a previous turn outside the overlap interval.
                key = f"new-{count}-{trial}"
                previous = 0
                if args.prefix:
                    prime = dict(prefix, stream=False, prompt_cache_key=key)
                    prime.pop("stream_options", None)
                    start_reply = call(port, "/v1/chat/completions", prime, timeout=3600)
                    previous = start_reply["usage"]["prompt_tokens"]
                start = threading.Barrier(count + 1, timeout=15)
                done = threading.Event()

                def stream(body, start=start, done=done):
                    start.wait()
                    results = [measure(port, body)]
                    while args.sustain and not done.is_set():
                        results.append(measure(port, body))
                    return results

                jobs = [pool.submit(stream, body) for _, body in chats[:count]]
                begin = time.perf_counter()
                start.wait()
                try:
                    until(port, lambda s, count=count: s["decoding"] == count)
                    document = dict(doc, prompt_cache_key=key)
                    upload = pool.submit(measure, port, document)
                    if args.sustain:
                        upload.result()
                finally:
                    done.set()
                groups = [job.result() for job in jobs]
                warm_ms = 1000 * (time.perf_counter() - begin)
                cold = upload.result()
                total_ms = 1000 * (time.perf_counter() - begin)
                replies = [dict(r, client=i) for i, group in enumerate(groups) for r in group]
                assert previous - 16 <= cold["cached"] <= previous
                if control is None:
                    control = signature(cold)
                assert signature(cold) == control
                assert all(r["cached"] == r["prompt_tokens"] for r in replies)
                assert all(signature(r) == expected[r["client"]] for r in replies)
                rate = 1000 * sum(r["output_tokens"] for r in replies) / warm_ms
                gap = max(r["gap_p95_ms"] for r in replies)
                row = {
                    "clients": count,
                    "sustain": args.sustain,
                    "trial": trial,
                    "previous": previous,
                    "warm_ms": warm_ms,
                    "elapsed_ms": total_ms,
                    "warm_tps": rate,
                    "slowest_p95_ms": gap,
                    "replies": replies,
                    "document": cold,
                }
                print(json.dumps(row), flush=True)
                t = cold["timings"]
                print(
                    f"{count} warm at {rate:.1f} tok/s, slowest p95 gap {gap:.1f} ms, "
                    f"document {cold['prompt_tokens']:,} tokens in {cold['first_ms'] / 1000:.2f} s, "
                    f"{t['batched_prompt_steps']}/{t['prompt_steps']} shared passes",
                    file=sys.stderr,
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", default="build/glimmer")
    p.add_argument("--length", type=int, default=65536)
    p.add_argument(
        "--prefix", type=int, default=0, help="Prime an earlier turn before the timed document."
    )
    p.add_argument("--warm-length", type=int, default=16384)
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--doc-tokens", type=int, default=64)
    p.add_argument("--clients", type=int, nargs="+", choices=[1, 2, 3], default=[1, 3])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--context", default="256K")
    p.add_argument(
        "--sustain", action="store_true", help="Repeat warm requests until the document finishes."
    )
    args = p.parse_args()
    with server(
        "--fast-prefill", "--ram-slots", "0", "--context", args.context, executable=args.executable
    ) as port:
        run(port, args)
