"""Send short text requests at successive positions of another session's long prefill."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from api import call, server
from latency import measure
from parallel import until
from serving import documents


def exercise(port, length, probes, output, prompt_length):
    _, background = documents(port, length, 1, 64, "auto")[0]
    _, short = documents(port, prompt_length, 1, output, "auto")[0]

    def probe(k):
        return dict(short, prompt_cache_key=f"arrival-{k}")

    reference = measure(port, probe("alone"))
    print(json.dumps({"position": 0, **reference}), flush=True)
    call(port, "/api/engine", {"action": "clear"})
    with ThreadPoolExecutor(max_workers=1) as pool:
        large = pool.submit(measure, port, background)
        for i in range(1, probes + 1):
            target = length * i // (probes + 1)
            state = until(
                port,
                lambda s, target=target: (
                    large.done()
                    or any(t["active"] and t["cached_tokens"] >= target for t in s["slots"])
                ),
                limit=900,
            )
            assert not large.done(), "Document finished before probe"
            seen = max(t["cached_tokens"] for t in state["slots"] if t["active"])
            row = measure(port, probe(i))
            assert row["cached"] == 0 and row["sha256"] == reference["sha256"]
            assert row["output_tokens"] == reference["output_tokens"]
            print(json.dumps({"position": seen, **row}), flush=True)
            print(
                f"Probe at {seen:,}, first text {row['first_ms']:.2f} ms, "
                f"largest gap {row['gap_max_ms']:.2f} ms, total {row['elapsed_ms']:.2f} ms",
                file=sys.stderr,
                flush=True,
            )
        result = large.result()
        assert not result["cached"]
        state = call(port, "/health")
        print(
            json.dumps({"document": result, "priority_steps": state.get("priority_steps", 0)}),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--context", default="256K")
    parser.add_argument("--length", type=int, default=261120)
    parser.add_argument(
        "--prompt-length",
        type=int,
        default=96,
        help="Approximate size of each incoming request, including the chat template.",
    )
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if (
        args.probes < 1
        or args.tokens < 2
        or args.prompt_length < 1
        or args.length < (args.probes + 1) * 4096
    ):
        parser.error("Use at least one probe, two output tokens and enough space for the probes.")
    with server(
        "--fast-prefill", "--context", args.context, "--ram-slots", "0", executable=args.executable
    ) as port:
        exercise(port, args.length, args.probes, args.tokens, args.prompt_length)
