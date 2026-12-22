"""Summarize completed Glimmer requests or compare two idle server snapshots."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from statistics import median

DEFAULT_LOG = Path(__file__).resolve().parents[1] / "build/server.log"
REQUEST = re.compile(
    r"^(?:chat)?cmpl-\d+-\d+\s+(?:slot \d+\s+)?"
    r"(\d+) prompt \((\d+) cached, ([0-9.]+) tok/s\), "
    r"(\d+) generated \((\d+) reasoning, ([0-9.]+) tok/s\), "
    r"[0-9.]+ s, (stop|length|tool_calls)\b"
)
LATENCY = re.compile(r"\b(first token|first text|tool ready|queued) ([0-9.]+) ms\b")


@dataclass
class Request:
    prompt: int
    cached: int
    prefill: float
    output: int
    reasoning: int
    decode: float
    reason: str
    latency: dict[str, float]


def counts(prompt, cached, output, reasoning):
    reuse = 100 * cached / prompt if prompt else 0
    print(
        f"Input     {prompt:,} tokens, {cached:,} cached ({reuse:.1f}%), {prompt - cached:,} new"
    )
    print(f"Output    {output:,} tokens, including {reasoning:,} reasoning")


def service_rate(rows, phase):
    # Invert each logged rate, rounded to 0.1 tok/s. A token in a long
    # answer should count as much as a token in a two-token probe.
    tokens = seconds = 0
    for row in rows:
        if phase == "Prefill":
            count, speed = row.prompt - row.cached, row.prefill
        else:
            # The first output token uses the prompt logits.
            count, speed = row.output - 1, row.decode
        if count > 0 and speed > 0:
            tokens += count
            seconds += count / speed
    return tokens / seconds if seconds else None, seconds


def by_context(results):
    def fmt(value):
        return f"{value:,.1f}" if value is not None else "-"

    buckets = defaultdict(list)
    for row in results:
        # Each power-of-two upper bound is inclusive, starting at 8K.
        limit = 1 << max(13, (row.prompt - 1).bit_length())
        buckets[limit].append(row)
    cold = sum(row.cached == 0 for row in results)
    partial = [row.prompt - row.cached for row in results if 0 < row.cached < row.prompt]
    full = len(results) - len(partial) - cold
    print(f"Cache     {cold:,} cold, {len(partial):,} partial, {full:,} full prompt hits")
    if partial:
        print(
            f"New input on partial hits    {sum(n <= 128 for n in partial):,} with 1–128, "
            f"{sum(128 < n <= 2048 for n in partial):,} with 129–2,048, "
            f"{sum(n > 2048 for n in partial):,} with over 2,048 tokens"
        )
    print("\nPrompt size in tokens (K = 1,024). Rates in tok/s, median delays in ms.")
    print(
        "   Prompt range   Runs  Reused   Prefill    Output    Decode   1st token    1st text"
    )
    for limit, rows in sorted(buckets.items()):
        low = "0" if limit == 8192 else f">{limit // 2048}K"
        high = "1M" if limit == 1048576 else f"{limit // 1024}K"
        prompt = sum(r.prompt for r in rows)
        reuse = 100 * sum(r.cached for r in rows) / prompt if prompt else 0
        prefill, decode = (
            fmt(service_rate(rows, phase)[0]) for phase in ("Prefill", "Decode")
        )
        delays = []
        for key in ("first token", "first text"):
            samples = [r.latency[key] for r in rows if key in r.latency]
            delays.append(fmt(median(samples) if samples else None))
        print(
            f"{low:>6} to {high:<5} {len(rows):>6,} {reuse:>6.1f}% {prefill:>9} "
            f"{sum(r.output for r in rows):>9,} {decode:>9} {delays[0]:>11} {delays[1]:>11}"
        )


def report(lines, minimum=0, last=None, grouped=False):
    results = deque(maxlen=last)
    for line in lines:
        match = REQUEST.match(line.lstrip())
        if not match:
            continue
        prompt, cached, prefill, output, reasoning, decode, reason = match.groups()
        if int(prompt) < minimum:
            continue
        latency = {k: float(v) for k, v in LATENCY.findall(line, match.end())}
        results.append(
            Request(
                int(prompt),
                int(cached),
                float(prefill),
                int(output),
                int(reasoning),
                float(decode),
                reason,
                latency,
            )
        )
    if not results:
        raise ValueError("No matching completed requests found")
    endings = Counter(row.reason for row in results)
    print(
        f"{len(results):,} completed requests, "
        + ", ".join(f"{v} {k}" for k, v in endings.items())
    )
    counts(
        sum(r.prompt for r in results),
        sum(r.cached for r in results),
        sum(r.output for r in results),
        sum(r.reasoning for r in results),
    )
    for phase in ("Prefill", "Decode"):
        rate, seconds = service_rate(results, phase)
        if rate is not None:
            print(f"{phase:<10}{rate:,.1f} tok/s over {seconds:,.2f} request-seconds")
    for key in ("queued", "first token", "first text", "tool ready"):
        ms = sorted(r.latency[key] for r in results if key in r.latency)
        if ms:
            p95 = ms[math.ceil(0.95 * len(ms)) - 1]
            print(
                f"{key.capitalize():<12}p50 {median(ms):,.1f} ms, p95 {p95:,.1f} ms ({len(ms)})"
            )
    if grouped:
        by_context(results)
        print("A dash means no measured value. Output includes reasoning.\n")
    print("Rates use rounded log timings. Overlapping requests count separately.")
    print("Use --between with two idle status snapshots for aggregate throughput.")


def snapshot(path):
    # Accept raw /health JSON as well as the launcher's status header.
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if line.lstrip().startswith("{")), None
    )
    if start is None:
        raise ValueError(f"No Glimmer status in {path}")
    data = json.loads("".join(lines[start:]))
    if data["queued"] != 0:
        raise ValueError(
            f"{path} has active or waiting requests. Capture status while idle."
        )
    return data["pid"], data["totals"]


def between(before, after):
    first, start = snapshot(before)
    second, end = snapshot(after)
    if first != second:
        raise ValueError("Status snapshots must come from the same server process")

    def change(key):
        amount = end[key] - start[key]
        if amount < 0:
            raise ValueError(
                f"{key} decreased. Check snapshot order and server restarts."
            )
        return amount

    n, cancelled, full = map(change, ("completed", "incomplete", "queue_full"))
    print(
        f"{n:,} completed requests, {cancelled:,} incomplete, {full:,} rejected by queue"
    )
    keys = ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")
    counts(*map(change, keys))
    seconds = change("busy_ms") / 1000
    if seconds:
        speed = change("completion_tokens") / seconds
        print(f"Aggregate {speed:,.1f} output tok/s over {seconds:,.2f} busy seconds")
    print(
        "Includes prefill and queue waits. Overlap counts once. Idle time is excluded."
    )


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "log",
        nargs="?",
        type=Path,
        help="Server log, default build/server.log or - for stdin",
    )
    p.add_argument(
        "--min-prompt",
        type=positive,
        help="Minimum prompt size, including cached tokens",
    )
    p.add_argument("--last", type=positive, help="Only the last N matching completions")
    p.add_argument(
        "--by-context",
        action="store_true",
        help="Break down rates and latency by prompt size",
    )
    p.add_argument(
        "--between",
        type=Path,
        nargs=2,
        metavar=("BEFORE", "AFTER"),
        help="Compare two saved outputs of ./run-glimmer.sh status instead of reading logs",
    )
    args = p.parse_args()
    try:
        if args.between:
            if args.log or args.min_prompt or args.last or args.by_context:
                p.error("Use --between on its own")
            between(*args.between)
        elif args.log == Path("-"):
            report(sys.stdin, args.min_prompt or 0, args.last, args.by_context)
        else:
            with (args.log or DEFAULT_LOG).open(
                encoding="utf-8", errors="replace"
            ) as lines:
                report(lines, args.min_prompt or 0, args.last, args.by_context)
    except (KeyError, TypeError, ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
