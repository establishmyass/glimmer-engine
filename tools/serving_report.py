"""Check concurrent streams from tests/serving.py and summarize wall-clock performance."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def signature(row):
    return [
        (r["task"], r["prompt_tokens"], r["sha256"], r["finish"], r["output_tokens"])
        for r in row["requests"]
    ]


def load(path):
    groups = defaultdict(list)
    controls = {}
    edits = {}
    origin = None
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        phase, n, requests = row["phase"], row["clients"], row["requests"]
        duration = row["elapsed_ms"]
        if (
            n < 1
            or n != len(requests)
            or duration <= 0
            or row.get("serial", False) != (phase in {"serial", "replay"})
            or sum(r["output_tokens"] for r in requests) != row["output_tokens"]
            or not math.isclose(row["aggregate_tps"], 1000 * row["output_tokens"] / duration)
        ):
            raise ValueError(f"Invalid {phase} group with {n} clients")
        for r in requests:
            if not (
                0 <= r["cached"] <= r["prompt_tokens"]
                and 0 <= r["timings"].get("forked_tokens", 0) <= r["cached"]
                and 0 < r["first_ms"] <= r["elapsed_ms"]
                and 0 <= r["gap_p95_ms"] <= r["gap_max_ms"] <= r["elapsed_ms"]
            ):
                raise ValueError(f"Invalid timing for {r['task']}")
        reply = signature(row)
        if phase == "origin" and n == 1 and not groups:
            if requests[0]["cached"] or row["shared_kv_mib"]:
                raise ValueError("Expected a cold origin")
            origin = reply
        elif phase == "fork" and n == 3 and origin and not controls:
            if not 0 < row["shared_kv_mib"] < row["kv_mib"] or any(
                r["timings"]["forked_tokens"] != r["cached"]
                or not 0 < r["prompt_tokens"] - r["cached"] < 128
                for r in requests
            ):
                raise ValueError("Wrong fork or unexpected recomputation")
            controls[4] = origin + reply
        elif phase == "cold" and not origin:
            if any(r["cached"] for r in requests):
                raise ValueError("Unexpected reuse after clearing all slots")
            if n in controls:
                raise ValueError("Expected one run per file")
            for count, expected in controls.items():
                size = min(count, n)
                if expected[:size] != reply[:size]:
                    raise ValueError("Output differed when the number of clients changed")
            controls[n] = reply
        elif phase in {"serial", "repeat"}:
            if controls.get(n) != reply:
                raise ValueError("Repeated output differs from the cold reply")
        elif phase == "edit" and n in controls and n not in edits:
            edits[n] = reply
        elif phase == "replay" and edits.pop(n, None) == reply:
            pass
        else:
            raise ValueError(f"Unexpected or mismatched {phase} group with {n} clients")
        groups[n, phase].append(row)
    if not groups or edits or not controls:
        raise ValueError("No complete run")
    return groups


def reuse_percent(fraction):
    # A few dozen new tokens in a million-token prompt can round to 100%.
    if 0.9999 < fraction < 1:
        return ">99.99%"
    return f"{fraction:.2%}"


def aggregate(rounds):
    requests = [r for row in rounds for r in row["requests"]]
    first = [r["first_ms"] for r in requests]
    duration = sum(row["elapsed_ms"] for row in rounds)
    output = sum(row["output_tokens"] for row in rounds)
    inputs = sum(r["prompt_tokens"] for r in requests)
    clients = []
    for index in range(rounds[0]["clients"]):
        replies = [row["requests"][index] for row in rounds]
        fresh = [r["prompt_tokens"] - r["cached"] for r in replies]
        clients.append(
            {
                "task": replies[0]["task"],
                "prompt": replies[0]["prompt_tokens"],
                "new": [min(fresh), max(fresh)],
                "first": median(r["first_ms"] for r in replies),
                "gap": max(r["gap_p95_ms"] for r in replies),
                "rate": 1000
                * sum(r["output_tokens"] for r in replies)
                / sum(r["elapsed_ms"] for r in replies),
            }
        )
    return {
        "rounds": len(rounds),
        "speed": output * 1000 / duration,
        "first": median(first),
        "last": max(first),
        "reuse": sum(r["cached"] for r in requests) / inputs,
        "free": min(row["free_mib"] for row in rounds),
        "clients": clients,
        "kv": max(row["kv_mib"] for row in rounds),
        "shared": min(row.get("shared_kv_mib", 0) for row in rounds),
        "seconds": duration / 1000,
        "output": output,
    }


def report(path):
    groups = load(path)
    print(f"### {path.name}\n")
    print(
        "| Clients | Phase | Rounds | Aggregate tok/s | First text p50 | Slowest first text | "
        "Prompt reuse | Min free VRAM |"
    )
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (count, phase), rounds in groups.items():
        m = aggregate(rounds)
        print(
            f"| {count} | {phase} | {m['rounds']} | {m['speed']:.1f} | {m['first']:.2f} ms | "
            f"{m['last']:.2f} ms | {reuse_percent(m['reuse'])} | {m['free']:,} MiB |"
        )
    print()
    return {n: signature(rows[0]) for (n, phase), rows in groups.items() if phase == "cold"}


def overlap(path, reference):
    groups = defaultdict(list)
    observed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        count = row["clients"]
        replies = row["replies"]
        cold = row["document"]
        previous = row.get("previous", 0)
        clients = [r.get("client", i) for i, r in enumerate(replies)]
        sustained = row.get("sustain", False)
        if (
            count < 1
            or set(clients) != set(range(count))
            or (not sustained and len(replies) != count)
            or not max(0, previous - 16) <= cold["cached"] <= previous
            or any(r["cached"] != r["prompt_tokens"] for r in replies)
            or row["trial"] != len(groups[count, sustained])
            or not 0 < row["warm_ms"] <= row["elapsed_ms"]
            or not math.isclose(
                row["warm_tps"], 1000 * sum(r["output_tokens"] for r in replies) / row["warm_ms"]
            )
        ):
            raise ValueError("Unexpected cache state, timing or trial number")
        for i, r in zip([-1, *clients], [cold, *replies]):
            key = (i, r["prompt_tokens"])
            result = (r["sha256"], r["finish"], r["output_tokens"])
            if observed.setdefault(key, result) != result:
                raise ValueError(f"Output mismatch in {path} for client {i}")
        groups[count, sustained].append(row)
    if not groups:
        raise ValueError("No complete run")
    if reference and reference != observed:
        raise ValueError(f"Workloads or replies changed in {path}")
    reference.update(observed)
    print(f"### {path.name}\n")
    print(
        "| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (n, sustained), trials in groups.items():
        duration = sum(row["warm_ms"] for row in trials)
        speed = sum(r["output_tokens"] for row in trials for r in row["replies"]) * 1000 / duration
        first = median(row["document"]["first_ms"] for row in trials) / 1000
        gap = max(r["gap_p95_ms"] for row in trials for r in row["replies"])
        packed = sum(row["document"]["timings"]["batched_prompt_steps"] for row in trials)
        steps = sum(row["document"]["timings"]["prompt_steps"] for row in trials)
        replies = sum(len(row["replies"]) for row in trials)
        mode = " sustained" if sustained else ""
        print(
            f"| {n}{mode} | {len(trials)} | {replies} | {speed:.1f} | {gap:.2f} ms | {first:.2f} s | {packed}/{steps} |"
        )
    print()
    return {k: len(v) for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlap", action="store_true", help="Compare tests/overlap.py runs.")
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    reference = {}
    for path in args.paths:
        if args.overlap:
            overlap(path, reference)
        else:
            report(path)
