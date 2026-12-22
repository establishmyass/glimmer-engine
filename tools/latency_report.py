"""Check and compare local HTTP streaming measurements from tests/latency.py."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

FIELDS = ("first_ms", "gap_p95_ms", "gap_max_ms", "elapsed_ms")


def load(path, hashes):
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as source:
        for line in source:
            data = json.loads(line)
            n, phase = data["prompt_tokens"], data["phase"]
            key = (n, phase)

            def check(condition, message, row=key):
                if not condition:
                    raise ValueError(f"{path}, {row} {message}")

            check(phase in {"reload", "uncached", "reused"}, "unknown phase")
            if phase == "reused":
                check(n - 1 <= data["cached"] <= n, "prompt was not reused")
            else:
                check(data["cached"] == 0, "unexpected prefix reuse")
            check(n > 0 and data["content_events"] >= 2, "incomplete stream")
            for f in FIELDS:
                check(math.isfinite(data[f]) and 0 <= data[f] < 7200000, f"invalid {f}")
            check(0 < data["first_ms"] < data["elapsed_ms"], "invalid first-text latency")
            check(data["gap_p95_ms"] <= data["gap_max_ms"], "invalid gap percentiles")
            fingerprint = (data["output_tokens"], data["sha256"])
            check(hashes.setdefault(n, fingerprint) == fingerprint, "reply or token count changed")
            groups[key].append(data)
    if not groups:
        raise ValueError(f"{path} contains no samples")
    return {
        key: (len(rows), *(statistics.median(row[f] for row in rows) for f in FIELDS))
        for key, rows in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    hashes = {}
    current = load(args.results, hashes)
    baseline = load(args.baseline, hashes) if args.baseline else None
    if baseline is not None and baseline.keys() != current.keys():
        raise ValueError("Baseline and current measurements must cover the same conditions")
    print("| Prompt | State | Runs | First text (ms) | P95 gap (ms) | Max gap (ms) | Total (ms) |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
    for key, stats in current.items():
        n, phase = key
        cells = []
        if baseline and baseline[key][0] != stats[0]:
            raise ValueError(f"Different sample counts at {key}")
        for i, value in enumerate(stats[1:], 1):
            prior = f"{baseline[key][i]:,.2f} → " if baseline else ""
            cells.append(f"{prior}{value:,.2f}")
        print(f"| {n:,} | {phase} | {stats[0]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
