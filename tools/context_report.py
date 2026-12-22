"""Check glimmer-context-bench JSON lines and print a Markdown or CSV summary."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

median = statistics.median


def summarize(record, rounds):
    """Recalculate all throughput from elapsed times and check the underlying runs."""
    n = record["tokens"]

    def ensure(valid, msg):
        if not valid:
            raise ValueError(f"{n:,} prompt tokens. {msg}")

    def compare(a, b):
        ensure(math.isclose(a, b, rel_tol=1e-9), f"Reported {a} and recomputed {b} differ")

    runs = record["runs"]
    ensure(n + 129 <= record.get("capacity", 1048576) <= 1048576, "Invalid context size")
    expected = {
        (q, m, r) for q in ("code", "prose") for m in ("auto", "off") for r in range(1, rounds + 1)
    }
    seen = {(r["task"], r["mode"], r["round"]) for r in runs}
    ensure(seen == expected and len(seen) == len(runs), "Missing or duplicate timing sample")
    for run in runs:
        ensure(run["output_tokens"] == 129 and run["finish"] == "length", "Expected 128 decode steps")
        ensure(run["tail_ms"] > 0 and run["decode_ms"] > 0, "Nonpositive elapsed time")
        compare(run["decode_tps"], 128000 / run["decode_ms"])
        ensure(0 <= run.get("lookup_blocks", 0) <= run["blocks"], "Invalid lookup block count")
        ensure(0 <= run.get("lookup_tokens", 0) <= run["verified"], "Invalid lookup token count")
        if run["mode"] == "auto":
            ensure(0 < run["blocks"] <= run["verified"] <= 128, "Invalid draft counts")
        else:
            ensure(run["blocks"] == run["verified"] == 0, "Draft used in baseline")

    last_s = median(r["tail_ms"] for r in runs) / 1000
    full_s = record["prefix_s"] + last_s
    off = median(r["decode_tps"] for r in runs if r["mode"] == "off")
    compare(record["prefill_s"], full_s)
    compare(record["prefill_tps"], n / full_s)
    compare(record["tail_tps"], 512 / last_s)
    compare(record["off_tps"], off)
    row = {
        "prompt_tokens": n,
        "prefill_tps": n / full_s,
        "last_512_tps": 512 / last_s,
        "decode_off_tps": off,
        "prefill_s": full_s,
        "last_512_ms": last_s * 1000,
    }
    for task in ("prose", "code"):
        ensure(record[task]["generated"] == 129, "Output count mismatch")
        for mode in ("auto", "off"):
            batch = [r for r in runs if (r["task"], r["mode"]) == (task, mode)]
            speed = median(r["decode_tps"] for r in batch)
            compare(record[task][mode], speed)
            row[f"{task}_{mode}_tps"] = speed
            if mode == "auto":
                row[f"{task}_draft_positions"] = median(r["verified"] for r in batch)
                row[f"{task}_tokens_per_block"] = median(r["verified"] / r["blocks"] for r in batch)
    return row


def load(path, through=None, rounds=3, first=512, gumbel=False):
    rows = []
    prev_s = -1
    if not 1 <= rounds <= 50:
        raise ValueError("Expected 1 to 50 rounds")
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record["prefix_s"] <= prev_s:
                raise ValueError("Prefix time must increase with the number of tokens")
            prev_s = record["prefix_s"]
            baseline = summarize(record, rounds)
            if "gumbel" not in record:
                if gumbel:
                    raise ValueError("No Gumbel measurements. Run with --include-gumbel.")
                rows.append(baseline)
                continue
            other = record["gumbel"]
            if (
                any(
                    other[field] != record[field] for field in ("tokens", "capacity", "prefix_s", "seed")
                )
                or other["sampler"] != "gumbel"
                or other["prose"]["temperature"] != 1
                or other["code"]["temperature"] != 1
            ):
                raise ValueError("Mismatched Gumbel benchmark conditions")
            sampled = summarize(other, rounds)
            rows.append(sampled if gumbel else baseline)
    if not rows:
        raise ValueError("No completed checkpoints")
    limit = through if through is not None else rows[-1]["prompt_tokens"]
    if not 512 <= first <= limit <= 1048064 or first % 512 or limit % 512:
        raise ValueError("Expected checkpoint bounds in multiples of 512 from 512 to 1048064")
    checkpoints = [2**k for k in range(9, 20)] + [786432]
    wanted = [n for n in checkpoints if first <= n < limit] + [limit]
    if [r["prompt_tokens"] for r in rows] != wanted:
        raise ValueError(f"Expected checkpoints {wanted}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="JSONL output of glimmer-context-bench")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--first", type=int, default=512, help="skip shorter checkpoints")
    parser.add_argument("--through", type=int, help="require the specified last prompt length")
    parser.add_argument("--csv", action="store_true", help="include unrounded timings and draft details")
    parser.add_argument("--gumbel", action="store_true", help="show the optional temperature 1 trials")
    args = parser.parse_args()
    rows = load(args.results, args.through, args.rounds, args.first, args.gumbel)
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    print("| Prompt tokens | Prefill | Last 512 | Decode off | Auto prose | Auto code | Prefill time |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            "| {prompt_tokens:,} | {prefill_tps:,.0f} | {last_512_tps:,.0f} | {decode_off_tps:.1f} | "
            "{prose_auto_tps:.1f} | {code_auto_tps:.1f} | {prefill_s:,.2f} s |".format(**r)
        )


if __name__ == "__main__":
    main()
