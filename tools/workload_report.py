"""Validate paired streams and compute total timed tokens divided by total time."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            level, mode, task = row["level"], row["draft"], row["task"]
            key = task, mode
            timed = row["output_tokens"] - 1
            metrics = row["timings"]
            if (
                key in groups[level]
                or mode not in ("auto", "off")
                or abs(level - row["prompt_tokens"]) >= 128
                or not 1 <= timed <= 383
                or not 0 < metrics["decode_ms"] < row["elapsed_ms"]
                or not 0 < row["first_ms"] < row["elapsed_ms"]
                or not 0 <= row["cached"] <= row["prompt_tokens"]
                or not 0 <= row["gap_p95_ms"] <= row["gap_max_ms"] <= row["elapsed_ms"]
                or bool(metrics["draft_blocks"]) != (mode == "auto")
                or metrics["sparse_prefill_tokens"]
                or not math.isclose(
                    metrics["tokens_per_second"], 1000 * timed / metrics["decode_ms"], rel_tol=1e-6
                )
            ):
                raise ValueError(f"Invalid timing at {level} for {task}, {mode}")
            groups[level][key] = row
    if not groups:
        raise ValueError("No samples")
    tasks = {key[0] for key in next(iter(groups.values()))}
    for level, group in groups.items():
        if len(tasks) != 8 or group.keys() != {(t, m) for t in tasks for m in ("auto", "off")}:
            raise ValueError(f"Expected eight complete pairs at {level}")
        for task in tasks:
            before, after = (group[task, m] for m in ("off", "auto"))
            for name in (
                "temperature", "sha256", "prompt_tokens", "output_tokens", "reasoning_tokens", "finish"
            ):
                if before[name] != after[name]:
                    raise ValueError(f"Different {name} at {level} for {task}")
    return groups


def measurements(groups):
    for level, group in sorted(groups.items()):
        tasks = [task for task, mode in group if mode == "auto"]
        code = [task for task in tasks if group[task, "auto"]["temperature"] == 0]
        sampled = [t for t in tasks if t not in code]
        if len(code) != 3:
            raise ValueError("Expected three greedy tasks and five sampled ones")
        prompts = [group[t, "auto"]["prompt_tokens"] for t in tasks]
        new = [r for r in group.values() if 0 < r["prompt_tokens"] - r["cached"] <= 128]
        repeats = [r for r in group.values() if r["prompt_tokens"] == r["cached"]]
        if not new or not repeats:
            raise ValueError(f"No cached prompts at {level}")
        extended = [r for r in group.values() if r["prompt_tokens"] - r["cached"] > 128]
        growth = None
        if extended:
            if len(extended) != 1 or extended[0] is not next(iter(group.values())):
                raise ValueError(f"Unexpected cache loss at {level}")
            first = extended[0]
            fresh = first["prompt_tokens"] - first["cached"]
            timing = first["timings"]
            ms = timing["prompt_ms"]
            if not 0 < ms <= first["first_ms"] or not math.isclose(
                fresh * 1000 / ms, timing["prompt_tokens_per_second"], rel_tol=1e-6
            ):
                raise ValueError(f"Inconsistent growth timing at {level}")
            growth = {
                "fresh": fresh,
                "cached": first["cached"],
                "seconds": ms / 1000,
                "rate": fresh * 1000 / ms,
            }
        tokens = [r["prompt_tokens"] - r["cached"] for r in new]
        rows = []
        for name, subset in [("All tasks", tasks), ("Code", code), ("Sampled", sampled)] + [
            (t, [t]) for t in tasks
        ]:
            timed = sum(group[t, "auto"]["output_tokens"] - 1 for t in subset)
            speeds = [
                timed * 1000 / sum(group[t, mode]["timings"]["decode_ms"] for t in subset)
                for mode in ("off", "auto")
            ]
            rows.append([name, timed, *speeds])
        yield {
            "level": level,
            "growth": growth,
            "prompts": f"{min(prompts):,}–{max(prompts):,}",
            "rates": rows,
            "questions": len(new),
            "suffix": f"{min(tokens)}–{max(tokens)}",
            "first": median(r["first_ms"] for r in new),
            "repeats": len(repeats),
            "repeat": median(r["first_ms"] for r in repeats),
            "gap": median(r["gap_p95_ms"] for r in group.values() if r["draft"] == "auto"),
        }


def summarize(groups):
    for row in measurements(groups):
        overall, code, sampled = row["rates"][:3]
        _, total, off, auto = overall
        yield (
            f"| {row['prompts']} | {total:,} | {off:.1f} | {auto:.1f} | "
            f"{code[3]:.1f} | {sampled[3]:.1f} | {auto / off:.2f}× |"
        )


def followups(groups):
    for row in measurements(groups):
        yield (
            "| {level:,} | {questions} | {suffix} | {first:.2f} | {repeats} | {repeat:.2f} | {gap:.2f} |"
        ).format(**row)


def growth(groups):
    for row in measurements(groups):
        if entry := row["growth"]:
            yield (
                f"| {row['level']:,} | {entry['cached']:,} | {entry['fresh']:,} | "
                f"{entry['seconds']:.2f} s | {entry['rate']:,.0f} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    data = load(parser.parse_args().file)
    print("| Prompt tokens | Timed tokens | Off | Auto | Code | Sampled | Speedup |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(*summarize(data), sep="\n")
    print(
        "\n| Target | Follow-ups | New tokens | First text (ms) | Repeats | First text (ms) | Auto P95 gap (ms) |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(*followups(data), sep="\n")
    if stages := list(growth(data)):
        print("\n| Target | Reused | Evaluated | Prefill time | New input tok/s |")
        print("| ---: | ---: | ---: | ---: | ---: |")
        print(*stages, sep="\n")
