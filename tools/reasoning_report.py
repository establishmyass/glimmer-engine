"""Summarize visible-content timing separately from the first sampled token."""

import argparse
import json
from pathlib import Path
from statistics import median

MODES = ("direct", "low", "medium", "high", "xhigh")
TASKS = ("planning", "explanation", "code")
SEEDS = (203, 331, 479)


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = {(t, m, s) for t in TASKS for m in MODES for s in SEEDS}
    seen = {(r["task"], r["mode"], r["seed"]) for r in rows}
    if len(rows) != len(expected) or seen != expected:
        raise ValueError("Expected one run of every task, mode and seed")
    for r in rows:
        t = r["timings"]
        shown = r["first_ms"] is not None
        if not (
            r["cached"] == 0
            and r["finish"] in ("stop", "length")
            and 0 <= r["reasoning_tokens"] <= r["output_tokens"] <= 4096
            and t["first_token_ms"] > 0
            and t["load_ms"] == 0
            and t["decode_ms"] > 0
            and shown == (t["first_text_ms"] is not None)
            and shown == (r["content_events"] > 0)
            and (not shown or 0 < r["first_ms"] <= r["elapsed_ms"])
            and (not shown or t["first_token_ms"] <= t["first_text_ms"])
            and (r["mode"] != "direct" or (r["reasoning_tokens"] == 0 and shown))
        ):
            raise ValueError(f"Unexpected stream for {r['task']}, {r['mode']}, seed {r['seed']}")
    return rows


def measurements(rows, task=None):
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode and (task is None or r["task"] == task)]
        content = [r["first_ms"] for r in group if r["first_ms"] is not None]
        tokens = sum(r["output_tokens"] - 1 for r in group)
        yield {
            "mode": mode,
            "visible": len(content),
            "finished": sum(r["finish"] == "stop" for r in group),
            "count": len(group),
            "firstToken": median(r["timings"]["first_token_ms"] for r in group),
            "firstText": median(content) if content else None,
            "hidden": median(r["reasoning_tokens"] for r in group),
            "elapsed": median(r["elapsed_ms"] for r in group),
            "rate": tokens * 1000 / sum(r["timings"]["decode_ms"] for r in group),
        }


def report(rows):
    print(
        "| Mode | Visible | Finished | First token (ms) | First text (ms) | Reasoning tokens | "
        "Total (ms) | Decode tok/s |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in measurements(rows):
        first = f"{r['firstText']:,.1f}" if r["firstText"] is not None else "—"
        print(
            (
                "| {mode} | {visible}/{count} | {finished}/{count} | {firstToken:,.1f} | "
                "{first} | {hidden:,} | {elapsed:,.1f} | {rate:.1f} |"
            ).format(first=first, **r)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    report(load(parser.parse_args().file))
