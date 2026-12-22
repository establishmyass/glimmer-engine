"""Build a standalone, offline comparison of the two 4090 context runs."""

import argparse
import json
from pathlib import Path

from context_report import load
from latency_report import load as load_latency
from reasoning_report import TASKS
from reasoning_report import load as load_effort
from reasoning_report import measurements as effort_measurements
from retrieval_report import load as load_retrieval
from workload_report import load as load_workloads
from workload_report import measurements


def series(path, gumbel=False):
    fields = (
        "prefill_tps",
        "last_512_tps",
        "decode_off_tps",
        "prose_auto_tps",
        "code_auto_tps",
        "prefill_s",
        "last_512_ms",
        "prose_off_tps",
        "code_off_tps",
    )
    rows = load(path, through=1048064, gumbel=gumbel)
    return {r["prompt_tokens"]: [round(r[k], 4) for k in fields] for r in rows}


def delays(before, after):
    hashes = {}
    previous, current = (load_latency(path, hashes) for path in (before, after))
    if previous.keys() != current.keys():
        raise ValueError("Missing latency conditions")
    rows = []
    for key in sorted(current):
        old, new = previous[key], current[key]
        if old[0] != new[0]:
            raise ValueError(f"Different sample counts at {key}")
        rows.append([*key, old[0], old[1:], new[1:]])
    return rows


def recall(paths):
    by_prompt = {}
    for path in paths:
        (ledger, length, seed), mode, questions, cells = load_retrieval(path)
        if not ledger:
            raise ValueError("Supply paired linked-record evaluations")
        pair = by_prompt.setdefault((length, seed), {})
        if mode in pair:
            raise ValueError(f"Duplicate result at {length}")
        with path.open(encoding="utf-8") as stream:
            next(stream)
            seconds = json.loads(next(stream))["prompt_ms"] / 1000
        pair[mode] = (questions, cells, seconds)
    out = []
    for (length, seed), pair in sorted(by_prompt.items()):
        reference = pair.get((False, False))
        if len(pair) < 2 or not reference or any(r[0] != reference[0] for r in pair.values()):
            raise ValueError(f"Expected reference and matching questions at {length}")
        out.append(
            [length, seed, [[*cells, seconds] for _, (_, cells, seconds) in sorted(pair.items())]]
        )
    return out


def render(before, after, latency=None, workloads=None, retrieval=None, reasoning=None):
    baseline, current = series(before), series(after)
    data = [[n, baseline[n], current[n]] for n in current]
    with after.open(encoding="utf-8") as stream:
        sampled = "gumbel" in json.loads(next(stream))
    if sampled:
        browser = series(after, gumbel=True)
        for row in data:
            row.append(browser[row[0]])
    effort = []
    if reasoning:
        rows = load_effort(reasoning)
        effort = [[task or "all", list(effort_measurements(rows, task))] for task in (None, *TASKS)]
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    for label, values in (
        ("SERIES", data),
        ("DELAYS", delays(*latency) if latency else []),
        ("EFFORT", effort),
        ("RECALL", recall(retrieval) if retrieval else []),
        ("WORKLOADS", list(measurements(load_workloads(workloads))) if workloads else []),
    ):
        encoded = json.dumps(values, separators=(",", ":"), allow_nan=False)
        template = template.replace(f"@@{label}@@", encoded.replace("<", "\\u003c"))
    return template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--latency", type=Path, nargs=2, metavar=("BASELINE", "CURRENT"))
    parser.add_argument("--reasoning", type=Path)
    parser.add_argument("--workloads", type=Path)
    parser.add_argument("--retrieval", type=Path, nargs="+", metavar="LINKED_RECORDS")
    args = parser.parse_args()
    html = render(
        args.baseline, args.current, args.latency, args.workloads, args.retrieval, args.reasoning
    )
    args.out.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
