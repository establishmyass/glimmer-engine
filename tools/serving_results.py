"""Check paired RTX 4090 serving logs, including outputs, and print Markdown tables."""

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import median
from urllib.parse import quote

import agent_report
import bench_serving
import retrieval_report
import serving_report
import workload_report


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_runs(folder):
    index = folder / "runs.jsonl"
    if not index.exists():
        return  # Older collections of logs have no benchmark manifest.
    with index.open(encoding="utf-8") as runs:
        fingerprint = json.loads(runs.readline())["sha256"]
        done = bench_serving.completed(runs, folder, fingerprint)
    if done != set(bench_serving.CASES):
        missing = ", ".join(sorted(set(bench_serving.CASES) - done))
        raise ValueError(f"Incomplete benchmark in {folder}, missing {missing}")
    verification = folder / "verification.json"
    if verification.exists():
        qa = json.loads(verification.read_text(encoding="utf-8"))
        if qa["executable_sha256"] != fingerprint:
            raise ValueError("Benchmarks and integration checks used different executables")
        for key, file in (("session_soak", "soak.jsonl"), ("separate_questions", "soak-separate.jsonl")):
            if key not in qa:
                continue
            soak = qa[key]
            path = folder / file
            if hashlib.sha256(path.read_bytes()).hexdigest() != soak["sha256"]:
                raise ValueError("Changed session stress test results")
            rounds = read(path)
            if (
                not rounds
                or len(rounds) != soak["cycles"]
                or sum(r["verified"] for r in rounds) != soak["requests_verified"]
                or sum(r["changes"]["incomplete"] for r in rounds) != soak["stream_interruptions"]
                or rounds[-1]["restores"] != soak["restores"]
            ):
                raise ValueError("Inconsistent session stress test totals")
    gpu = folder / "gpu-samples.json"
    if gpu.exists():
        samples = json.loads(gpu.read_text(encoding="utf-8"))
        groups = samples["groups"]
        if (
            samples["executable_sha256"] != fingerprint
            or len(groups) != len(done)
            or {r["case"] for r in groups if r["samples"] > 0} != done
        ):
            raise ValueError("GPU observations belong to another build or omit workloads")
    print(f"Checked the arguments and result hashes of {len(done)} workloads.\n")


def paired(report, paths):
    left, right = (report(p) for p in paths)
    if left != right:
        raise ValueError(f"Outputs or workload changed between {paths[0]} and {paths[1]}")


def retrieval(path):
    key, mode, questions, cells = retrieval_report.load(path)
    meta, first, *rest, totals = read(path)
    if not key[0] or mode != (False, True):
        raise ValueError("Expected a fast, nonsparse ledger run")
    print(
        f"{path.name} took {first['prompt_ms'] / 1000:.2f} s for {first['prompt']:,} input tokens "
        f"at {first['prefill_tps']:,.1f} tok/s. Numeric {cells[-2]}, exact {cells[-1]}."
    )
    return (
        meta,
        questions,
        [(r["prompt"], r["generated"], r["answer"]) for r in [first, *rest]],
        totals,
    )


def workloads(path):
    groups = workload_report.load(path)
    print(f"\n### {path.name}\n")
    print("| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in workload_report.measurements(groups):
        _, _, off, auto = m["rates"][0]
        print(
            f"| {m['prompts']} | {off:.1f} | {auto:.1f} | {m['rates'][1][3]:.1f} | {m['rates'][2][3]:.1f} "
            f"| {m['suffix']} | {m['first']:.2f} ms | {m['repeat']:.2f} ms | {m['gap']:.2f} ms |"
        )
    print()
    growth = list(workload_report.growth(groups))
    if growth:
        print("| Target | Reused | Evaluated | Prefill | New input tok/s |")
        print("| ---: | ---: | ---: | ---: | ---: |")
        print(*growth, sep="\n")
        print()
    return {(level, k): result(r) for level, group in groups.items() for k, r in group.items()}


def result(row):
    return (
        row.get("temperature"),
        row["prompt_tokens"],
        row["output_tokens"],
        row["reasoning_tokens"],
        row["sha256"],
        row["finish"],
    )


def speed(timing, tokens):
    rate = 1000 * (tokens - 1) / timing["decode_ms"]
    if rate <= 0 or not math.isclose(rate, timing["tokens_per_second"], rel_tol=1e-6):
        raise ValueError("Inconsistent decode timing")
    return rate


def sampling(path):
    baseline = {}
    rates = defaultdict(list)
    for row in read(path):
        k = row["k"], row["method"], row["penalty"]
        if (
            row["j"] != len(rates[k])
            or row["cached"] != row["prompt_tokens"]
            or baseline.setdefault(k, result(row)) != result(row)
        ):
            raise ValueError(f"Inconsistent sampling results for {k}")
        rates[k].append(speed(row["timings"], row["output_tokens"]))
    if (
        set(rates)
        != {
            (k, method, penalty)
            for k in [64, 257, 1024, 0]
            for method, penalty in [("cdf", 0), ("gumbel", 0), ("gumbel", 0.07)]
        }
        or len({len(r) for r in rates.values()}) != 1
    ):
        raise ValueError("Missing sampling cases or unequal trial count")
    print(f"### {path.name}\n")
    print("| Top-k | Method | Frequency penalty | Rounds | Median decode tok/s |")
    print("| ---: | --- | ---: | ---: | ---: |")
    for (k, method, penalty), values in rates.items():
        print(f"| {k} | {method} | {penalty} | {len(values)} | {median(values):.1f} |")
    print()
    return baseline


def repetition(path):
    expected = {}
    rates = defaultdict(dict)
    for row in read(path):
        name, mode = row["case"], row["draft"]
        reply = row["sha256"], row["output"], row["finish"]
        if (
            mode in rates[name]
            or not 0 <= row["repeat_tokens"] < row["output"]
            or (mode == "auto") != (row["repeat_tokens"] > 0)
            or expected.setdefault(name, reply) != reply
        ):
            raise ValueError(f"Inconsistent repetition results for {name}")
        rates[name][mode] = speed(row, row["output"])
    if set(rates) != {"numbered", "table", "edit", "source"} or any(
        set(row) != {"off", "on", "auto"} for row in rates.values()
    ):
        raise ValueError("Missing repetition cases")
    print(f"### {path.name}\n")
    print("| Case | Tokens | Off | On | Auto |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, s in rates.items():
        print(
            f"| {name} | {expected[name][1]} | {s['off']:.1f} | {s['on']:.1f} | {s['auto']:.1f} |"
        )
    print()


def live_branches(path, target, separate):
    runs = read(path)
    if [r["share"] for r in runs] != ([False, True] if separate else [True]):
        raise ValueError(f"Missing live branch trials in {path}")
    print(f"### {path.name}\n")
    print("| Shared | Evaluated | Last first text | Wall time | Physical target KV |")
    print("| --- | ---: | ---: | ---: | ---: |")
    groups = {}
    for row in runs:
        shared = row["share"]
        replies = row["requests"]
        if serving_report.signature(row) != target or shared != bool(row["shared_kv_mib"]):
            raise ValueError(f"Live branch replies or memory counters differ in {path}")
        evaluated = 0
        first = max(r["submitted_ms"] + r["first_ms"] for r in replies)
        if not 0 < first < row["elapsed_ms"]:
            raise ValueError(f"Invalid group timing in {path}")
        for i, r in enumerate(replies):
            fresh = r["prompt_tokens"] - r["cached"]
            if (
                r["timings"]["forked_tokens"] != r["cached"]
                or r["timings"]["live_fork"] != bool(shared and i)
                or (shared and i and not (0 < fresh < 128 and r["timings"]["queue_ms"] > 0))
                or ((not shared or not i) and r["cached"])
            ):
                raise ValueError(f"Unexpected prefix reuse in {path}")
            evaluated += fresh
        physical = row["kv_mib"] - row["shared_kv_mib"]
        summary = {**row, "output_tokens": sum(r["output_tokens"] for r in replies)}
        groups["live" if shared else "independent"] = serving_report.aggregate([summary])
        print(
            f"| {'Yes' if shared else 'No'} | {evaluated:,} | {first / 1000:.2f} s "
            f"| {row['elapsed_ms'] / 1000:.2f} s | {physical:,} MiB |"
        )
    print()
    return groups


def branches(folder, level):
    path = folder / f"final-shared-{level}.jsonl"
    groups = serving_report.load(path)
    # Compare all four streams to the independently evaluated tasks on
    # the exact same seeded ledger, including output length and finish.
    rows = read(folder / f"final-{level}-decode.jsonl")
    target = [
        (r["task"], r["prompt_tokens"], r["sha256"], r["finish"], r["output_tokens"])
        for r in rows
        if r["draft"] == "auto"
    ]
    if {k: len(v) for k, v in groups.items()} != {
        (1, "origin"): 1,
        (3, "fork"): 1,
        (4, "repeat"): 3,
        (4, "serial"): 3,
        (4, "edit"): 2,
        (4, "replay"): 2,
    }:
        raise ValueError(f"Incomplete shared prompt trials in {path}")
    if serving_report.signature(groups[4, "repeat"][0]) != target[:4]:
        raise ValueError(f"Forked replies differ from unshared replies in {path}")
    live = live_branches(folder / f"final-live-{level}.jsonl", target[:4], level == "256k")
    sessions = {phase: serving_report.aggregate(log) for (_, phase), log in groups.items()}
    sessions["cold"] = sessions.pop("fork")
    if any(not v["shared"] for name, v in sessions.items() if name != "origin"):
        raise ValueError("Missing page sharing")
    serving_report.report(path)
    return {**sessions, **live}


def readers(path):
    groups = serving_report.load(path)
    (group,) = groups[4, "cold"]
    first = sorted(r["first_ms"] / 1000 for r in group["requests"])
    waits = " | ".join(f"{v:.2f}" for v in first)
    print(f"### {path.name} · Cold requests in seconds\n")
    print("| First text, earliest | Second | Third | Latest | Median | Group time |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    print(f"| {waits} | {median(first):.2f} | {group['elapsed_ms'] / 1000:.2f} |\n")
    return serving_report.signature(group)


def burst(path):
    groups = serving_report.load(path)
    ram = 5 if path.stem.endswith("-5") else 2
    trials = []
    if {k: len(v) for k, v in groups.items()} != {(9, "cold"): 1, (9, "repeat"): 2}:
        raise ValueError(f"Incomplete nine-client run in {path}")
    print(f"### {path.name} · Four active and five waiting\n")
    print(
        "| Phase | Rounds | Output/s | Reuse | First text p50 | Last first text | Longest queue wait | Parked |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (_, phase), logs in groups.items():
        m = serving_report.aggregate(logs)
        waits = []
        for row in logs:
            totals = row["totals"]
            requests = row["requests"]
            if (
                row["ram_slots"] != ram
                or totals["completed"] != 9
                or totals["completion_tokens"] != row["output_tokens"]
                or totals["cached_tokens"] != sum(r["cached"] for r in requests)
                or totals["prompt_tokens"] != sum(r["prompt_tokens"] for r in requests)
                or totals["incomplete"]
                or totals["queue_full"]
                or not 0 < totals["busy_ms"] <= row["elapsed_ms"] + 10
                or (
                    phase == "repeat"
                    and (ram == 5) != (totals["cached_tokens"] == totals["prompt_tokens"])
                )
            ):
                raise ValueError(f"Unexpected counter or cache state in {path}")
            waits.extend(r["timings"]["queue_ms"] for r in requests)
            clients = []
            for r in requests:
                queue = r["timings"]["queue_ms"]
                if not 0 <= queue <= r["first_ms"] <= r["elapsed_ms"]:
                    raise ValueError(f"Unexpected queue timing in {path}")
                clients.append(
                    {
                        "queue": queue,
                        "first": r["first_ms"],
                        "end": r["elapsed_ms"],
                        "cached": r["cached"],
                        "prompt": r["prompt_tokens"],
                        "restored": r["timings"]["ram_cache_tokens"],
                    }
                )
            trials.append(
                {
                    "clients": clients,
                    "rate": row["aggregate_tps"],
                    "ram": row["parked_mib"],
                    "duration": row["elapsed_ms"],
                    "reuse": totals["cached_tokens"] / totals["prompt_tokens"],
                }
            )
        parked = max(r["parked_mib"] for r in logs)
        print(
            f"| {phase} | {len(logs)} | {m['speed']:.1f} | {serving_report.reuse_percent(m['reuse'])} "
            f"| {m['first'] / 1000:.2f} s | {m['last'] / 1000:.2f} s "
            f"| {max(waits) / 1000:.2f} s | {parked:,} MiB |"
        )
    print()
    return serving_report.signature(groups[9, "cold"][0]), trials


def admission(controls, baseline):
    """Compare the longer queue-order trials with identical RAM capacity and replies."""
    print("### Queue order with five RAM slots, seven repeat bursts per policy\n")
    print("| Policy | GPU hits | RAM hits | Queue p50 | First text p50 | Last first text | Output/s |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, policy in [("arrival-order", "Arrival order"), ("resident", "Cached first, bounded")]:
        path = controls / f"{key}-seven.jsonl"
        groups = serving_report.load(path)
        if {k: len(v) for k, v in groups.items()} != {(9, "cold"): 1, (9, "repeat"): 7}:
            raise ValueError(f"Incomplete queue-order comparison in {path}")
        if serving_report.signature(groups[9, "cold"][0]) != baseline:
            raise ValueError(f"Different requests or answers in {path}")
        rounds = groups[9, "repeat"]
        m = serving_report.aggregate(rounds)
        requests = [r for row in rounds for r in row["requests"]]
        if any(
            r["cached"] != r["prompt_tokens"]
            or r["timings"]["ram_cache_tokens"] not in (0, r["cached"])
            or not 0 <= r["timings"]["queue_ms"] <= r["first_ms"]
            for r in requests
        ):
            raise ValueError(f"Inconsistent queue or cache state in {path}")
        ram = sum(bool(r["timings"]["ram_cache_tokens"]) for r in requests)
        wait = median(r["timings"]["queue_ms"] for r in requests)
        print(
            f"| {policy} | {len(requests) - ram} | {ram} | {wait:.1f} ms | {m['first']:.1f} ms "
            f"| {m['last']:.1f} ms | {m['speed']:.1f} |"
        )
    print()


def coding_clients(path, original):
    print(f"### {path.name}\n")
    print(
        "| Mode | Wall time | Tokens | Output/s | Reuse | Tool wait | First text | p95 gap | Slowest session | Peak batch |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    baseline = {}
    timeline = {}
    for group, mode in zip(read(path), ("serial", "concurrent"), strict=True):
        clients = group["clients"]
        if group["mode"] != mode or [r["client"] for r in clients] != list(range(4)):
            raise ValueError(f"Unexpected client group in {path}")
        traces = []
        for i, client in enumerate(clients):
            rows = client["events"]
            if len(rows) != 12 or rows[0]["cached"] or any(not e["cached"] for e in rows[1:]):
                raise ValueError(f"Unexpected session length or cache reuse for client {i}")
            signature = agent_report.signatures(client["settings"], rows)
            if signature != baseline.setdefault(i, signature) or (i == 0 and signature != original):
                raise ValueError(f"Tool calls or replies changed for client {i}")
            trace = []
            previous = 0
            for e in rows:
                end = e["end_ms"]
                start = end - e["elapsed_ms"]
                first = e["first_text_ms"] if e["phase"] == "result" else e["tool_ms"]
                if not (previous <= start <= start + first <= end <= group["seconds"] * 1000):
                    raise ValueError(f"Inconsistent timing on client {i}")
                if not 0 <= e["gap_p95_ms"] <= e["gap_max_ms"] <= e["elapsed_ms"]:
                    raise ValueError(f"Inconsistent stream spacing on client {i}")
                trace.append(
                    {
                        "start": start,
                        "end": end,
                        "first": first,
                        "gap": e["gap_p95_ms"],
                        "new": e["new"],
                        "tokens": e["generated"],
                        "reasoning": e["reasoning"],
                        "prompt": e["prompt"],
                    }
                )
                previous = end
            traces.append(trace)
        events = [e for c in clients for e in c["events"]]
        peak = max(e["timings"]["peak_batch"] for e in events)
        if (peak == 1) != (mode == "serial") or peak != group["peak_batch"]:
            raise ValueError("Unexpected batch width")
        wall = group["seconds"]
        tokens = sum(e["generated"] for e in events)
        reuse = sum(e["cached"] for e in events) / sum(e["prompt"] for e in events)
        tool = median(e["tool_ms"] for c in clients for e in c["events"][2::2])
        visible = median(e["first_text_ms"] for e in events[1::2])
        gap = median(e["gap_p95_ms"] for e in events[1::2])
        slowest = max(c["seconds"] for c in clients)
        timeline[mode] = {
            "ms": wall * 1000,
            "tokens": tokens,
            "clients": traces,
            "tool": tool,
            "answer": visible,
        }
        print(
            f"| {mode} | {wall:.2f} s | {tokens:,} | {tokens / wall:.1f} | {reuse:.1%} | "
            f"{tool:.0f} ms | {visible:.0f} ms | {gap:.1f} ms | {slowest:.2f} s | {peak} |"
        )
    print()
    return timeline


def arrivals(path):
    first, *requests, tail = read(path)
    if (
        first["position"] != 0
        or len(requests) != 8
        or tail["document"]["cached"]
        or any(
            row["cached"]
            or result(row) != result(first)
            or not 0 < row["position"] < tail["document"]["prompt_tokens"]
            for row in requests
        )
    ):
        raise ValueError(f"Unexpected probes or cache reuse in {path}")
    if path.name.startswith("final-") and not tail["priority_steps"]:
        raise ValueError("No short passes overlapped a document")
    print(f"### {path.name}\n")
    print(
        "| Median first text | Median longest gap | Median total | Document time | Priority steps |"
    )
    print("| ---: | ---: | ---: | ---: | ---: |")
    values = [median(r[k] for r in requests) for k in ("first_ms", "gap_max_ms", "elapsed_ms")]
    print(
        f"| {values[0]:.2f} ms | {values[1]:.2f} ms | {values[2]:.2f} ms "
        f"| {tail['document']['elapsed_ms'] / 1000:.2f} s | {tail.get('priority_steps', 0)} |\n"
    )
    return result(first), result(tail["document"])


def chart_data(folder, controls):
    def runs(name):
        root = controls if name.startswith("before-") else folder
        groups = serving_report.load(root / f"{name}.jsonl")
        counts = (1, 2, 4) if name.endswith("-serving") else (4,)
        required = {}
        for n in counts:
            required[n, "cold"] = 1
            if name == "before-serving":
                required[n, "repeat"] = 2
            else:
                required[n, "repeat"] = 3
                if n > 1:
                    required[n, "serial"] = 3
                required[n, "edit"] = required[n, "replay"] = 2
        if {k: len(v) for k, v in groups.items()} != required:
            raise ValueError(f"Missing or unexpected rounds in {name}")
        return {(n, stage): serving_report.aggregate(log) for (n, stage), log in groups.items()}

    before = runs("before-serving")
    rows = []
    for case, label in [("serving", "16K"), ("4x256", "255K"), ("hybrid", "1M + 3 × 16K")]:
        groups = runs(f"final-{case}")
        for n in sorted({k[0] for k in groups}):
            title = label if case == "hybrid" else f"{n} × {label}"
            data = {phase: group for (count, phase), group in groups.items() if n == count}
            if case == "serving":
                data["previous"] = before[n, "repeat"]
            rows.append({"title": title, **data})

    long = []
    for level in bench_serving.LEDGERS:
        if level in {"256k", "1m"}:
            rows.append({"title": f"Shared {level.upper()}", **branches(folder, level)})
        pair = []
        for mode in ["before", "final"] if level in {"256k", "1m"} else ["final"]:
            name = (controls if mode == "before" else folder) / f"{mode}-{level}"
            info, first, *_, totals = read(name.with_suffix(".jsonl"))
            decode = workload_report.load(name.parent / (name.name + "-decode.jsonl"))
            (m,) = workload_report.measurements(decode)
            capacity = 1048576 if level == "1m" else int(level[:-1]) * 1024
            if (
                info["capacity"] != capacity
                or info["seed"] != 31415
                or m["level"] != info["tokens"]
                or sum(totals["queries"].values()) != 72
            ):
                raise ValueError(f"Unexpected context size, seed or question count for {name}")
            pair.append(
                {
                    "mode": mode,
                    "level": level.upper(),
                    "tokens": info["tokens"],
                    "seconds": first["prompt_ms"] / 1000,
                    "rate": first["prefill_tps"],
                    "decode": m["rates"][0][3],
                    "off": m["rates"][0][2],
                    "code": m["rates"][1][3],
                    "sampled": m["rates"][2][3],
                    "first": m["first"],
                    "repeat": m["repeat"],
                    "gap": m["gap"],
                    "numeric": sum(totals["correct"].values()),
                    "exact": sum(totals["exact"].values()),
                    "total": sum(totals["queries"].values()),
                }
            )
        long.append(pair)
    return {"sessions": rows, "long": long}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("docs/benchmarks/serving"))
    parser.add_argument(
        "--controls", type=Path, help="Directory with previous and alternating runs, if separate."
    )
    parser.add_argument(
        "--html", type=Path, help="Write a standalone HTML comparison after verification."
    )
    args = parser.parse_args()
    controls = args.controls or args.folder
    print("# Glimmer serving benchmark results\n")
    verify_runs(args.folder)
    print(
        "Each table names its source log. Files marked `before` use the previous server. "
        "Files marked `final` use the tested build. Other named controls isolate individual changes. "
        "Group output rates count generated tokens per second of wall time. "
        "Single-client decode rates exclude the first token. "
        "First text is timed at the streaming client. A stream event can contain several tokens.\n"
    )

    def pair(case, base="before"):
        return [controls / f"{base}-{case}.jsonl", args.folder / f"final-{case}.jsonl"]

    print("## Fresh ledgers and cached continuations\n")
    print(
        "Off and Auto are decode tok/s across all eight tasks. Code and Sampled use automatic "
        "drafting. First text and Repeat are medians for changed and unchanged prompts. "
        "The gap column gives the median of per-response 95th percentile event gaps.\n"
    )
    for level in bench_serving.LEDGERS:
        print(f"### {level.upper()} retrieval\n")
        if level in {"256k", "1m"}:
            paired(retrieval, pair(level))
            paired(workloads, pair(level + "-decode"))
        else:
            retrieval(args.folder / f"final-{level}.jsonl")
            workloads(args.folder / f"final-{level}-decode.jsonl")
    print("## Growing a document within one session")
    paired(workloads, pair("mixed"))
    print("## Tool calls and coding sessions\n")
    for case in ["agent", "coding"]:
        paired(agent_report.report, pair(case))
    settings, *events = read(args.folder / "final-coding.jsonl")
    coding = coding_clients(
        args.folder / "final-coding-clients.jsonl", agent_report.signatures(settings, events)
    )
    print("## Independent sessions and queued work\n")
    paired(serving_report.report, pair("serving"))
    baseline, smaller = burst(args.folder / "final-burst.jsonl")
    comparison, default = burst(args.folder / "final-burst-5.jsonl")
    fifo, _ = burst(controls / "arrival-order-burst.jsonl")
    fifo_extra, _ = burst(controls / "arrival-order-burst-5.jsonl")
    if not baseline == comparison == fifo == fifo_extra:
        raise ValueError("Replies changed with session scheduling or the number of RAM slots")
    admission(controls, baseline)
    print("## Long documents and scheduling order\n")
    serving_report.report(args.folder / "final-hybrid.jsonl")
    serving_report.report(args.folder / "final-4x256.jsonl")
    for case in ["4x256", "readers"]:
        paired(readers, pair(case, "fifo"))
    print("## Document reading during active streams\n")
    for case in ["overlap64", "sustained", "file"]:
        reference = {}
        for path in pair(case, "small-chunks" if case == "file" else "alternating"):
            observed = serving_report.overlap(path, reference)
            if observed != {(n, case == "sustained"): 2 for n in (1, 3)}:
                raise ValueError(f"Unexpected overlap trials in {path}")
    reference = {}
    for path in pair("late", "large-chunks"):
        if serving_report.overlap(path, reference) != {(1, True): 1}:
            raise ValueError(f"Unexpected long tool-result trials in {path}")
    print("## Sampling across the vocabulary\n")
    paired(sampling, pair("unrestricted"))
    print("## Small requests arriving during a long read\n")
    paired(arrivals, pair("arrival", "queued"))
    paired(arrivals, pair("arrival-large", "queued"))
    print("## Structured repetitions\n")
    repetition(args.folder / "final-repetition.jsonl")
    print("## Shared ledgers and active branches\n")
    verified = chart_data(args.folder, controls)
    verified["coding"] = coding
    verified["burst"] = {2: smaller, 5: default}
    print("All paired replies matched.")
    if args.html:
        data = json.dumps(verified, separators=(",", ":"), allow_nan=False)
        page = Path(__file__).with_name("serving_chart.html").read_text(encoding="utf-8")
        guide = Path(__file__).resolve().parents[1] / "docs/serving.md"
        page = page.replace(
            'href="serving.md"', f'href="{quote(os.path.relpath(guide, args.html.parent))}"'
        )
        args.html.write_text(
            page.replace("__LOGS__", data.replace("<", r"\u003c")), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
