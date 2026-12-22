"""Fork one seeded ledger into four independent tasks and verify their streamed replies."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from api import call, server
from linked_records import sized_ledger
from parallel import until
from serving import edited, run_group
from workloads import CASES, request


def validate(report):
    for result in report["requests"]:
        copied = result["timings"]["forked_tokens"]
        cached = result["cached"]
        fresh = result["prompt_tokens"] - cached
        phase = report["phase"]
        if phase == "origin":
            assert not cached and not copied
        elif phase == "fork":
            assert copied == cached and 0 < fresh < 128, result
        elif phase == "edit":
            assert not copied and 0 < fresh < 128
        else:
            assert not copied and not fresh
    if report["phase"] != "origin":
        assert 0 < report["shared_kv_mib"] < report["kv_mib"]


def ledger_tasks(port, seed):
    limit = call(port, "/health")["context"]
    data, tokens = sized_ledger(port, limit, seed)
    if limit - tokens < 480:
        raise ValueError("Choose a seed with at least 480 tokens of space after the ledger")
    samples = []
    for index, (label, temperature, task) in enumerate(CASES[:4]):
        body = request(data, task, temperature)
        body.update(prompt_cache_key="base" if not index else f"branch-{index}", user="team")
        if index:
            body["prompt_cache_source"] = "base"
        samples.append((label, body))

    return samples, tokens


def exercise(port, workers, args):
    samples, tokens = ledger_tasks(port, args.seed)

    def run(samples, phase, serial=False):
        return run_group(workers, port, samples, phase, serial, validate)

    first = run(samples[:1], "origin")
    expected = first + run(samples[1:], "fork")
    if args.reference:
        rows = [json.loads(line) for line in args.reference.read_text().splitlines()]
        signatures = {
            r["task"]: (r["sha256"], r["finish"], r["output_tokens"])
            for r in rows
            if r["draft"] == "auto" and r["level"] == tokens
        }
        assert expected == [signatures[k] for k, _ in samples], (
            "Reply differs from unshared inference"
        )
    for _ in range(args.rounds):
        assert run(samples, "repeat") == expected
        assert run(samples, "serial", True) == expected
    for revision in range(args.edits):
        change = edited(samples, revision)
        assert run(change, "edit") == run(change, "replay", True)
    state = until(port, lambda s: s["queued"] == 0)
    assert state["peak_batch"] >= 2
    assert state["totals"]["forked_tokens"] >= 3 * (tokens - 128)
    assert state["physical_kv_bytes"] == state["kv_bytes"] - state["shared_kv_bytes"]
    assert not state["parked_sessions"] and not state["reserved_kv_bytes"]
    cleared = call(port, "/api/engine", {"action": "clear"})
    assert not cleared["shared_kv_bytes"] and not cleared["cached_tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--context", choices=["64K", "256K", "1M"], default="256K")
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument(
        "--reference", type=Path, help="Paired --decode-log from tests/linked_records.py"
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--edits", type=int, default=2)
    args = parser.parse_args()
    if args.rounds < 1 or args.edits < 0:
        parser.error("Use a positive repeat count and a nonnegative edit count")
    with (
        server(
            "--fast-prefill",
            "--context",
            args.context,
            "--ram-slots",
            "0",
            executable=args.executable,
        ) as port,
        ThreadPoolExecutor(max_workers=4) as workers,
    ):
        exercise(port, workers, args)


if __name__ == "__main__":
    main()
