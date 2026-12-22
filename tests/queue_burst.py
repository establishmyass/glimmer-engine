"""Fill four execution slots and five queue places, then replay the same nine requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from api import call, server
from parallel import until
from serving import documents, run_group


def exercise(port, ram, rounds):
    state = call(port, "/health")
    assert (state["parallel"], state["queue_limit"], state["ram_slots"]) == (4, 5, ram)
    samples = documents(port, 24576, 9, 128, "auto")
    before = state["totals"]

    def validate(report):
        nonlocal before
        idle = until(port, lambda s: not s["queued"])
        assert idle["peak_active"] == 4 and idle["parked_sessions"] == ram
        assert not idle["reserved_kv_bytes"] and not idle["shared_kv_bytes"]
        totals = idle["totals"]
        assert not totals["incomplete"] and not totals["queue_full"]
        changes = {k: totals[k] - before[k] for k in totals if k != "tokens_per_busy_second"}
        assert changes["completed"] == 9 and changes["completion_tokens"] == report["output_tokens"]
        assert changes["cached_tokens"] == sum(r["cached"] for r in report["requests"])
        assert 0 < changes["busy_ms"] <= report["elapsed_ms"] + 10
        if report["phase"] == "cold":
            assert changes["cached_tokens"] == 0
        elif ram == 5:
            assert changes["cached_tokens"] == changes["prompt_tokens"]
        else:
            # The GPU and two parked entries can retain only six documents.
            assert changes["cached_tokens"] < changes["prompt_tokens"]
        before = totals
        report.update(
            ram_slots=ram,
            parked_mib=idle["parked_bytes"] >> 20,
            restores=idle["session_restores"],
            evictions=idle["session_evictions"],
            totals=changes,
        )

    with ThreadPoolExecutor(max_workers=10) as pool:
        # Sample the cold burst directly while the requests are in flight.
        full = pool.submit(until, port, lambda s: s["active"] == 4 and s["waiting"] == 5)
        replies = run_group(pool, port, samples, "cold", validate=validate)
        observed = full.result()
        assert observed["queued"] == 9
        for _ in range(rounds):
            current = run_group(pool, port, samples, "repeat", validate=validate)
            assert current == replies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", default="build/glimmer")
    p.add_argument("--ram-slots", type=int, choices=(2, 5), default=5)
    p.add_argument("--rounds", type=int, default=2, help="Number of repeat bursts after the cold run")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("Use at least one repeat")
    # Use the real defaults for the five-slot run.
    options = [] if args.ram_slots == 5 else ["--ram-slots", str(args.ram_slots)]
    with server("--fast-prefill", *options, executable=args.executable) as port:
        exercise(port, args.ram_slots, args.rounds)


if __name__ == "__main__":
    main()
