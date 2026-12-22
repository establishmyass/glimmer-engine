"""Send four distinct questions as the first client starts reading a shared ledger."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from api import call, server
from latency import measure
from parallel import until
from shared_prompt import ledger_tasks


def run(port, pool, tasks, share):
    def answer(label, request):
        body = request.copy()
        if not share:
            body.pop("prompt_cache_source", None)
        offset = 1000 * (time.perf_counter() - begin)
        return {"task": label, "submitted_ms": offset, **measure(port, body)}

    empty = call(port, "/api/engine", {"action": "clear"})
    assert not empty["cached_tokens"] and not empty["shared_kv_bytes"]
    begin = time.perf_counter()
    jobs = [pool.submit(answer, *tasks[0])]
    until(
        port,
        lambda s: (
            not s["decoding"]
            and any(x["active"] and x["cached_tokens"] >= 2048 for x in s["slots"])
        ),
    )
    jobs.extend(pool.submit(answer, *task) for task in tasks[1:])
    if share:
        state = until(port, lambda s: s["waiting_for_source"] == 3)
        assert state["active"] == 1
    replies = [job.result() for job in jobs]
    seconds = time.perf_counter() - begin
    state = until(port, lambda s: not s["queued"])
    for i, r in enumerate(replies):
        fresh = r["prompt_tokens"] - r["cached"]
        if share and i:
            assert 0 < fresh < 128 and r["timings"]["forked_tokens"] == r["cached"], r
            assert r["timings"]["queue_ms"] > 0
            assert r["timings"]["live_fork"]
        else:
            assert not r["cached"] and not r["timings"]["forked_tokens"]
    assert bool(state["shared_kv_bytes"]) == share and not state["reserved_kv_bytes"]
    if share:
        assert replies[0]["timings"]["batched_steps"] and state["peak_batch"] >= 2
    report = {
        "share": share,
        "clients": len(replies),
        "elapsed_ms": 1000 * seconds,
        "free_mib": state["vram_free"] >> 20,
        "kv_mib": state["kv_bytes"] >> 20,
        "shared_kv_mib": state["shared_kv_bytes"] >> 20,
        "requests": replies,
    }
    print(json.dumps(report), flush=True)
    print(
        f"Four {'shared' if share else 'separate'} prompts took {seconds:.2f} s, "
        f"{sum(r['prompt_tokens'] - r['cached'] for r in replies):,} evaluated tokens, "
        f"{state['physical_kv_bytes'] >> 20:,} MiB of physical target KV",
        file=sys.stderr,
        flush=True,
    )
    return [(r["sha256"], r["output_tokens"], r["finish"]) for r in replies]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="build/glimmer")
    parser.add_argument("--context", choices=["64K", "256K", "1M"], default="256K")
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--shared-only", action="store_true")
    args = parser.parse_args()
    if args.context == "1M" and not args.shared_only:
        parser.error("Four unrelated 1M caches do not fit on this GPU. Use --shared-only.")
    with (
        server(
            "--fast-prefill",
            "--context",
            args.context,
            "--ram-slots",
            "0",
            executable=args.executable,
        ) as port,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        tasks, _ = ledger_tasks(port, args.seed)
        reference = None if args.shared_only else run(port, pool, tasks, False)
        branched = run(port, pool, tasks, True)
        if reference:
            assert reference == branched, "An answer changed after sharing the first prefill"


if __name__ == "__main__":
    main()
